#![allow(dead_code)]

use zkml_verifier::registration_v4::ew::{self, EwCaps, EwMatrix, EwSection, NormProof, NormSpec};
use zkml_verifier::registration_v4::v6zk::{
    RangeProofV6, RegistrationV6, Refusal, RopeV6, ShapeV6, LP_V6, NAME_WEIGHT_RANGE,
};
use zkml_verifier::registration_v4::wrange::{
    eq_table, ref_payload_encode, ref_root, Challenger, Event, FieldCfg, Layout, Proof, Scripted, Sha256, Sponge, Transcript,
    E3, Gl, ClaimPoint, OpenClaim, OpenWhich, PCS_C2P_V6, PCS_REF_IDEAL, PCS_TRUSTING_DEV,
};
use zkml_verifier::Root;
use zkml_reduction::fasr_next::c2p::reg_prove::RegProver;

/// The C2' prover state of 1 registration (`0xF6`): the committed oracles `R_R`, `R_A`, `R_H`, `R_Z`.
/// Shared by the range prover and the norm prover (both stage their claims on it). Secret class: it
/// holds the committed weight vectors and the registration seed; every vector scrubs on drop
/// (`Committed::drop`) and the seed scrubs in `RegProver::drop`. The state is ONE SHOT: the joint
/// opening ([`finish_c2p`]) takes the prover out of the handle, so a 2nd opening (and so a repeated
/// mask) cannot happen; the handle then holds `None`. The prover is boxed: `take` moves 1 pointer,
/// so the prover and its seeds never leave their heap block and scrub in place on drop (P2-B).
pub type C2pHandle = std::sync::Arc<std::sync::Mutex<Option<Box<RegProver>>>>;

/// Run `f` on the prover of `h`; a consumed handle is refused by name.
pub fn c2p_do<R>(h: &C2pHandle, f: impl FnOnce(&mut RegProver) -> Result<R, String>) -> Result<R, String> {
    let mut g = h.lock().unwrap_or_else(|e| e.into_inner());
    match g.as_mut() {
        Some(rp) => f(&mut **rp),
        None => Err(C2P_CONSUMED.to_string()),
    }
}

/// The refusal of a handle whose joint opening was already taken.
pub const C2P_CONSUMED: &str = "C2' registration prover: consumed by its joint opening (one opening per registration)";

/// **The joint opening**, after both arguments: takes the prover out of the handle and consumes it.
/// Returns the wire `mask root ++ opening`, for the `opening` field of the range proof.
pub fn finish_c2p(h: &C2pHandle) -> Result<Vec<u8>, Refusal> {
    let rp = h.lock().unwrap_or_else(|e| e.into_inner()).take();
    let Some(rp) = rp else {
        return Err(refuse(NAME_WEIGHT_RANGE, C2P_CONSUMED));
    };
    rp.open_joint().map_err(|e| refuse(NAME_WEIGHT_RANGE, e))
}

/// A new C2' prover state. The C2' seed (pads, salts) is 32 B from `src` (HideSeedPad at `0xF6`:
/// 1 fresh seed cell per request). The seed and the 2 words it comes from sit in scrub guards from
/// their first byte, so every return path (an early `?`, an unwind) zeroes them with volatile stores.
pub fn new_c2p(layout: &Layout, toy: bool, rv: u8, n_max: u32, stmt: u8, src: &mut dyn PadSource) -> Result<C2pHandle, Refusal> {
    new_c2p_hooked(layout, toy, rv, n_max, stmt, src, &|| {})
}

/// [`new_c2p`] with a hook that runs while the seed is live (a test panics there to read the
/// unwind path back).
#[doc(hidden)]
pub fn new_c2p_hooked(
    layout: &Layout,
    toy: bool,
    rv: u8,
    n_max: u32,
    stmt: u8,
    src: &mut dyn PadSource,
    hook: &dyn Fn(),
) -> Result<C2pHandle, Refusal> {
    let w = Sv(src.words(1).map_err(pad_refuse)?);
    if w.len() != 1 {
        return Err(refuse("no OS entropy", "the pad source returned the wrong word count"));
    }
    let mut seed = Sv(vec![0u8; 32]);
    seed.copy_from_slice(&w[0]);
    drop(w);
    hook();
    let key: &[u8; 32] = (&seed[..]).try_into().expect("32 bytes");
    let rp = RegProver::new(layout, toy, rv, n_max, stmt, key).map_err(|e| refuse(NAME_WEIGHT_RANGE, e))?;
    Ok(std::sync::Arc::new(std::sync::Mutex::new(Some(rp))))
}

/// Base coordinate `t` of an `E3` vector, as a scrubbed host vector (`Sv`).
fn coord<C: FieldCfg>(v: &[E3<C>], t: usize) -> Sv<u64> {
    Sv(v.iter().map(|e| e.0[t]).collect())
}

/// Claims of the argument over `Gl`, for the C2' opener (a toy field is refused by name).
fn claims_gl<C: FieldCfg>(cs: &[OpenClaim<C>]) -> Result<Vec<OpenClaim<Gl>>, Refusal> {
    if C::ID != 1 {
        return Err(refuse(zkml_verifier::registration_v4::v6zk::NAME_PCS_KIND, "the C2' opening runs over Goldilocks only"));
    }
    let g = |e: &E3<C>| E3::<Gl>::from_bytes(&e.to_bytes()).ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "non-canonical limb"));
    cs.iter()
        .map(|c| {
            Ok(OpenClaim::<Gl> {
                terms: c.terms.iter().map(|(a, b, k)| g(k).map(|k| (*a, *b, k))).collect::<Result<_, _>>()?,
                point: match &c.point {
                    ClaimPoint::Mle(r) => ClaimPoint::Mle(r.iter().map(g).collect::<Result<_, _>>()?),
                    ClaimPoint::Weights(w) => ClaimPoint::Weights(w.iter().map(g).collect::<Result<_, _>>()?),
                },
                value: g(&c.value)?,
            })
        })
        .collect()
}

/// Named refusal when a `PadSource` supplies 128-bit-truncated words (`[16..32] == 0` across >= 8 consecutive limbs).
pub const NAME_PAD_128BIT_TRUNCATED: &str = "NAME_PAD_128BIT_TRUNCATED";
/// Streak threshold of consecutive `[16..32] == 0` limbs (false positive `<= 2^-1024` on a real 256-bit source).
pub const PAD_128BIT_GUARD_STREAK: usize = 8;

/// Refuse by [`NAME_PAD_128BIT_TRUNCATED`] if `words` exhibits `>= 8` consecutive limbs whose upper
/// 128 bits `[16..32]` are identically zero while at least one lower 128-bit half `[..16]` is nonzero.
pub fn validate_pad_words_256bit(words: &[[u8; 32]]) -> Result<(), String> {
    let mut streak = 0usize;
    let mut any_lo_nz = false;
    for w in words {
        let mut lo_acc = 0u8;
        let mut hi_acc = 0u8;
        for i in 0..16 {
            lo_acc |= w[i];
            hi_acc |= w[16 + i];
        }
        if hi_acc == 0 {
            streak += 1;
            any_lo_nz |= lo_acc != 0;
            if streak >= PAD_128BIT_GUARD_STREAK && any_lo_nz {
                return Err(format!(
                    "{NAME_PAD_128BIT_TRUNCATED}: upper 128 bits [16..32] identically zero across {PAD_128BIT_GUARD_STREAK} consecutive limbs"
                ));
            }
        } else {
            streak = 0;
            any_lo_nz = false;
        }
    }
    Ok(())
}

/// Exact `LE256(d) mod C::P` for a 256-bit pad/mask word (`[u8; 32]`).
/// On Goldilocks (`C::P == GOLDILOCKS_P`), delegates to `zkml_reduction::fasr_next::fs::b_from_digest`
/// (`delta_256 = r_256 * (p - r_256) / (p * 2^256) = 2^-224.0000`). On any other `FieldCfg` (`Toy`),
/// reduces the 4 little-endian 64-bit limbs via Horner mod `C::P`.
#[inline]
pub fn le256_mod_field<C: FieldCfg>(d: &[u8; 32]) -> u64 {
    if C::P == zkml_verifier::registration_v4::wrange::GOLDILOCKS_P {
        canon_b(zkml_reduction::fasr_next::fs::b_from_digest(d))
    } else {
        let p = u128::from(C::P);
        d.chunks_exact(8).rev().fold(0u128, |acc, c| {
            let limb = u128::from(u64::from_le_bytes(c.try_into().expect("8 bytes")));
            ((acc << 64) | limb) % p
        }) as u64
    }
}

/// Construct `E3<C>` from 3 256-bit little-endian words reduced mod `C::P`.
#[inline]
pub fn e3_from_le256<C: FieldCfg>(w: &[[u8; 32]; 3]) -> E3<C> {
    E3::<C>::from_limbs([
        le256_mod_field::<C>(&w[0]),
        le256_mod_field::<C>(&w[1]),
        le256_mod_field::<C>(&w[2]),
    ])
    .expect("LE256 mod P is canonical")
}

/// Construct a base-field `E3<C>` (`[x0, 0, 0]`) from 1 256-bit little-endian word reduced mod `C::P`.
#[inline]
pub fn e3_base_from_le256<C: FieldCfg>(d: &[u8; 32]) -> E3<C> {
    E3::<C>::from_limbs([le256_mod_field::<C>(d), 0, 0]).expect("LE256 mod P is canonical")
}

/// Base-field pads: the pad slot of a vector whose real entries are base elements (`R_R`, `a'`, `mu`, `z`).
/// The evaluation of the vector at an `E3` point still reads the pads with `E3` weights.
fn fill_pad_base<C: FieldCfg>(v: &mut [E3<C>], start: usize, src: &mut dyn PadSource) -> Result<(), String> {
    let need = v.len() - start;
    let w = Sv(src.words(need)?);
    if w.len() != need {
        return Err("the pad source returned the wrong word count".into());
    }
    validate_pad_words_256bit(&w)?;
    for (slot, x) in v[start..].iter_mut().zip(w.iter()) {
        *slot = e3_base_from_le256::<C>(x);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// entropy for pads and the mask
// ---------------------------------------------------------------------------

/// A source of 256-bit (`[u8; 32]`) words for pads and the mask block (1 word per `F_p` limb).
pub trait PadSource {
    fn words(&mut self, n: usize) -> Result<Vec<[u8; 32]>, String>;
}

/// OS entropy (`getrandom`), 32 bytes per `F_p` limb, scrubbed on every exit path.
pub struct OsPad;

impl PadSource for OsPad {
    fn words(&mut self, n: usize) -> Result<Vec<[u8; 32]>, String> {
        let mut b = Sv(vec![0u8; 32 * n]);
        getrandom::getrandom(&mut b).map_err(|e| e.to_string())?;
        let w = b.chunks_exact(32).map(|c| c.try_into().expect("32")).collect();
        Ok(w)
    }
}

pub struct HideSeedPad {
    pub stmt: u8,
}

impl PadSource for HideSeedPad {
    fn words(&mut self, n: usize) -> Result<Vec<[u8; 32]>, String> {
        let cells = zkml_proto::hide_seed::fresh_seed_cells(self.stmt, true, b"rwrange-pad", 1)
            .map_err(|e| format!("{}: {}", e.name, e.detail))?;
        let mut out = Vec::with_capacity(n);
        for ctr in 0..(n as u64) {
            let mut h = Sha256::new();
            h.update(b"FASR-RWRANGE-PAD-v1");
            h.update(cells[0].as_slice());
            h.update(&ctr.to_le_bytes());
            out.push(h.finalize());
        }
        Ok(out)
    }
}

/// Deterministic 256-bit words for tests (SplitMix64). NEVER a production source.
pub struct SeededPad(pub u64);

impl SeededPad {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl PadSource for SeededPad {
    fn words(&mut self, n: usize) -> Result<Vec<[u8; 32]>, String> {
        Ok((0..n)
            .map(|_| {
                let mut d = [0u8; 32];
                for k in 0..4 {
                    d[8 * k..8 * k + 8].copy_from_slice(&self.next().to_le_bytes());
                }
                d
            })
            .collect())
    }
}

/// A host vector of Secret-derived words: zeroed with a read-back when it drops, on
/// every exit path (an early `?` included). Secret class: weights as field elements,
/// the absolute-value column, the multiplicities, the helper column, the mask block.
pub struct Sv<T: Copy>(pub Vec<T>);

impl<T: Copy> Drop for Sv<T> {
    fn drop(&mut self) {
        zkml_reduction::wipe::scrub_vec(&mut self.0);
    }
}
impl<T: Copy> std::ops::Deref for Sv<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}
impl<T: Copy> std::ops::DerefMut for Sv<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.0
    }
}

/// The reference root of vectors held in [`Sv`], with no copy: each vector is moved
/// out, hashed and put back.
fn root_of<C: FieldCfg>(parts: &mut [&mut Sv<E3<C>>]) -> Root {
    let vs: Vec<Vec<E3<C>>> = parts.iter_mut().map(|p| std::mem::take(&mut p.0)).collect();
    let r = ref_root(&vs);
    for (p, v) in parts.iter_mut().zip(vs) {
        p.0 = v;
    }
    r
}

fn random_elems<C: FieldCfg>(src: &mut dyn PadSource, n: usize) -> Result<Vec<E3<C>>, String> {
    let need = 3 * n;
    let w = Sv(src.words(need)?);
    if w.len() != need {
        return Err("the pad source returned the wrong word count".into());
    }
    validate_pad_words_256bit(&w)?;
    let out = w.chunks_exact(3).map(|c| e3_from_le256::<C>(&[c[0], c[1], c[2]])).collect();
    Ok(out)
}

fn refuse(name: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal { name, site: "R-WRANGE prover", detail: detail.into() }
}

fn pad_refuse(detail: String) -> Refusal {
    let name = if detail.starts_with(NAME_PAD_128BIT_TRUNCATED) {
        NAME_PAD_128BIT_TRUNCATED
    } else {
        "no OS entropy"
    };
    refuse(name, detail)
}

// ---------------------------------------------------------------------------
// the constant-flow histogram
// ---------------------------------------------------------------------------

#[inline(always)]
fn ct_eq(a: i64, b: i64) -> u64 {
    let x = (a ^ b) as u64;
    ((x | x.wrapping_neg()) >> 63) ^ 1
}

/// `|w|` as a branchless select.
#[inline(always)]
fn ct_abs(w: i64) -> i64 {
    let s = w >> 63;
    (w ^ s).wrapping_sub(s)
}

/// The multiplicities `mu[t]` of the table cells and whether some cell is outside
/// the grid of its kind. No index and no branch depends on a weight.
pub fn histogram_constant_flow(layout: &Layout, cells: &[i64]) -> Result<(Vec<u64>, bool), Refusal> {
    if cells.len() != layout.data_cells() {
        return Err(refuse(NAME_WEIGHT_RANGE, format!("{} cells, the layout has {}", cells.len(), layout.data_cells())));
    }
    let grids = layout.kind_grids();
    let mut mu = vec![0u64; layout.table.len()];
    let mut bad = 0u64;
    let cc = layout.chunk_cells();
    for (c, kind) in layout.kinds.iter().enumerate() {
        let (off, grid) = grids
            .iter()
            .find(|(k, ..)| k == kind)
            .map(|(_, o, g)| (*o, g))
            .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, format!("the table has no grid for kind {kind:?}")))?;
        for &w in &cells[c * cc..(c + 1) * cc] {
            let mut hit = 0u64;
            for (e, &v) in grid.iter().enumerate() {
                let eq = ct_eq(w, v);
                mu[off + e] += eq;
                hit += eq;
            }
            bad |= hit ^ 1;
        }
    }
    Ok((mu, bad != 0))
}

// ---------------------------------------------------------------------------
// oracles
// ---------------------------------------------------------------------------

fn fill_pad<C: FieldCfg>(v: &mut [E3<C>], start: usize, src: &mut dyn PadSource) -> Result<(), String> {
    let pads = Sv(random_elems::<C>(src, v.len() - start)?);
    v[start..].copy_from_slice(&pads);
    Ok(())
}

fn fill_cells<C: FieldCfg>(layout: &Layout, cells: &[i64], x: &mut [E3<C>]) {
    let cc = layout.chunk_cells();
    for (c, kind) in layout.kinds.iter().enumerate() {
        let (lo, hi) = (c * cc, (c + 1) * cc);
        if layout.frac_of(*kind) == 0 {
            for i in lo..hi {
                x[i] = E3::<C>::from_i64(cells[i]);
            }
        } else {
            let sc = layout.cell_scale::<C>(*kind);
            for i in lo..hi {
                x[i] = E3::<C>::from_i64(cells[i]) * sc;
            }
        }
    }
}

/// The weight oracle `X_R`: the cells, zeros at the table cells, a pad slot at the
/// top. Returns the vector and its (reference) root.
pub fn commit_weights<C: FieldCfg>(
    layout: &Layout,
    cells: &[i64],
    src: &mut dyn PadSource,
) -> Result<(Sv<E3<C>>, Root), Refusal> {
    if cells.len() != layout.data_cells() {
        return Err(refuse(NAME_WEIGHT_RANGE, format!("{} cells, the layout has {}", cells.len(), layout.data_cells())));
    }
    let mut x = Sv(vec![E3::<C>::ZERO; layout.n_cells()]);
    fill_cells(layout, cells, &mut x.0);
    fill_pad(&mut x, layout.pad_start(), src).map_err(pad_refuse)?;
    let root = ref_root(std::slice::from_ref(&x.0));
    Ok((x, root))
}

/// The weight oracle `X_R` of the C2' route: the cells, zeros at the table cells, base-field pads in
/// the pad slot of the layout. The root is the C2' root of the cube (leaf domain of `rv`).
pub fn commit_weights_c2p<C: FieldCfg>(
    layout: &Layout,
    cells: &[i64],
    src: &mut dyn PadSource,
    h: &C2pHandle,
) -> Result<(Sv<E3<C>>, Root), Refusal> {
    if cells.len() != layout.data_cells() {
        return Err(refuse(NAME_WEIGHT_RANGE, format!("{} cells, the layout has {}", cells.len(), layout.data_cells())));
    }
    let mut x = Sv(vec![E3::<C>::ZERO; layout.n_cells()]);
    fill_cells(layout, cells, &mut x.0);
    fill_pad_base(&mut x, layout.pad_start(), src).map_err(pad_refuse)?;
    let x0 = coord(&x, 0);
    let root = c2p_do(h, |rp| rp.commit_r(&x0)).map_err(|e| refuse(NAME_WEIGHT_RANGE, e))?;
    Ok((x, root))
}

/// Which commitment the proof header names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcsKind {
    /// Soundness tests: the opening carries every vector in the clear.
    RefIdeal,
    /// DEV: the opening is empty and the verifier trusts the claims.
    TrustingDev,
    /// `0xF6` of record: the real C2' joint opening ([`ProveOpts::c2p`] must hold the handle).
    C2p,
}

/// Options of the prover. `Default` is the honest prover with the trusting DEV header.
pub struct ProveOpts<C: FieldCfg> {
    pub pcs: PcsKind,
    /// TEST ONLY: do not refuse an out-of-grid weight (builds the best forged proof).
    pub cheat_skip_range_refusal: bool,
    /// TEST ONLY: the mask coefficients (`5 n` of them) instead of fresh ones.
    pub mask_override: Option<Vec<E3<C>>>,
    /// TEST ONLY: overwrite byte 0 of `R_A` with this byte (a planted 1-byte leak of a PUBLIC
    /// constant when the byte is `M_k`; P2-A of the Z3A-2 read: such a plant is the same in every set).
    pub plant_leak_byte: Option<u8>,
    /// TEST ONLY: overwrite byte 0 of `R_A` with the low byte of weight cell `idx` (a leak that
    /// DEPENDS on the weights: 2 weight sets that differ at `idx` give 2 different leaks).
    pub plant_leak_weight: Option<usize>,
    /// TEST ONLY: leave the pad slots of `R_A` and `R_H` at 0 (the dropped-pad leak: the finals
    /// `D`, `h~` and `mu~` become functions of the weights and the challenges alone).
    pub drop_pads: bool,
    /// TEST ONLY: leave the mask out (the rank-test control; not a sound proof).
    pub drop_mask: bool,
    /// TEST ONLY (CC-28): absorb the mask-bearing root `R_H` AFTER the `tau` challenges.
    pub late_mask_root: bool,
    /// The C2' prover state when `pcs` is [`PcsKind::C2p`] (built by [`new_c2p`]).
    pub c2p: Option<C2pHandle>,
}

impl<C: FieldCfg> Default for ProveOpts<C> {
    fn default() -> Self {
        ProveOpts {
            pcs: PcsKind::TrustingDev,
            cheat_skip_range_refusal: false,
            mask_override: None,
            plant_leak_byte: None,
            plant_leak_weight: None,
            drop_pads: false,
            drop_mask: false,
            late_mask_root: false,
            c2p: None,
        }
    }
}

fn scale_small<C: FieldCfg>(x: E3<C>, k: usize) -> E3<C> {
    x.scale(k as u64)
}

/// What the norm argument needs of the range proof: the committed `R_A` vectors (`a'` and the
/// multiplicities, with their pads) and the root. Secret class: weights as `a'`; both vectors are
/// [`Sv`] and are scrubbed when this drops.
pub struct RangeAux<C: FieldCfg> {
    pub a_vec: Sv<E3<C>>,
    pub mu_vec: Sv<E3<C>>,
    pub r_a: Root,
    /// The C2' prover state of the range proof (the norm proof opens `R_A` from it).
    pub c2p: Option<C2pHandle>,
}

/// Prove over a given challenger. `x_r` and `r_r` come from [`commit_weights`].
pub fn prove_with<C: FieldCfg, T: Challenger<C>>(
    layout: &Layout,
    cells: &[i64],
    x_r: &[E3<C>],
    r_r: &Root,
    src: &mut dyn PadSource,
    ts: &mut T,
    opts: &ProveOpts<C>,
) -> Result<Proof<C>, Refusal> {
    prove_with_aux(layout, cells, x_r, r_r, src, ts, opts).map(|(p, _)| p)
}

/// [`prove_with`], also returning the `R_A` vectors for the norm argument.
pub fn prove_with_aux<C: FieldCfg, T: Challenger<C>>(
    layout: &Layout,
    cells: &[i64],
    x_r: &[E3<C>],
    r_r: &Root,
    src: &mut dyn PadSource,
    ts: &mut T,
    opts: &ProveOpts<C>,
) -> Result<(Proof<C>, RangeAux<C>), Refusal> {
    let n = layout.n_vars as usize;
    let size = layout.n_cells();
    let io = pad_refuse;
    let c2p: Option<&C2pHandle> = if opts.pcs == PcsKind::C2p {
        if C::ID != 1 {
            return Err(refuse(zkml_verifier::registration_v4::v6zk::NAME_PCS_KIND, "the C2' opening runs over Goldilocks only"));
        }
        Some(opts.c2p.as_ref().ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "PcsKind::C2p without a C2' prover state"))?)
    } else {
        None
    };
    if x_r.len() != size {
        return Err(refuse(NAME_WEIGHT_RANGE, "the weight oracle has the wrong length"));
    }

    // 1. the multiplicities, constant flow; refuse an out-of-grid weight by name.
    let (mu_cnt, bad) = histogram_constant_flow(layout, cells)?;
    let mu_cnt = Sv(mu_cnt);
    if bad && !opts.cheat_skip_range_refusal {
        return Err(refuse(NAME_WEIGHT_RANGE, "a registered weight is outside the grid of its kind (|m| > M_k or off grid)"));
    }

    // 2. R_A: the absolute-value column and the multiplicities, with pads.
    let mut a_vec = Sv(vec![E3::<C>::ZERO; size]);
    let cc = layout.chunk_cells();
    for (c, kind) in layout.kinds.iter().enumerate() {
        if kind.a_prime_is_abs() || kind.a_prime_is_square() {
            for i in c * cc..(c + 1) * cc {
                // branchless on the secret (the branch is on the PUBLIC kind): |w| or w * w
                a_vec[i] = E3::<C>::from_i64(a_prime_ct(*kind, cells[i]));
            }
        }
    }
    let mut mu_vec = Sv(vec![E3::<C>::ZERO; size]);
    let t0 = layout.table_start();
    for (t, &m) in mu_cnt.iter().enumerate() {
        mu_vec[t0 + t] = E3::<C>::from_u64(m);
    }
    if !opts.drop_pads {
        if c2p.is_some() {
            fill_pad_base(&mut a_vec, layout.pad_start(), src).map_err(io)?;
            fill_pad_base(&mut mu_vec, layout.pad_start(), src).map_err(io)?;
        } else {
            fill_pad(&mut a_vec, layout.pad_start(), src).map_err(io)?;
            fill_pad(&mut mu_vec, layout.pad_start(), src).map_err(io)?;
        }
    }
    let mut r_a = match c2p {
        Some(h) => {
            let (a0, mu0) = (coord(&a_vec, 0), coord(&mu_vec, 0));
            c2p_do(h, |rp| rp.commit_a(&a0, &mu0)).map_err(|e| refuse(NAME_WEIGHT_RANGE, e))?
        }
        None => root_of(&mut [&mut a_vec, &mut mu_vec]),
    };
    if let Some(b) = opts.plant_leak_byte {
        r_a[0] = b;
    }
    if let Some(i) = opts.plant_leak_weight {
        r_a[0] = (cells[i] & 0xFF) as u8;
    }
    // The vectors the norm argument opens (Sv: scrubbed on drop).
    let aux_a = Sv(a_vec.0.clone());
    let aux_mu = Sv(mu_vec.0.clone());

    // 3. R_R, R_A, then alpha, beta.
    ts.absorb("R_R", r_r);
    ts.absorb("R_A", &r_a);
    let alpha: E3<C> = ts.challenge("alpha");
    let beta: E3<C> = ts.challenge("beta");
    let beta2 = beta * beta;

    // 4. the helper column h = 1 / d on the looked-up cells.
    let data = layout.data_cells();
    let mut ds = Sv(Vec::<E3<C>>::with_capacity(data));
    for (c, kind) in layout.kinds.iter().enumerate() {
        let kc = E3::<C>::from_u64(kind.code());
        for i in c * cc..(c + 1) * cc {
            ds.push(alpha - kc - beta * x_r[i] - beta2 * a_vec[i]);
        }
    }
    let hs = Sv(zkml_verifier::registration_v4::wrange::batch_inv(&ds)
        .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "d = 0 at a cell (probability 2^-190: draw again)"))?);
    let mut h_vec = Sv(vec![E3::<C>::ZERO; size]);
    h_vec[..data].copy_from_slice(&hs);
    if !opts.drop_pads {
        fill_pad(&mut h_vec, layout.pad_start(), src).map_err(io)?;
    }

    // 5. the mask block M: 5 n coefficients, then its pad slot.
    let mask_len = layout.mask_len();
    let coeffs: Sv<E3<C>> = Sv(match &opts.mask_override {
        Some(m) => {
            if m.len() != 5 * n {
                return Err(refuse(NAME_WEIGHT_RANGE, "mask override length"));
            }
            m.clone()
        }
        None => random_elems::<C>(src, 5 * n).map_err(io)?,
    });
    let mut m_vec = Sv(vec![E3::<C>::ZERO; mask_len]);
    m_vec[..5 * n].copy_from_slice(&coeffs);
    fill_pad(&mut m_vec, 5 * n, src).map_err(io)?;
    let r_h = match c2p {
        Some(h) => {
            let hc = [coord(&h_vec, 0), coord(&h_vec, 1), coord(&h_vec, 2)];
            let mc = [coord(&m_vec, 0), coord(&m_vec, 1), coord(&m_vec, 2)];
            c2p_do(h, |rp| rp.commit_h([&hc[0], &hc[1], &hc[2]], [&mc[0], &mc[1], &mc[2]])).map_err(|e| refuse(NAME_WEIGHT_RANGE, e))?
        }
        None => root_of(&mut [&mut h_vec, &mut m_vec]),
    };

    // 6. R_H, tau, lambda, S_H, eps.
    if !opts.late_mask_root {
        ts.absorb("R_H", &r_h);
    }
    let tau: Vec<E3<C>> = (0..n).map(|_| ts.challenge("tau")).collect();
    if opts.late_mask_root {
        ts.absorb("R_H", &r_h);
    }
    let lambda: E3<C> = ts.challenge("lambda");
    let half = E3::<C>::from_u64(1u64 << (n - 1));
    let q = |i: usize, x: E3<C>| -> E3<C> {
        if opts.drop_mask {
            return E3::<C>::ZERO;
        }
        let mut acc = E3::<C>::ZERO;
        let mut pw = E3::<C>::ONE;
        for j in 0..5 {
            acc = acc + coeffs[5 * i + j] * pw;
            pw = pw * x;
        }
        acc
    };
    let q01: Vec<E3<C>> = (0..n).map(|i| q(i, E3::ZERO) + q(i, E3::ONE)).collect();
    let s_h = q01.iter().fold(E3::<C>::ZERO, |a, v| a + *v) * half;
    ts.absorb("S_H", &s_h.to_bytes());
    let eps: E3<C> = ts.challenge("eps");

    // The reference opening reads the vectors in the clear (soundness tests only).
    let ref_payload = (opts.pcs == PcsKind::RefIdeal).then(|| {
        ref_payload_encode(&[
            vec![x_r.to_vec()],
            vec![a_vec.clone(), mu_vec.clone()],
            vec![h_vec.clone(), m_vec.clone()],
        ])
    });

    // 7. the sum-check on G0 + eps H, over dense folded tables.
    let g = layout
        .table_g(alpha, beta)
        .ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "a table tuple folds to alpha (draw again)"))?;
    let mut l_t = vec![E3::<C>::ZERO; size];
    let mut k_t = vec![E3::<C>::ZERO; size];
    for (c, kind) in layout.kinds.iter().enumerate() {
        for i in c * cc..(c + 1) * cc {
            l_t[i] = E3::ONE;
            k_t[i] = E3::<C>::from_u64(kind.code());
        }
    }
    let mut p_t = vec![E3::<C>::ZERO; size];
    for (t, gt) in g.iter().enumerate() {
        p_t[t0 + t] = *gt;
    }
    let mut eq_t = eq_table(&tau);
    let (mut mm, mut aa, mut hh, mut mu) = (Sv(x_r.to_vec()), a_vec, h_vec, mu_vec);
    let mut msgs: Vec<[E3<C>; 5]> = Vec::with_capacity(n);
    let mut r: Vec<E3<C>> = Vec::with_capacity(n);
    for i in 0..n {
        let len = mm.len();
        let mut gv = [E3::<C>::ZERO; 5];
        for j in 0..len / 2 {
            let at = |v: &[E3<C>], x: usize| -> E3<C> {
                let (lo, hi) = (v[2 * j], v[2 * j + 1]);
                lo + scale_small(hi - lo, x)
            };
            for (x, slot) in gv.iter_mut().enumerate() {
                let (m, a, h, mu_, l, k, p, e) =
                    (at(&mm, x), at(&aa, x), at(&hh, x), at(&mu, x), at(&l_t, x), at(&k_t, x), at(&p_t, x), at(&eq_t, x));
                let d = alpha - k - beta * m - beta2 * a;
                *slot = *slot + e * l * (h * d - E3::ONE) + lambda * (l * h - p * mu_);
            }
        }
        // the mask part: eps * sum over the free variables of H
        let nrem = 1u64 << (n - 1 - i);
        let bound: E3<C> = (0..i).fold(E3::<C>::ZERO, |a, l| a + q(l, r[l]));
        let later: E3<C> = ((i + 1)..n).fold(E3::<C>::ZERO, |a, l| a + q01[l]);
        for (x, slot) in gv.iter_mut().enumerate() {
            let mut hpart = (bound + q(i, E3::<C>::from_u64(x as u64))).scale(nrem);
            if i + 1 < n {
                hpart = hpart + later.scale(nrem / 2);
            }
            *slot = *slot + eps * hpart;
        }
        let mut b = Vec::with_capacity(5 * 24);
        for e in &gv {
            b.extend_from_slice(&e.to_bytes());
        }
        ts.absorb("msg", &b);
        let ri: E3<C> = ts.challenge("r");
        msgs.push(gv);
        r.push(ri);
        // Assigning a new `Sv` drops (and so scrubs) the old one.
        for v in [&mut mm, &mut aa, &mut hh, &mut mu] {
            let nv = folded(v, ri);
            *v = Sv(nv);
        }
        for v in [&mut l_t, &mut k_t, &mut p_t, &mut eq_t] {
            *v = folded(v, ri);
        }
    }
    if !opts.cheat_skip_range_refusal {
        // Honest witness: the round 0 identity holds. A fault here is a prover bug.
        let g0 = msgs[0];
        if g0[0] + g0[1] != eps * s_h {
            return Err(refuse(NAME_WEIGHT_RANGE, "internal: the witness does not satisfy the argument"));
        }
    }
    let h_r = hh[0];
    let mu_r = mu[0];
    let d_r = beta * mm[0] + beta2 * aa[0];
    let hm_r = (0..n).fold(E3::<C>::ZERO, |a, l| a + q(l, r[l]));
    let mut fb = Vec::with_capacity(4 * 24);
    for e in [h_r, d_r, mu_r, hm_r] {
        fb.extend_from_slice(&e.to_bytes());
    }
    ts.absorb("finals", &fb);
    let bind = ts.state_digest();
    ts.mark(Event::JointOpen { roots: 3, claims: 5 });

    let (pcs_kind, opening) = match opts.pcs {
        PcsKind::TrustingDev => (PCS_TRUSTING_DEV, Vec::new()),
        PcsKind::RefIdeal => (PCS_REF_IDEAL, ref_payload.expect("built for RefIdeal")),
        PcsKind::C2p => (PCS_C2P_V6, Vec::new()),
    };
    let proof = Proof {
        layout_id: layout.id,
        pcs_kind,
        layout_digest: layout.digest(),
        r_r: *r_r,
        r_a,
        r_h,
        s_h,
        msgs,
        h_r,
        d_r,
        mu_r,
        hm_r,
        opening,
    };
    if let Some(h) = c2p {
        // The opening is NOT taken here: the range claims wait for the norm argument, and the 1 joint
        // opening runs after both transcripts ([`finish_c2p`]). `proof.opening` stays empty until then.
        let bind = bind.ok_or_else(|| refuse(NAME_WEIGHT_RANGE, "the C2' opening needs the SHA-256 transcript"))?;
        let claims = zkml_verifier::registration_v4::wrange::open_claims(n, &r, beta, &proof);
        let cg = claims_gl(&claims)?;
        c2p_do(h, |rp| rp.stage(OpenWhich::Range, &bind, cg)).map_err(|e| refuse(NAME_WEIGHT_RANGE, e))?;
    }
    Ok((proof, RangeAux { a_vec: aux_a, mu_vec: aux_mu, r_a, c2p: None }))
}

fn folded<C: FieldCfg>(v: &[E3<C>], r: E3<C>) -> Vec<E3<C>> {
    (0..v.len() / 2).map(|j| v[2 * j] + (v[2 * j + 1] - v[2 * j]) * r).collect()
}

fn abs_branchless(w: i64) -> i64 {
    ct_abs(w)
}

/// `a'` of a cell: `|w|` (`down`, `o`) or `w * w` (`gate`, `up`), no branch on `w`.
#[inline(always)]
fn a_prime_ct(kind: zkml_verifier::registration_v4::wrange::Kind, w: i64) -> i64 {
    if kind.a_prime_is_abs() {
        ct_abs(w)
    } else {
        w.wrapping_mul(w)
    }
}

// ---------------------------------------------------------------------------
// the whole proof over the Fiat-Shamir transcript, and the registration file
// ---------------------------------------------------------------------------

pub const FS_DOMAIN: &[u8] = b"FASR-RWRANGE-v6zk-1";

/// Commit `X_R`, run the argument over a hash transcript. Returns the proof, `R_R`
/// and the events (the R-W3 rule runs over them in the tests).
pub fn prove_fs<C: FieldCfg>(
    layout: &Layout,
    cells: &[i64],
    src: &mut dyn PadSource,
    opts: &ProveOpts<C>,
) -> Result<(Proof<C>, Root, Vec<Event>), Refusal> {
    prove_fs_aux::<C>(layout, cells, src, opts).map(|(p, r, e, _, _)| (p, r, e))
}

/// [`prove_fs`], also returning the weight oracle and the `R_A` vectors (the norm argument opens them).
#[allow(clippy::type_complexity)]
pub fn prove_fs_aux<C: FieldCfg>(
    layout: &Layout,
    cells: &[i64],
    src: &mut dyn PadSource,
    opts: &ProveOpts<C>,
) -> Result<(Proof<C>, Root, Vec<Event>, Sv<E3<C>>, RangeAux<C>), Refusal> {
    prove_fs_aux_hdr::<C>(layout, cells, src, opts, None)
}

/// [`prove_fs_aux`] with the `REG14` header in the initial state of the transcript (`None` is
/// [`prove_fs_aux`]). A registration (`build_registration`) always runs under `Some` (P2-6).
#[allow(clippy::type_complexity)]
pub fn prove_fs_aux_hdr<C: FieldCfg>(
    layout: &Layout,
    cells: &[i64],
    src: &mut dyn PadSource,
    opts: &ProveOpts<C>,
    hdr: Option<&[u8; 14]>,
) -> Result<(Proof<C>, Root, Vec<Event>, Sv<E3<C>>, RangeAux<C>), Refusal> {
    let (x_r, r_r) = match (opts.pcs, opts.c2p.as_ref()) {
        (PcsKind::C2p, Some(h)) => commit_weights_c2p::<C>(layout, cells, src, h)?,
        (PcsKind::C2p, None) => return Err(refuse(NAME_WEIGHT_RANGE, "PcsKind::C2p without a C2' prover state")),
        _ => commit_weights::<C>(layout, cells, src)?,
    };
    let mut ts = Transcript::new_hdr(FS_DOMAIN, &layout.digest(), hdr);
    let (proof, mut aux) = prove_with_aux::<C, _>(layout, cells, &x_r, &r_r, src, &mut ts, opts)?;
    aux.c2p = opts.c2p.clone().filter(|_| opts.pcs == PcsKind::C2p);
    Ok((proof, r_r, ts.events, x_r, aux))
}

// ---------------------------------------------------------------------------
// the norm argument EW-N (Z3A-3), CPU reference
// ---------------------------------------------------------------------------

/// Options of the norm prover. The `cheat_*` switches build the best forged witness for the
/// refusal and removal-control tests; the honest tool never sets them.
pub struct NormOpts {
    pub pcs: PcsKind,
    /// TEST ONLY: do not refuse a column over its cap; write the low `K` bits of the (negative) slack.
    pub cheat_over_cap: bool,
    /// TEST ONLY: non-boolean slack that restores the identity (cell `t = 0` holds the whole slack),
    /// and the prover leaves the booleanity term out of its sum.
    pub cheat_non_boolean: bool,
    /// TEST ONLY: skip the no-wrap precondition of the field.
    pub skip_nowrap: bool,
    /// TEST ONLY (CC-28): absorb `R_Z` AFTER the `tau` challenges.
    pub late_mask_root: bool,
    /// The C2' prover state when `pcs` is [`PcsKind::C2p`] (the one of the range proof of the file).
    pub c2p: Option<C2pHandle>,
    /// The `REG14` header in the initial state of the norm transcript (`None`: no header).
    pub hdr: Option<[u8; 14]>,
}

impl Default for NormOpts {
    fn default() -> Self {
        NormOpts {
            pcs: PcsKind::TrustingDev,
            cheat_over_cap: false,
            cheat_non_boolean: false,
            skip_nowrap: false,
            late_mask_root: false,
            c2p: None,
            hdr: None,
        }
    }
}

/// **Prove W2, W2o and W4 over `R_A`** (see `ew.rs`, `# The norm argument`). `x_r` is the weight oracle
/// (only the reference opening reads it), `aux` the `R_A` vectors of the range proof of the same file.
/// A column over its cap is refused by the prover name BEFORE any commitment, unless a cheat switch is set.
/// Returns the bytes of the [`NormProof`]. Secret class: the column sums and the slack are [`Sv`].
#[allow(clippy::too_many_arguments)]
pub fn prove_norm<C: FieldCfg>(
    layout: &Layout,
    caps: &EwCaps,
    cells: &[i64],
    x_r: &[E3<C>],
    aux: &RangeAux<C>,
    r_r: &Root,
    src: &mut dyn PadSource,
    o: &NormOpts,
) -> Result<Vec<u8>, Refusal> {
    let efail = |name: &'static str, detail: String| Refusal { name, site: "E(W) prover", detail };
    let io = pad_refuse;
    let spec = NormSpec::new(layout, caps).map_err(|e| efail(ew::NAME_EW3, e))?;
    let c2p: Option<&C2pHandle> = if o.pcs == PcsKind::C2p {
        if C::ID != 1 {
            return Err(efail(zkml_verifier::registration_v4::v6zk::NAME_PCS_KIND, "the C2' opening runs over Goldilocks only".into()));
        }
        Some(o.c2p.as_ref().or(aux.c2p.as_ref()).ok_or_else(|| efail(ew::NAME_EW3, "PcsKind::C2p without a C2' prover state".into()))?)
    } else {
        None
    };
    if !o.skip_nowrap {
        spec.check_nowrap(C::P).map_err(|e| efail(ew::NAME_EW3, e))?;
    }
    if cells.len() != layout.data_cells() {
        return Err(efail(ew::NAME_EW3, format!("{} cells, the layout has {}", cells.len(), layout.data_cells())));
    }
    let n = spec.n;
    let size = 1usize << n;
    let cc = layout.chunk_cells();

    // 1. the slack bits: per matrix and column, `cap - sum_i a'`, in `K` bits.
    let mut z_vec = Sv(vec![E3::<C>::ZERO; size]);
    for m in &spec.mats {
        let nk = &spec.kinds[m.kind_ix];
        let cols = 1usize << nk.b;
        let mut sums = Sv(vec![0i128; cols]);
        for c in m.first_chunk..m.first_chunk + m.n_chunks {
            for off in 0..cc {
                sums[off & (cols - 1)] += i128::from(a_prime_ct(nk.kind, cells[c * cc + off]));
            }
        }
        for j in 0..cols {
            let slack = i128::from(nk.cap) - sums[j];
            if slack < 0 && !o.cheat_over_cap && !o.cheat_non_boolean {
                let name = if nk.kind.a_prime_is_abs() { ew::NAME_PROVER_L1 } else { ew::NAME_PROVER_L2 };
                return Err(efail(name, format!("a column of a {:?} matrix is over its cap {}", nk.kind, nk.cap)));
            }
            if o.cheat_non_boolean {
                z_vec[m.z_start + j] = E3::<C>::from_i64(slack as i64);
            } else {
                let s_tr = (slack as u128) & ((1u128 << nk.k_bits) - 1);
                for t in 0..nk.k_bits {
                    z_vec[m.z_start + (t << nk.b) + j] = E3::<C>::from_u64(((s_tr >> t) & 1) as u64);
                }
            }
        }
    }
    if c2p.is_some() {
        fill_pad_base(&mut z_vec, layout.pad_start(), src).map_err(io)?;
    } else {
        fill_pad(&mut z_vec, layout.pad_start(), src).map_err(io)?;
    }

    let mask_len = layout.mask_len();
    let coeffs: Sv<E3<C>> = Sv(random_elems::<C>(src, 5 * n).map_err(io)?);
    let mut m_vec = Sv(vec![E3::<C>::ZERO; mask_len]);
    m_vec[..5 * n].copy_from_slice(&coeffs);
    fill_pad(&mut m_vec, 5 * n, src).map_err(io)?;
    let r_z = match c2p {
        Some(h) => {
            let z0 = coord(&z_vec, 0);
            let mc = [coord(&m_vec, 0), coord(&m_vec, 1), coord(&m_vec, 2)];
            c2p_do(h, |rp| rp.commit_z(&z0, [&mc[0], &mc[1], &mc[2]])).map_err(|e| efail(ew::NAME_EW3, e))?
        }
        None => root_of(&mut [&mut z_vec, &mut m_vec]),
    };

    // 3. the transcript: R_R, R_A, R_Z, the combination, tau, lambda, S_H, eps.
    let mut ts = Transcript::new_hdr(ew::FS_EW_DOMAIN, &layout.digest(), o.hdr.as_ref());
    ts.absorb("R_R", r_r);
    ts.absorb("R_A", &aux.r_a);
    if !o.late_mask_root {
        ts.absorb("R_Z", &r_z);
    }
    let ch = spec.draw::<C, _>(&mut ts);
    let tau: Vec<E3<C>> = (0..n).map(|_| ts.challenge("tau")).collect();
    if o.late_mask_root {
        ts.absorb("R_Z", &r_z);
    }
    let lambda: E3<C> = ts.challenge("lambda");
    let half = E3::<C>::from_u64(1u64 << (n - 1));
    let q = |i: usize, x: E3<C>| -> E3<C> {
        let mut acc = E3::<C>::ZERO;
        let mut pw = E3::<C>::ONE;
        for j in 0..5 {
            acc = acc + coeffs[5 * i + j] * pw;
            pw = pw * x;
        }
        acc
    };
    let q01: Vec<E3<C>> = (0..n).map(|i| q(i, E3::ZERO) + q(i, E3::ONE)).collect();
    let s_h = q01.iter().fold(E3::<C>::ZERO, |a, v| a + *v) * half;
    ts.absorb("S_H", &s_h.to_bytes());
    let eps: E3<C> = ts.challenge("eps");

    let ref_payload = (o.pcs == PcsKind::RefIdeal).then(|| {
        ref_payload_encode(&[
            vec![x_r.to_vec()],
            vec![aux.a_vec.0.clone(), aux.mu_vec.0.clone()],
            vec![z_vec.0.clone(), m_vec.0.clone()],
        ])
    });

    // 4. the masked sum-check on G + eps H over dense folded tables.
    let (mut w_t, mut om_t, mut lz_t) = spec.dense(&ch);
    let mut eq_t = eq_table(&tau);
    let (mut aa, mut zz) = (Sv(aux.a_vec.0.clone()), z_vec);
    let mut msgs: Vec<[E3<C>; 5]> = Vec::with_capacity(n);
    let mut r: Vec<E3<C>> = Vec::with_capacity(n);
    for i in 0..n {
        let len = aa.len();
        let mut gv = [E3::<C>::ZERO; 5];
        for j in 0..len / 2 {
            let at = |v: &[E3<C>], x: usize| -> E3<C> {
                let (lo, hi) = (v[2 * j], v[2 * j + 1]);
                lo + scale_small(hi - lo, x)
            };
            for (x, slot) in gv.iter_mut().enumerate() {
                let (a, z, w, om, lz, e) = (at(&aa, x), at(&zz, x), at(&w_t, x), at(&om_t, x), at(&lz_t, x), at(&eq_t, x));
                let mut t = w * a + om * z;
                if !o.cheat_non_boolean {
                    t = t + lambda * e * lz * z * (E3::<C>::ONE - z);
                }
                *slot = *slot + t;
            }
        }
        let nrem = 1u64 << (n - 1 - i);
        let bound: E3<C> = (0..i).fold(E3::<C>::ZERO, |a, l| a + q(l, r[l]));
        let later: E3<C> = ((i + 1)..n).fold(E3::<C>::ZERO, |a, l| a + q01[l]);
        for (x, slot) in gv.iter_mut().enumerate() {
            let mut hpart = (bound + q(i, E3::<C>::from_u64(x as u64))).scale(nrem);
            if i + 1 < n {
                hpart = hpart + later.scale(nrem / 2);
            }
            *slot = *slot + eps * hpart;
        }
        let mut b = Vec::with_capacity(5 * 24);
        for e in &gv {
            b.extend_from_slice(&e.to_bytes());
        }
        ts.absorb("msg", &b);
        let ri: E3<C> = ts.challenge("r");
        msgs.push(gv);
        r.push(ri);
        for v in [&mut aa, &mut zz] {
            let nv = folded(v, ri);
            *v = Sv(nv);
        }
        for v in [&mut w_t, &mut om_t, &mut lz_t, &mut eq_t] {
            *v = folded(v, ri);
        }
    }
    if !(o.cheat_over_cap || o.cheat_non_boolean) {
        let g0 = msgs[0];
        if g0[0] + g0[1] != spec.constant(&ch) + eps * s_h {
            return Err(efail(ew::NAME_EW3, "internal: the witness does not satisfy the norm argument".into()));
        }
    }
    let (a_r, z_r) = (aa[0], zz[0]);
    let hm_r = (0..n).fold(E3::<C>::ZERO, |a, l| a + q(l, r[l]));
    let mut fb = Vec::with_capacity(3 * 24);
    for e in [a_r, z_r, hm_r] {
        fb.extend_from_slice(&e.to_bytes());
    }
    ts.absorb("finals", &fb);
    let bind = ts.digest();
    ts.mark(Event::JointOpen { roots: 3, claims: 4 });
    let (pcs_kind, opening) = match o.pcs {
        PcsKind::TrustingDev => (PCS_TRUSTING_DEV, Vec::new()),
        PcsKind::RefIdeal => (PCS_REF_IDEAL, ref_payload.expect("built for RefIdeal")),
        PcsKind::C2p => (PCS_C2P_V6, Vec::new()),
    };
    let p = NormProof::<C> { layout_id: layout.id, pcs_kind, r_a: aux.r_a, r_z, s_h, msgs, a_r, z_r, hm_r, opening };
    if let Some(h) = c2p {
        // Staged for the joint opening ([`finish_c2p`]); the norm proof carries no opening of its own.
        let claims = ew::norm_claims(n, &r, &p);
        let cg = claims_gl(&claims).map_err(|e| efail(e.name, e.detail))?;
        c2p_do(h, |rp| rp.stage(OpenWhich::Norm, &bind, cg)).map_err(|e| efail(ew::NAME_EW3, e))?;
    }
    Ok(p.to_bytes())
}

/// The shape of the registered model (Llama 3.2 1B, `L = 16`) and its RoPE record.
pub fn real_shape() -> (ShapeV6, u32, RopeV6) {
    (
        ShapeV6 { n_model_vars: 11, n_ff_vars: 13, n_dim_vars: 6, n_q_heads: 32, n_kv_heads: 8, n_vocab_vars: 17 },
        16,
        RopeV6 {
            n_dim_vars: 6,
            q_base: 0,
            theta_base: 500_000.0,
            llama3_scaling: Some((32.0, 1.0, 4.0, 8192)),
            table_format: 3,
        },
    )
}

pub struct BuildOpts<C: FieldCfg> {
    pub prove: ProveOpts<C>,
    pub stmt: u8,
    pub rv: u8,
    pub n_max: u32,
    /// TEST ONLY: caps for the tool-side E(W) predicates (the file carries the statement caps).
    pub tool_caps: Option<EwCaps>,
}

/// Build the `0xF6` artefact: E(W) tool predicates first (before `R_R` exists), then
/// the weight commitment, the R-WRANGE proof and the E(W) section. Returns the
/// registration, its bytes and `R_R`. No file is written here.
pub fn build_registration<C: FieldCfg>(
    layout: &Layout,
    cells: &[i64],
    mats: &[EwMatrix<'_>],
    src: &mut dyn PadSource,
    o: &BuildOpts<C>,
) -> Result<(RegistrationV6, Vec<u8>, Root), Refusal> {
    let caps = ew::statement_caps(o.stmt).ok_or_else(|| Refusal {
        name: ew::NAME_EW_CAP,
        site: "zkml_register",
        detail: format!("statement byte {:#04x} has no E(W) constants", o.stmt),
    })?;
    ew::tool_check(mats, &o.tool_caps.unwrap_or(caps))?;
    // Both argument transcripts start from the REG14 header (`rv`, `lp`, `N_max`) on every route.
    let hdr = zkml_verifier::registration_v4::v6zk::reg14_header(o.rv, LP_V6, o.n_max);
    if let Some(h) = o.prove.c2p.as_ref().filter(|_| o.prove.pcs == PcsKind::C2p) {
        c2p_do(h, |rp| if rp.header() == hdr { Ok(()) } else { Err("the C2' prover state holds another rv or N_max".into()) })
            .map_err(|e| refuse(NAME_WEIGHT_RANGE, e))?;
    }
    let (mut proof, r_r, _, x_r, aux) = prove_fs_aux_hdr::<C>(layout, cells, src, &o.prove, Some(&hdr))?;
    // The norm argument is attached where the no-wrap condition of the field holds for the caps;
    // elsewhere (the toy prime with the statement caps) the Phase 1 section stays.
    let section = match NormSpec::new(layout, &caps).and_then(|s| s.check_nowrap(C::P)) {
        Ok(()) => {
            let nopts = NormOpts { pcs: o.prove.pcs, c2p: o.prove.c2p.clone(), hdr: Some(hdr), ..Default::default() };
            let arg = prove_norm::<C>(layout, &caps, cells, &x_r, &aux, &r_r, src, &nopts)?;
            EwSection { caps, argument: Some((r_r, arg)) }
        }
        Err(_) if o.prove.pcs == PcsKind::C2p => {
            return Err(refuse(NAME_WEIGHT_RANGE, "the C2' joint opening needs the norm argument (R_Z); the no-wrap condition fails"));
        }
        Err(_) => EwSection::phase1(caps),
    };
    // **The 1 joint opening**, after both transcripts: R_A is opened once, under 1 fresh mask.
    if let Some(h) = o.prove.c2p.as_ref().filter(|_| o.prove.pcs == PcsKind::C2p) {
        proof.opening = finish_c2p(h)?;
    }
    let mut body = proof.to_bytes();
    body.extend_from_slice(&section.to_bytes());
    let (shape, n_layers, rope) = real_shape();
    let reg = RegistrationV6 {
        shape,
        n_layers,
        rope,
        r_r,
        rv: o.rv,
        lp: LP_V6,
        n_max: o.n_max,
        range_proof: Some(RangeProofV6 { absorbed_root: r_r, body }),
    };
    let bytes = reg.to_bytes();
    Ok((reg, bytes, r_r))
}

// ---------------------------------------------------------------------------
// toy weights (2 weight sets) and the simulator
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightSet {
    /// Small mantissas (an instruct-like spread).
    A,
    /// Wide mantissas with heavy tails (a base-like spread).
    B,
}

/// SplitMix64, as a stream of `u64` and unit floats.
pub struct Sm64(pub u64);

impl Sm64 {
    pub fn next_u64(&mut self) -> u64 {
        let mut p = SeededPad(self.0);
        let v = p.next();
        self.0 = p.0;
        v
    }
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Weights of a toy layout: per chunk, grid values of its kind (first cell of each
/// chunk is the largest magnitude, so `|m| = M_k` is in every set).
pub fn toy_weights(layout: &Layout, set: WeightSet, seed: u64) -> Vec<i64> {
    let mut rng = Sm64(seed ^ 0xA5A5_5A5A_1234_5678);
    let cc = layout.chunk_cells();
    let mut out = Vec::with_capacity(layout.data_cells());
    for kind in &layout.kinds {
        let grid = layout.kind_grid(*kind).map(|(_, g)| g).unwrap_or_else(|| vec![0]);
        let c = grid.len() / 2;
        for i in 0..cc {
            if i == 0 {
                out.push(*grid.last().expect("grid"));
                continue;
            }
            let u = rng.next_f64();
            let (scale, tail) = match set {
                WeightSet::A => (3.0, 0.0),
                WeightSet::B => (40.0, 0.05),
            };
            let k = if rng.next_f64() < tail { c } else { ((-(1.0 - u).ln() * scale) as usize).min(c) };
            let idx = if rng.next_u64() & 1 == 0 { c + k } else { c - k };
            out.push(grid[idx]);
        }
    }
    out
}

/// A simulated proof from the public layout alone (no weight): random roots, `S_H`
/// and messages that satisfy the round sums, random finals, and `hm_r` set by the
/// final identity. Accepted by [`zkml_verifier::registration_v4::wrange::verify_proof`]
/// under the trusting opening.
pub fn sim_proof<C: FieldCfg>(layout: &Layout, rng: &mut SeededPad) -> Proof<C> {
    let mut roots = [[0u8; 32]; 3];
    for r in roots.iter_mut() {
        let w = rng.words(1).expect("words");
        *r = w[0];
    }
    sim_proof_over_roots(layout, roots, rng)
}

/// [`sim_proof`] over GIVEN roots `[R_R, R_A, R_H]`: the transcript of a simulator that knows no
/// vector behind the roots (P2-B: the roots of an out-of-range witness, with the trusting header).
/// The challenges depend on the roots, so the rounds are consistent and the finals are free, with
/// `hm_r` solved from the final identity.
pub fn sim_proof_over_roots<C: FieldCfg>(layout: &Layout, roots: [Root; 3], rng: &mut SeededPad) -> Proof<C> {
    use zkml_verifier::registration_v4::wrange::interp5;
    let n = layout.n_vars as usize;
    let el = |rng: &mut SeededPad| random_elems::<C>(rng, 1).expect("words")[0];
    let mut ts = Transcript::new(FS_DOMAIN, &layout.digest());
    ts.absorb("R_R", &roots[0]);
    ts.absorb("R_A", &roots[1]);
    let alpha: E3<C> = ts.challenge("alpha");
    let beta: E3<C> = ts.challenge("beta");
    ts.absorb("R_H", &roots[2]);
    let tau: Vec<E3<C>> = (0..n).map(|_| ts.challenge("tau")).collect();
    let lambda: E3<C> = ts.challenge("lambda");
    let s_h = el(rng);
    ts.absorb("S_H", &s_h.to_bytes());
    let eps: E3<C> = ts.challenge("eps");
    let mut claim = eps * s_h;
    let mut msgs = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    for _ in 0..n {
        let mut g = [E3::<C>::ZERO; 5];
        for x in 1..5 {
            g[x] = el(rng);
        }
        g[0] = claim - g[1];
        let mut b = Vec::new();
        for e in &g {
            b.extend_from_slice(&e.to_bytes());
        }
        ts.absorb("msg", &b);
        let ri: E3<C> = ts.challenge("r");
        claim = interp5(&g, ri);
        msgs.push(g);
        r.push(ri);
    }
    let (h_r, d_r, mu_r) = (el(rng), el(rng), el(rng));
    let gt = layout.table_g(alpha, beta).expect("table folds apart from alpha");
    let eq_tau_r = tau.iter().zip(&r).fold(E3::<C>::ONE, |a, (t, ri)| {
        a * (*t * *ri + (E3::<C>::ONE - *t) * (E3::<C>::ONE - *ri))
    });
    let (l_c, kappa) = layout.selectors(&r);
    let p_r = layout.public_p(&r, &gt);
    let g0 = eq_tau_r * l_c * (h_r * (alpha - kappa - d_r) - E3::ONE) + lambda * (l_c * h_r - p_r * mu_r);
    let hm_r = (claim - g0) * eps.inv().expect("eps is nonzero");
    Proof {
        layout_id: layout.id,
        pcs_kind: PCS_TRUSTING_DEV,
        layout_digest: layout.digest(),
        r_r: roots[0],
        r_a: roots[1],
        r_h: roots[2],
        s_h,
        msgs,
        h_r,
        d_r,
        mu_r,
        hm_r,
        opening: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// S_reg statistics (CC-67): per-position 4-bit buckets of everything the wire shows
// ---------------------------------------------------------------------------

pub fn observation_names(n: usize) -> Vec<String> {
    let mut v = Vec::new();
    for r in ["R_R", "R_A", "R_H"] {
        for b in 0..32 {
            v.push(format!("{r}[{b}]"));
        }
    }
    for l in 0..3 {
        v.push(format!("S_H.l{l}"));
    }
    for i in 0..n {
        for x in 0..5 {
            for l in 0..3 {
                v.push(format!("msg{i}.g{x}.l{l}"));
            }
        }
    }
    for f in ["h_r", "d_r", "mu_r", "hm_r"] {
        for l in 0..3 {
            v.push(format!("{f}.l{l}"));
        }
    }
    v
}

fn bucket<C: FieldCfg>(limb: u64) -> u8 {
    (((limb as u128) * 16 / C::P as u128) as u8).min(15)
}

/// Every wire value of the proof (the opening is empty under the trusting kind), as
/// a 4-bit bucket per position (the high nibble of a root byte, `16 * limb / p`).
pub fn observe<C: FieldCfg>(p: &Proof<C>) -> Vec<u8> {
    let mut v = Vec::new();
    for r in [&p.r_r, &p.r_a, &p.r_h] {
        v.extend(r.iter().map(|b| b >> 4));
    }
    let mut el = |e: &E3<C>| v.extend(e.0.iter().map(|&l| bucket::<C>(l)));
    el(&p.s_h);
    for g in &p.msgs {
        for e in g {
            el(e);
        }
    }
    for e in [&p.h_r, &p.d_r, &p.mu_r, &p.hm_r] {
        el(e);
    }
    v
}

/// Per-position histograms of 16 buckets.
#[derive(Clone, Debug)]
pub struct Counts {
    pub n: usize,
    pub hist: Vec<[u32; 16]>,
}

impl Counts {
    pub fn new(positions: usize) -> Self {
        Counts { n: 0, hist: vec![[0; 16]; positions] }
    }
    pub fn add(&mut self, obs: &[u8]) {
        assert_eq!(obs.len(), self.hist.len(), "observation length");
        for (h, &b) in self.hist.iter_mut().zip(obs) {
            h[b as usize] += 1;
        }
        self.n += 1;
    }
    /// `chi^2` (15 df) of each position against the uniform law.
    pub fn chi_uniform(&self) -> Vec<f64> {
        let e = self.n as f64 / 16.0;
        self.hist.iter().map(|h| h.iter().map(|&o| (o as f64 - e).powi(2) / e).sum()).collect()
    }
    /// Two-sample `chi^2` (15 df) of each position (equal sample sizes).
    pub fn chi_two_sample(&self, other: &Counts) -> Vec<f64> {
        assert_eq!(self.n, other.n, "equal sample sizes");
        self.hist
            .iter()
            .zip(&other.hist)
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .filter(|(x, y)| **x + **y > 0)
                    .map(|(&x, &y)| (x as f64 - y as f64).powi(2) / (x + y) as f64)
                    .sum()
            })
            .collect()
    }
}

/// Per-position `chi^2` limit (15 df, p about 2e-7) and the aggregate band.
pub const CHI_POS_MAX: f64 = 60.0;

/// `(worst position, worst chi^2, aggregate ok)` of a `chi^2` vector.
pub fn chi_verdict(chi: &[f64]) -> (usize, f64, bool) {
    let (mut wi, mut wv) = (0usize, 0.0f64);
    for (i, &c) in chi.iter().enumerate() {
        if c > wv {
            wi = i;
            wv = c;
        }
    }
    let p = chi.len() as f64;
    let sum: f64 = chi.iter().sum();
    (wi, wv, sum <= 15.0 * p + 6.0 * (30.0 * p).sqrt())
}

pub fn write_obs(path: &std::path::Path, runs: &[Vec<u8>]) -> std::io::Result<()> {
    let mut s = String::new();
    for r in runs {
        let l: Vec<String> = r.iter().map(|b| b.to_string()).collect();
        s.push_str(&l.join(" "));
        s.push('\n');
    }
    std::fs::write(path, s)
}

pub fn candidate_reveals<C: FieldCfg>(layout: &Layout, p: &Proof<C>, candidate: &[i64]) -> bool {
    use zkml_verifier::registration_v4::wrange::{batch_inv, mle_eval};
    let n = layout.n_vars as usize;
    let mut ts = Transcript::new(FS_DOMAIN, &layout.digest());
    ts.absorb("R_R", &p.r_r);
    ts.absorb("R_A", &p.r_a);
    let alpha: E3<C> = ts.challenge("alpha");
    let beta: E3<C> = ts.challenge("beta");
    ts.absorb("R_H", &p.r_h);
    for _ in 0..n {
        let _: E3<C> = ts.challenge("tau");
    }
    let _: E3<C> = ts.challenge("lambda");
    ts.absorb("S_H", &p.s_h.to_bytes());
    let _: E3<C> = ts.challenge("eps");
    let mut r = Vec::with_capacity(n);
    for g in &p.msgs {
        let mut b = Vec::new();
        for e in g {
            b.extend_from_slice(&e.to_bytes());
        }
        ts.absorb("msg", &b);
        r.push(ts.challenge("r"));
    }
    let Ok((mu_cnt, bad)) = histogram_constant_flow(layout, candidate) else { return false };
    if bad {
        return false;
    }
    let size = layout.n_cells();
    let cc = layout.chunk_cells();
    let (mut h, mut mu) = (vec![E3::<C>::ZERO; size], vec![E3::<C>::ZERO; size]);
    let t0 = layout.table_start();
    for (t, &m) in mu_cnt.iter().enumerate() {
        mu[t0 + t] = E3::<C>::from_u64(m);
    }
    let mut ds = Vec::with_capacity(layout.data_cells());
    for (c, kind) in layout.kinds.iter().enumerate() {
        let kc = E3::<C>::from_u64(kind.code());
        for i in c * cc..(c + 1) * cc {
            let (xi, ai) = (layout.cell_value::<C>(*kind, candidate[i]), E3::<C>::from_i64(kind.a_prime(candidate[i])));
            ds.push(alpha - kc - beta * xi - beta * beta * ai);
        }
    }
    let Some(hs) = batch_inv(&ds) else { return false };
    h[..hs.len()].copy_from_slice(&hs);
    (mle_eval(&h, &r), mle_eval(&mu, &r)) == (p.h_r, p.mu_r)
}

/// Rank over `E` of the linear map from the `5 n` mask coefficients to
/// `(S_H, g_i(0..4))`, with the challenges fixed by a script (the interactive form).
pub fn mask_rank<C: FieldCfg>(layout: &Layout, cells: &[i64], seed: u64, drop_mask: bool) -> usize {
    let n = layout.n_vars as usize;
    let mut sp = SeededPad(seed);
    let (x_r, r_r) = commit_weights::<C>(layout, cells, &mut sp).expect("commit");
    let script = random_elems::<C>(&mut sp, 2 * n + 4).expect("script");
    let base = random_elems::<C>(&mut sp, 5 * n).expect("mask");
    let run = |c: &Vec<E3<C>>| -> Vec<E3<C>> {
        let mut pad = SeededPad(seed ^ 0x77);
        let mut ts = Scripted::<C> { script: script.clone(), pos: 0, events: Vec::new() };
        let opts = ProveOpts::<C> { mask_override: Some(c.clone()), drop_mask, ..Default::default() };
        let p = prove_with::<C, _>(layout, cells, &x_r, &r_r, &mut pad, &mut ts, &opts).expect("prove");
        let mut v = vec![p.s_h];
        for g in &p.msgs {
            v.extend_from_slice(g);
        }
        v
    };
    let v0 = run(&base);
    let mut rows: Vec<Vec<E3<C>>> = Vec::with_capacity(5 * n);
    for k in 0..5 * n {
        let mut c = base.clone();
        c[k] = c[k] + E3::<C>::ONE;
        let v = run(&c);
        rows.push(v.iter().zip(&v0).map(|(a, b)| *a - *b).collect());
    }
    rank_e3(rows)
}

/// Gaussian elimination over `E`.
pub fn rank_e3<C: FieldCfg>(mut m: Vec<Vec<E3<C>>>) -> usize {
    let cols = m.first().map_or(0, |r| r.len());
    let mut rank = 0;
    for c in 0..cols {
        let Some(piv) = (rank..m.len()).find(|&r| !m[r][c].is_zero()) else { continue };
        m.swap(rank, piv);
        let inv = m[rank][c].inv().expect("nonzero pivot");
        for r in 0..m.len() {
            if r != rank && !m[r][c].is_zero() {
                let f = m[r][c] * inv;
                for k in c..cols {
                    let t = m[rank][k] * f;
                    m[r][k] = m[r][k] - t;
                }
            }
        }
        rank += 1;
    }
    rank
}

use zkml_proto::resident::model::sound::LayerFieldWeights;
use zkml_reduction::fasr_next::field::canon as canon_b;
use zkml_reduction::goldilocks::Goldilocks as BF;
use zkml_verifier::registration_v4::wrange::{emb_bf16_abs_on_grid, Kind, EMB_BF16_J_MAX, NAME_WRANGE_EMB_BF16_EXP};

const P_GL: u64 = 0xFFFF_FFFF_0000_0001;

/// The centred integer `v * 2^f` of the base element with canonical word `c` (`f <= 40`).
pub fn signed_mantissa(c: u64, f: u32) -> i64 {
    let v = (((c as u128) << f) % u128::from(P_GL)) as u64;
    if v > P_GL / 2 { (i128::from(v) - i128::from(P_GL)) as i64 } else { v as i64 }
}

/// Is `u` a positive finite OCP E4M3 magnitude times `2^9` (the set `U1` of F-1)?
pub fn e4m3_unit(u: u64) -> bool {
    if u == 0 {
        return false;
    }
    if u < 8 {
        return true;
    }
    let sh = (63 - u.leading_zeros()) - 3;
    let mm = u >> sh;
    sh <= 14 && (mm << sh) == u && !(sh == 14 && mm == 15)
}

/// Is `a = |m|` on the grid of `kind`: `G_d` for the E4M3 kinds, the BF16 grid for `EmbBf16`?
/// `Zero` has only the cell 0.
pub fn kind_on_grid_abs(kind: Kind, a: u64) -> bool {
    match kind {
        Kind::EmbBf16 => emb_bf16_abs_on_grid(a),
        Kind::Zero => a == 0,
        k => a <= k.m_k() && on_grid_abs(a, k.d_max()),
    }
}

/// Is `a` in the positive grid `G_d` (`a = u * 2^j`, `u` in `U1`, `j <= d`) or zero?
pub fn on_grid_abs(a: u64, d: u32) -> bool {
    if a == 0 {
        return true;
    }
    let tz = a.trailing_zeros().min(d);
    (0..=tz).any(|j| e4m3_unit(a >> j))
}

enum XrData<'a> {
    Flat(&'a [BF]),
    /// Fused heads: `per_log` is `log2` of the cells of 1 head.
    Heads(&'a [Vec<BF>], u32),
}

struct XrSlot<'a> {
    name: String,
    kind: Kind,
    cells: usize,
    first_chunk: usize,
    data: XrData<'a>,
}

impl XrSlot<'_> {
    fn get(&self, idx: usize) -> Option<&BF> {
        match &self.data {
            XrData::Flat(v) => v.get(idx),
            XrData::Heads(h, per_log) => h.get(idx >> per_log)?.get(idx & ((1usize << per_log) - 1)),
        }
    }
}

/// What 1 chunk holds, counted without a branch on a value that leaves the function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChunkStat {
    pub nonzero: u64,
    pub max_abs: u64,
    pub off_grid: u64,
    /// Of `off_grid`: `EmbBf16` cells whose exponent is above `E_hi`.
    pub above_hi: u64,
}

/// The report of a full scan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XrReport {
    pub chunks: usize,
    pub nonzero: u64,
    pub off_grid: u64,
    /// `(kind, chunks, nonzero cells, off-grid cells, max |m|)` per kind, in `Kind` order.
    pub per_kind: Vec<(Kind, usize, u64, u64, u64)>,
    /// The first chunk with an off-grid cell, as `(chunk index, slot name)`: public layout data only.
    /// No cell index and no mantissa leaves the scan (Secret class).
    pub first_off: Option<(usize, String, Kind)>,
    /// Off-grid cells per slot (only slots with some), in slot order.
    pub off_by_slot: Vec<(String, u64)>,
    /// Some `EmbBf16` cell has an exponent above `E_hi`.
    pub above_hi: bool,

    pub digest: [u8; 32],
}

/// The refusal text of a model that does not fit the layout.
pub const NAME_XR_SHAPE: &str = "the model tensors do not fit the canonical X_R layout";

pub struct XrMapper<'a> {
    layout: &'a Layout,
    slots: Vec<XrSlot<'a>>,
}

impl<'a> XrMapper<'a> {
    /// The mapper of `layout` (dyadic, canonical order) over the field tensors of the trunk. Refuses
    /// by name a layout that is not the canonical order of these tensors, a tensor larger than its
    /// slot, and a fused matrix that is not `2^k` cells.
    pub fn new(
        layout: &'a Layout,
        embed: &'a [BF],
        unemb: &'a [BF],
        fw: &'a [LayerFieldWeights],
    ) -> Result<XrMapper<'a>, Refusal> {
        let bad = |why: String| refuse(NAME_WEIGHT_RANGE, format!("{NAME_XR_SHAPE}: {why}"));
        if !layout.dyadic {
            return Err(bad("the layout is not dyadic".into()));
        }
        let cc = layout.chunk_cells();
        let l = fw.len();
        let mut spec: Vec<(String, Kind, usize, XrData<'a>)> = Vec::new();
        spec.push(("embedding".into(), Kind::EmbBf16, 1 << 28, XrData::Flat(embed)));
        spec.push(("unembedding".into(), Kind::Embed, 1 << 28, XrData::Flat(unemb)));
        for (i, w) in fw.iter().enumerate() {
            spec.push((format!("gate_{i}"), Kind::Gate, 1 << 24, XrData::Flat(&w.gate)));
            spec.push((format!("up_{i}"), Kind::Up, 1 << 24, XrData::Flat(&w.up)));
            spec.push((format!("down_{i}"), Kind::Down, 1 << 24, XrData::Flat(&w.down)));
        }
        let fused = |name: &str, kind: Kind, cells: usize, h: &'a [Vec<BF>]| -> Result<(String, Kind, usize, XrData<'a>), Refusal> {
            let per = h.first().map_or(0, Vec::len);
            let hv = h.len().next_power_of_two();
            if per == 0 || !per.is_power_of_two() || h.iter().any(|x| x.len() != per) || hv * per != cells {
                return Err(bad(format!("{name}: the fused head matrix is not {cells} cells")));
            }
            Ok((name.to_string(), kind, cells, XrData::Heads(h, per.trailing_zeros())))
        };
        for (i, w) in fw.iter().enumerate() {
            spec.push(fused(&format!("wq_{i}"), Kind::Q, 1 << 22, &w.wq)?);
            spec.push(fused(&format!("wo_{i}"), Kind::O, 1 << 22, &w.wo)?);
        }
        for (i, w) in fw.iter().enumerate() {
            spec.push(fused(&format!("wk_{i}"), Kind::K, 1 << 20, &w.wk)?);
            spec.push(fused(&format!("wv_{i}"), Kind::V, 1 << 20, &w.wv)?);
        }
        let mut slots = Vec::with_capacity(spec.len());
        let mut kinds: Vec<Kind> = Vec::with_capacity(layout.kinds.len());
        for (name, kind, cells, data) in spec {
            let len = match &data {
                XrData::Flat(v) => v.len(),
                XrData::Heads(h, per_log) => h.len() << per_log,
            };
            if len > cells {
                return Err(bad(format!("{name}: {len} cells, the slot holds {cells}")));
            }
            slots.push(XrSlot { name, kind, cells, first_chunk: kinds.len(), data });
            kinds.extend(std::iter::repeat(kind).take(cells / cc));
        }
        if kinds != layout.kinds {
            return Err(bad(format!("{l} layers: the chunk kinds differ from the layout (id {})", layout.id)));
        }
        Ok(XrMapper { layout, slots })
    }

    pub fn chunks(&self) -> usize {
        self.layout.kinds.len()
    }

    fn slot_of(&self, c: usize) -> &XrSlot<'a> {
        &self.slots[self.slots.partition_point(|s| s.first_chunk <= c) - 1]
    }

    /// Fill chunk `c` with the integer mantissas. An off-grid cell is written as 0 and counted:
    /// the caller refuses on `off_grid > 0` ([`XrMapper::cells`] and [`XrMapper::scan`] do).
    pub fn fill_chunk(&self, c: usize, out: &mut [i64]) -> ChunkStat {
        let cc = self.layout.chunk_cells();
        assert_eq!(out.len(), cc, "one chunk");
        let slot = self.slot_of(c);
        let base = (c - slot.first_chunk) * cc;
        let (f, kind) = (self.layout.frac_of(slot.kind), slot.kind);
        let mut st = ChunkStat::default();
        for (j, o) in out.iter_mut().enumerate() {
            let cw = slot.get(base + j).map_or(0, |b| canon_b(*b));
            if cw == 0 {
                *o = 0;
                continue;
            }
            let m = signed_mantissa(cw, f);
            let a = m.unsigned_abs();
            if kind_on_grid_abs(kind, a) {
                *o = m;
                st.nonzero += 1;
                st.max_abs = st.max_abs.max(a);
            } else {
                *o = 0;
                st.off_grid += 1;
                st.above_hi += u64::from(kind == Kind::EmbBf16 && a >> (EMB_BF16_J_MAX + 8) != 0);
            }
        }
        st
    }

    /// The name of the slot that holds chunk `c`.
    pub fn slot_name(&self, c: usize) -> &str {
        &self.slot_of(c).name
    }

    /// Every cell of `X_R` (`layout.data_cells()` mantissas) in a scrubbing vector. For small
    /// layouts and tests only: the real layout has 1.5G cells. A refusal names the first chunk with
    /// an off-grid cell (public: chunk index, kind, slot) and never a cell index or a value.
    pub fn cells(&self) -> Result<Sv<i64>, Refusal> {
        let cc = self.layout.chunk_cells();
        let mut all = Sv(vec![0i64; self.layout.data_cells()]);
        for (c, buf) in all.chunks_mut(cc).enumerate() {
            let st = self.fill_chunk(c, buf);
            if st.off_grid > 0 {
                return Err(self.off_grid_refusal(c, st.above_hi > 0));
            }
        }
        Ok(all)
    }

    /// The refusal of chunk `c`: public layout data only (Secret class: no cell, no value, no count).
    fn off_grid_refusal(&self, c: usize, above_hi: bool) -> Refusal {
        let name = if above_hi { NAME_WRANGE_EMB_BF16_EXP } else { NAME_WEIGHT_RANGE };
        refuse(
            name,
            format!("chunk {c} of kind {:?} (slot {}) holds a cell that is not on the grid of its kind", self.layout.kinds[c], self.slot_name(c)),
        )
    }

    /// Scan every chunk in parallel without holding the cells: counts, a digest, the first
    /// off-grid cell. The digest is over the layout digest and the digest of each chunk.
    pub fn scan(&self) -> XrReport {
        use rayon::prelude::*;
        let cc = self.layout.chunk_cells();
        let per: Vec<(ChunkStat, [u8; 32])> = (0..self.chunks())
            .into_par_iter()
            .map(|c| {
                // Secret class: both buffers scrub on drop and on unwind.
                let mut buf = Sv(vec![0i64; cc]);
                let st = self.fill_chunk(c, &mut buf);
                let mut h = Sha256::new();
                h.update(b"FASR-XR-CHUNK-v1");
                h.update(&(c as u32).to_le_bytes());
                let bytes: Sv<u8> = Sv(buf.iter().flat_map(|m| m.to_le_bytes()).collect());
                h.update(&bytes);
                (st, h.finalize())
            })
            .collect();
        let mut top = Sha256::new();
        top.update(b"FASR-XR-MAP-v1");
        top.update(&self.layout.digest());
        let mut per_kind: Vec<(Kind, usize, u64, u64, u64)> = Vec::new();
        let (mut nonzero, mut off_grid, mut first_off, mut above_hi) = (0u64, 0u64, None, false);
        let mut off_by_slot: Vec<(String, u64)> = Vec::new();
        for (c, (st, dg)) in per.iter().enumerate() {
            top.update(dg);
            nonzero += st.nonzero;
            off_grid += st.off_grid;
            if st.off_grid > 0 {
                match off_by_slot.iter_mut().find(|e| e.0 == self.slot_name(c)) {
                    Some(e) => e.1 += st.off_grid,
                    None => off_by_slot.push((self.slot_name(c).to_string(), st.off_grid)),
                }
            }
            let k0 = self.layout.kinds[c];
            if st.off_grid > 0 {
                above_hi |= st.above_hi > 0;
                if first_off.is_none() {
                    first_off = Some((c, self.slot_name(c).to_string(), k0));
                }
            }
            let k = self.layout.kinds[c];
            match per_kind.iter_mut().find(|e| e.0 == k) {
                Some(e) => {
                    e.1 += 1;
                    e.2 += st.nonzero;
                    e.3 += st.off_grid;
                    e.4 = e.4.max(st.max_abs);
                }
                None => per_kind.push((k, 1, st.nonzero, st.off_grid, st.max_abs)),
            }
        }
        per_kind.sort_by_key(|e| e.0);
        XrReport { chunks: per.len(), nonzero, off_grid, per_kind, first_off, off_by_slot, above_hi, digest: top.finalize() }
    }
}

impl XrReport {
    /// Refuse by name when any cell is off the grid of its kind. The text carries the first chunk,
    /// its slot and its kind (public layout data) and nothing derived from a cell value: no
    /// index inside the slot, no mantissa, no count, no `max |m|`.
    pub fn strict(&self) -> Result<(), Refusal> {
        match &self.first_off {
            None if self.off_grid == 0 => Ok(()),
            first => {
                let (c, slot, kind) = first.clone().unwrap_or((0, String::new(), Kind::Zero));
                let name = if self.above_hi { NAME_WRANGE_EMB_BF16_EXP } else { NAME_WEIGHT_RANGE };
                Err(refuse(name, format!("chunk {c} of kind {kind:?} (slot {slot}) holds a cell that is not on the grid of its kind")))
            }
        }
    }
}
