use crate::goldilocks::{Goldilocks, Ext};
use crate::transcript::Transcript;
use ark_ff::{BigInteger, FftField, PrimeField, Zero};
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
use rayon::prelude::*;
// Keccak-256 (Ethereum-style padding) matches the GPU Merkle kernel
// (cuda/keccak_merkle.cu), so CPU-built and GPU-built roots are identical.
use sha3::{Digest, Keccak256};

/// eq(z, ·) weights, z[0] = LSB. A full tensor product, so it factors at any
/// prefix/suffix split -- what lets Ligero reshape the poly into a matrix.
pub use crate::goldilocks::eq_weights;

pub fn dot<F: PrimeField>(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).fold(F::zero(), |s, (x, y)| s + *x * *y)
}

/// **THE REFERENCE RS ENCODE.** Rate-1/2 Reed–Solomon: the size-`2m` DFT of the
/// zero-padded message, in natural order.
///
/// Kept as the definition `zkml_proto::hash_pcs::RsEncoder` is gated against ,
/// see `the_precomputed_encoder_is_bit_exact_with_the_reference`. The commit path
/// no longer calls it; [`LigeroPcs::verify_base`] still does (once per opening, on
/// a single row, where the setup cost is the whole cost and there is nothing to
/// amortize it over).
pub fn rs_encode<F: FftField>(msg: &[F]) -> Vec<F> {
    let domain = Radix2EvaluationDomain::<F>::new(msg.len() * 2).unwrap();
    domain.fft(msg)
}

/// [`rs_encode`] with the codeword length given EXPLICITLY rather than implied by
/// the message length.
///
/// Needed because a hiding message ([`pad_len`]) is `m_cols + pad` long and is
/// still encoded over the SAME size-`n_enc = 2·m_cols` domain the commitment was
/// built on: the pad is spent on RATE, not on transform size, which is the whole
/// reason the mitigation is cheap. `rs_encode(msg)` is `rs_encode_to(msg,
/// 2·msg.len())`.
pub fn rs_encode_to<F: FftField>(msg: &[F], n_enc: usize) -> Vec<F> {
    assert!(msg.len() <= n_enc, "message ({}) longer than the codeword ({n_enc})", msg.len());
    let domain = Radix2EvaluationDomain::<F>::new(n_enc).unwrap();
    let mut m = msg.to_vec();
    m.resize(n_enc, F::zero());
    domain.fft(&m)
}

/// [`rs_encode_to`] for a GF(p²) message: `encode(v)[j] = P_v(gʲ)` at every
/// `j < n_enc`, the value [`horner_ext`] computes at one `j`.
///
/// Two BASE-field DFTs, one per coordinate, over the same
/// `Radix2EvaluationDomain::<Goldilocks>` (natural order) `verify_ext` takes
/// `gʲ` from. Exact because every twiddle is base: `gʲ·(a + b·X) = gʲ·a +
/// gʲ·b·X`, so `P_v(gʲ) = P_{v.c0}(gʲ) + P_{v.c1}(gʲ)·X`. Not `fft` over
/// `Goldilocks2` itself: it agrees today (ark-ff 0.6 lifts the base two-adic
/// root) but pays a full GF(p²) multiply per butterfly and rests the domain on
/// that library choice. Gated by
/// `the_encoded_row_agrees_with_horner_at_every_query`.
pub fn rs_encode_ext_to(v: &[Ext], n_enc: usize) -> Vec<Ext> {
    use crate::goldilocks::{ext_coords, ext_from_coords, EXT_DEGREE};
    use rayon::prelude::*;
    let enc: Vec<Vec<Goldilocks>> = (0..EXT_DEGREE)
        .into_par_iter()
        .map(|i| rs_encode_to(&v.iter().map(|e| ext_coords(e)[i]).collect::<Vec<_>>(), n_enc))
        .collect();
    (0..enc[0].len()).map(|j| ext_from_coords(core::array::from_fn(|i| enc[i][j]))).collect()
}

pub fn pad_len(n_vars: usize, queries: usize, hide: bool) -> usize {
    if hide && queries >= zkml_verifier::sound_inference::MIN_PCS_QUERIES {
        hiding_pad_len(n_vars, queries)
    } else {
        0
    }
}

pub const MIN_SOUNDNESS_BITS: f64 = 100.0;

pub fn hiding_is_a_promise_here(n_vars: usize, queries: usize, hide: bool) -> bool {
    if !hide {
        return true;
    }
    let pad = pad_len(n_vars, queries, true);
    // THE FULL `K·T`, not merely "some pad": the promise `k·T <= pad` is what
    // [`K_MAX_OPENINGS`] means, and a truncated pad masks fewer openings than the
    // commitment is allowed to serve.
    pad == K_MAX_OPENINGS * queries
        && pcs_soundness_bits(n_vars, queries, pad) >= MIN_SOUNDNESS_BITS
}

/// [`pad_len`] as a PURE function of the shape: what the pad would be if hiding
/// were on. Exists so the soundness gate can price both arms in one process.
pub fn hiding_pad_len(n_vars: usize, queries: usize) -> usize {
    let m_cols = 1usize << lc_split(n_vars, queries);
    (K_MAX_OPENINGS * queries).min(m_cols / 2)
}

pub fn pcs_soundness_bits(n_vars: usize, queries: usize, pad: usize) -> f64 {
    let m_cols = 1usize << lc_split(n_vars, queries);
    let n_enc = 2.0 * m_cols as f64;
    let msg = (m_cols + pad) as f64;
    let rho = msg / n_enc;
    let t = queries as f64;
    let bits_a = t * (2.0 / (1.0 + rho)).log2();
    let bits_b = t * (n_enc / (msg - 1.0).max(1.0)).log2();
    bits_a.min(bits_b)
}

pub fn hash_col<F: PrimeField>(col: &[F]) -> [u8; 32] {
    // The census counter: one element hashed WAS one heap allocation, so this is
    // the count of allocations the stack buffer below deletes. Read by
    // `zkml_proto::verifier_boundary::f64_census`; a no-op unless `ZKML_PROFILE=1`.
    crate::profile::hist("hash_col.elems", 0, col.len() as u128);
    let mut h = Keccak256::new();
    let w = crate::transcript::fe_bytes::<F>();
    let mut buf = [0u8; crate::transcript::MAX_FE_BYTES];
    for x in col {
        crate::transcript::encode_fe(x, &mut buf[..w]);
        h.update(&buf[..w]);
    }
    h.finalize().into()
}

pub fn hash_pair(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut h = Keccak256::new();
    h.update(a);
    h.update(b);
    h.finalize().into()
}

pub fn verify_path(mut h: [u8; 32], mut idx: usize, path: &[[u8; 32]], root: &[u8; 32]) -> bool {
    for s in path {
        h = if idx & 1 == 0 { hash_pair(&h, s) } else { hash_pair(s, &h) };
        idx >>= 1;
    }
    &h == root
}

pub fn absorb_opening<F: PrimeField>(t: &mut Transcript, v: &[F]) {
    t.absorb_field_elements(v);
}

/// [`absorb_opening`] for a GF(p²) row-combination: both coordinates, so the
/// whole claimed opening is fixed before the query set is drawn.
pub fn absorb_opening_ext(t: &mut Transcript, v: &[Ext]) {
    t.absorb_ext_slice(v);
}

pub fn absorb_mask_root_and_claim(
    t: &mut Transcript,
    mask_root: &[u8; 32],
    value: Ext,
) -> Ext {
    t.absorb_bytes(mask_root);
    t.absorb_field_elements(&crate::goldilocks::ext_coords(&value));
    crate::goldilocks::challenge_goldilocks2(t)
}

/// Leaf of the mask tree: one GF(p²) codeword symbol, hashed as the two-element
/// base column `[c0, c1]` so [`hash_col`] and [`verify_path`] serve both trees.
pub fn hash_mask_leaf(e: &Ext) -> [u8; 32] {
    hash_col(&crate::goldilocks::ext_coords(e))
}

pub fn challenge_index<F: PrimeField>(t: &mut Transcript, n: usize) -> usize {
    let f: F = t.challenge_field_element();
    (f.into_bigint().as_ref()[0] as usize) % n
}

pub use crate::goldilocks::lift as lift2;

/// eq(z, ·) weights over GF(p²), z[0] = LSB (matches the base [`eq_weights`]).
pub use crate::goldilocks::eq_weights as eq_weights_gl2;

/// Horner evaluation of the polynomial with GF(p²) coefficients `coeffs` at a
/// BASE point `x`: i.e. `encode(coeffs)[j]` for `x = gʲ`, since RS-encode(msg)
/// evaluates the coeff-poly `msg` over the domain (`fft` output `[j] = P(gʲ)`).
pub fn horner_ext(coeffs: &[Ext], x: Goldilocks) -> Ext {
    let xe = lift2(x);
    coeffs.iter().rev().fold(Ext::zero(), |acc, &c| acc * xe + c)
}

/// The row/column split of the Ligero matrix: `m_cols = 2^lc`,
/// `m_rows = 2^(n_vars − lc)`.
///
/// **A function of `(n_vars, queries)`, both PUBLIC, and of nothing else.** The
/// verifier derives it exactly as the prover does; it is never read off a proof
/// (see [`FS-ordering`](crate::hash_pcs::LigeroPcs::verify_base): anything the
/// verifier is handed rather than derives is the defect class this avoids).
///
/// The protocol used to use the balanced `n_vars / 2`, which is NOT size-optimal.
/// An opening pays, in bytes:
///
/// - `8 · T · m_rows` for the `T` queried codeword columns (base elements), and
/// - `16 · m_cols` for the row-combination `v` (GF(p²) elements).
///
/// At `T = 40` that is a 20:1 cost asymmetry the balanced split ignores.
/// Minimising `16·2^lc + 8·T·2^(n_vars−lc)` gives the continuous optimum
/// `lc = (n_vars + log₂(T/2)) / 2`, and the cost grows as `√T` rather than `T`
/// once the split moves with it: which is why raising the soundness parameter
/// is not a byte tax. See [`zkml_verifier::sound_inference::MIN_PCS_QUERIES`]
/// for what `T` buys.
///
/// Implemented as a direct integer minimisation rather than the closed form:
/// `lc` must be *bit-identical* between prover and verifier, and `f64::log2` is
/// not a value the protocol should depend on. 30 iterations of integer
/// arithmetic also state the cost model in the code instead of in a comment.
pub fn lc_split(n_vars: usize, queries: usize) -> usize {

    let byte_cost = |lc: &usize| (2u128 << lc) + (queries as u128) * (1u128 << (n_vars - lc));
    // **AND IT MUST LEAVE ROOM FOR THE PAD.** [`hiding_pad_len`] is capped at
    // `m_cols/2`: past that the rate exceeds 3/4 and the code's distance
    // collapses: so a split chosen on bytes ALONE can leave no room for
    // `K_MAX_OPENINGS·T` coefficients and silently truncate the pad below what a
    // single opening reveals, i.e. hide nothing. Filtering the candidates is
    // integer-only, which matters: `lc` must be bit-identical between prover and
    // verifier and `f64::log2` is not a value the protocol may depend on.
    //
    // **A PURE FUNCTION OF `(n_vars, queries)`, and that is load-bearing.**
    // Deliberately NOT a function of the hiding bit, even though the pad it makes
    // room for is. `lc_split` has 36 call sites across the two `hash_pcs`
    // modules, several inside rayon regions; when the bit was an ambient
    // thread-local a flag-dependent split would have let prover and verifier: or
    // two halves of one commit: disagree about the matrix shape depending on
    // which thread ran, silently. The bit is a per-commitment VALUE now
    // ([`LigeroCommitment::hide`]) rather than an ambient read, but the rule
    // stands for a second reason that outlives the thread-local: the matrix
    // shape is what the Merkle tree is built over, so a hidden and an open
    // commitment of the same tensor must still be the same shape, or the two
    // cases stop being comparable at all. The unpadded arm pays a slightly larger
    // `lc` for that.
    let need = K_MAX_OPENINGS * queries;
    (0..=n_vars)
        .filter(|&lc| queries < MIN_SHIPPED_QUERIES || (1usize << lc) / 2 >= need)
        .min_by_key(byte_cost)

        .unwrap_or_else(|| (0..=n_vars).min_by_key(byte_cost).unwrap_or(0))
}

pub const K_MAX_OPENINGS: usize = 6;

const MIN_SHIPPED_QUERIES: usize = 342;

/// The Ligero public parameter set. `queries` is `T`, the soundness parameter ,
/// PUBLIC, and never read off a proof (see [`LigeroPcs::verify_base`]).
pub struct LigeroPcs {
    pub queries: usize,
}

impl LigeroPcs {

    pub fn shipped() -> Self {
        LigeroPcs { queries: zkml_verifier::sound_inference::MIN_PCS_QUERIES }
    }
}

pub const HIDING_PCS_QUERIES: usize = 342;

/// A Ligero commitment: a Merkle root, **and whether this particular commitment
/// carries a hiding pad**.
///
/// # Why the bit lives here and not on [`LigeroPcs`]
///
/// The decision is per COMMITMENT, not per parameter set: the three cases the
/// privacy programme has to express are "open weights + public prompt" (nothing
/// hidden: what ships), "private prompt" (`x0` hidden, weights recognisable so
/// the auditor can still pin WHICH MODEL RAN) and "closed weights" (weights
/// hidden). One `LigeroPcs` is threaded through a whole-model verify by
/// reference and reaches every opening, so a bit on it could not tell those
/// apart; a commitment object is already per tensor and already travels to all
/// 35 `verify_ext` sites on the sound-inference path, next to the point and the
/// opening.
///
/// # Who sets it, on each side
///
/// * **Prover**: [`MultilinearPcs::commit`](../../zkml_proto/hash_pcs/trait.MultilinearPcs.html)
///   sets it from the pad it actually drew, so the object cannot claim one thing
///   and hold another, and `verifier_boundary::statement_of` reads the published
///   policy back off these commitments rather than off a parameter that could
///   drift from them.
/// * **Auditor**: `verifier_boundary::verify_sound_inference_layers` builds
///   every commitment it checks from `stmt.hiding`, so the bit is DERIVED from
///   the statement. Nothing reads it off the wire.
/// * **Decoded from a proof** ([`crate::proof_wire`]): `false`. The
///   intermediate commitments inside a `ModelSoundProof` (the SiLU anchor, the
///   LogUp helper columns, the committed requant/wide-exp/cast columns) are the
///   ACTIVATION class; where `HidingPolicy::ACTIVATIONS` governs one (the fused
///   wide-exp column, the MLP gate LogUp) the auditor rebuilds the commitment
///   from its root with the DERIVED class. Silence would be the wrong answer
///   here: see the `Default` note.
///
/// **NO `Default`, deliberately.** A defaulted `hide` is exactly the
/// "flag-looks-on-but-is-not" defect this change exists to remove: every
/// construction site must say which case it is in, and the compiler is what
/// makes it say so.
#[derive(Clone)]
pub struct LigeroCommitment {
    pub root: [u8; 32],
    /// Does this commitment's message carry [`pad_len`]'s uniform coefficients?
    pub hide: bool,
}

impl LigeroCommitment {
    /// A commitment with NO hiding pad: the open-weights, public-prompt case
    /// that ships today, and the only thing a bare root can honestly mean.
    pub fn open(root: [u8; 32]) -> Self {
        LigeroCommitment { root, hide: false }
    }

    /// A commitment whose class the caller has just read off a
    /// `HidingPolicy`. Spelled out so the call sites read as the policy lookup
    /// they are.
    pub fn with_hiding(root: [u8; 32], hide: bool) -> Self {
        LigeroCommitment { root, hide }
    }
}

/// A base-field Ligero opening: the claimed row-combination `v` plus `T` queried
/// codeword columns with their Merkle paths.
///
/// Fields are private and there is no `&mut` accessor: an opening cannot be
/// edited in place. It CAN be built from parts ([`LigeroProof::from_parts`]) ,
/// which is what a deserializer and a forgery gate both need, and neither is a
/// trust boundary, because [`LigeroPcs::verify_base`] validates every shape it
/// depends on against the PUBLIC `n_vars` and `T`.
pub struct LigeroProof<F: FftField> {
    v: Vec<F>,
    cols: Vec<(usize, Vec<F>, Vec<[u8; 32]>)>,
}

impl<F: FftField> LigeroProof<F> {
    pub fn from_parts(v: Vec<F>, cols: Vec<(usize, Vec<F>, Vec<[u8; 32]>)>) -> Self {
        LigeroProof { v, cols }
    }
    pub fn v(&self) -> &Vec<F> {
        &self.v
    }
    #[allow(clippy::type_complexity)]
    pub fn cols(&self) -> &Vec<(usize, Vec<F>, Vec<[u8; 32]>)> {
        &self.cols
    }
}

/// [`LigeroProof`] for a base-committed poly opened at a GF(p²) point: the shape
/// the resident sound prover produces for EVERY weight.
pub struct LigeroProofExt {
    v: Vec<Ext>,
    cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>,
    /// **THE MASK ROW** (channel B, [`absorb_mask_root_and_claim`]): the root
    /// of `Enc(r)`, `Some` iff the commitment hides. `None` on an open
    /// commitment, whose opening is byte-identical to v16.
    mask_root: Option<[u8; 32]>,
    /// `(Enc(r)[j], path)` for `j = cols[k].0`, aligned with `cols`. Empty iff
    /// `mask_root` is `None`.
    mask_cols: Vec<(Ext, Vec<[u8; 32]>)>,
}

impl LigeroProofExt {
    /// No row, no column, no mask: the only opening a statement version 4
    /// proof may carry at a port site (11.1, "port Ligero at statement
    /// version 4").
    pub fn is_empty(&self) -> bool {
        self.v.is_empty() && self.cols.is_empty() && self.mask_root.is_none() && self.mask_cols.is_empty()
    }

    /// The mask row's parts: `(root, per-query symbol + path)`.
    #[allow(clippy::type_complexity)]
    pub fn mask_parts(&self) -> (Option<&[u8; 32]>, &Vec<(Ext, Vec<[u8; 32]>)>) {
        (self.mask_root.as_ref(), &self.mask_cols)
    }

    /// [`Self::from_wire_parts`] with a mask row. Same NO-VALIDATION contract:
    /// `verify_ext` refuses a mask on an open commitment, a missing mask on a
    /// hiding one, and a `mask_cols` of any length but `cols.len()`.
    #[allow(clippy::type_complexity)]
    pub fn from_wire_parts_masked(
        v: Vec<Ext>,
        cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>,
        mask_root: Option<[u8; 32]>,
        mask_cols: Vec<(Ext, Vec<[u8; 32]>)>,
    ) -> Self {
        LigeroProofExt { v, cols, mask_root, mask_cols }
    }

    #[allow(clippy::type_complexity)]
    pub fn wire_parts(
        &self,
    ) -> (&Vec<Ext>, &Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>) {
        (&self.v, &self.cols)
    }

    /// Rebuild from decoded parts. Used by `zkml_proto::proof_wire` and by the
    /// forgery gates that construct deliberately malformed openings.
    ///
    /// NO VALIDATION, deliberately, and this is worth stating because it bounds
    /// what the byte boundary buys: `v.len()`, `cols.len()` and the Merkle path
    /// depths are only meaningful against an `n_vars` and a query count that the
    /// proof does not carry. [`LigeroPcs::verify_ext`] is what checks them ,
    /// `self.queries == 0 || proof.cols.len() != self.queries` is the guard that
    /// closed the empty-columns forgery: and it runs on a decoded proof exactly
    /// as on a live one. A decoded proof is untrusted data, like any received
    /// proof; the codec's job is to make malformed BYTES a clean `Err` instead of
    /// a panic, not to pre-empt the verifier.
    pub fn from_wire_parts(
        v: Vec<Ext>,
        cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)>,
    ) -> Self {
        LigeroProofExt { v, cols, mask_root: None, mask_cols: Vec::new() }
    }

    /// [`LigeroProof::v`] / [`LigeroProof::cols`] for the extension opening.
    pub fn v(&self) -> &Vec<Ext> {
        &self.v
    }
    #[allow(clippy::type_complexity)]
    pub fn cols(&self) -> &Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)> {
        &self.cols
    }

    /// Serialized-size accounting for proof-size deltas (Goldilocks = 8 B,
    /// Goldilocks2 = 16 B, Merkle node = 32 B, query index = 8 B). Not the FS
    /// preimage: a size metric only.
    ///
    /// SUPERSEDED as a size oracle by `zkml_proto::proof_wire`, which produces the
    /// bytes; kept because it is the historical accounting and
    /// `proof_wire::tests` pins the two against each other.
    /// Since the wire deduplicates the Merkle path nodes, the structural
    /// accounting has to as well, or the two drift by more than an order of
    /// magnitude. A distinct node costs 32 B ONCE, in the per-opening table; each
    /// of its appearances costs a varint index. The query index is a varint too.
    pub fn proof_bytes(&self) -> usize {
        fn varint(v: usize) -> usize {
            (usize::BITS - v.leading_zeros()).max(1).div_ceil(7) as usize
        }
        let e_bytes = 8 * crate::goldilocks::EXT_DEGREE;
        let row = self.v.len() * e_bytes;
        // The mask paths share the per-opening node table (`proof_wire`).
        let distinct: std::collections::HashSet<[u8; 32]> = self
            .cols
            .iter()
            .flat_map(|(_, _, path)| path.iter().copied())
            .chain(self.mask_cols.iter().flat_map(|(_, path)| path.iter().copied()))
            .collect();
        let idx_width = varint(distinct.len().saturating_sub(1));
        let cols: usize = self
            .cols
            .iter()
            .map(|(idx, c, path)| varint(*idx) + c.len() * 8 + path.len() * idx_width)
            .sum();

        let mask: usize = match self.mask_root {
            None => 0,
            Some(_) => {
                32 + self
                    .mask_cols
                    .iter()
                    .map(|(_, path)| e_bytes + varint(path.len()) + path.len() * idx_width)
                    .sum::<usize>()
            }
        };
        row + distinct.len() * 32 + cols + mask
    }
}

/// **THE VERIFIER HALF OF THE PCS SEAM, over GF(p²): the production path.**
///
/// `zkml_proto::hash_pcs::MultilinearPcs` abstracts commit / open / verify over a
/// single field `F`. That covers the BASE-field path only, and the base-field
/// `open`/`verify` have no production caller: everything the resident sound
/// prover and the auditor actually run commits in base Goldilocks and opens at a
/// GF(p²) point (`open_ext` / `verify_ext`). Those two were an extension trait
/// returning a concrete `LigeroProofExt` and an INHERENT method on `LigeroPcs`
/// respectively, so the abstraction stopped exactly where the production traffic
/// starts. This trait is the missing half.
///
/// **It lives in `zkml-reduction`, not beside `MultilinearPcs`, and that is
/// forced.** The 162 `verify_ext` call sites straddle both crates: 26 of them
/// are inside the auditor's own crates, which cannot name anything in
/// `zkml-proto` (`tcb_scan::banned_prover_names`). A verifier-side seam must
/// therefore be declared on the verifier's side. For the same reason the trait
/// mentions no prover state: `open_ext` is on
/// [`MultilinearPcsProve`](../../zkml_proto/hash_pcs/trait.MultilinearPcsProve.html)
/// in the prover crate, which takes this trait as a supertrait so
/// `open_ext`/`verify_ext` share ONE `ProofExt`.
///
/// **This is a pure containment refactor.** Every method body below is the body
/// that was inherent on `LigeroPcs`, moved verbatim; not a byte of the
/// Fiat–Shamir record moves (`resident::model::sound::tests::
/// fs_transcript_fingerprint_golden` is the gate).
pub trait MultilinearPcsExt {
    /// The base-field commitment the extension opening is against. Same object
    /// as `MultilinearPcs::Commitment`; restated here because this crate cannot
    /// name that trait.
    type Commitment;
    /// An opening of a BASE-committed multilinear at an EXTENSION point.
    type ProofExt;

    /// Absorb a commitment into the transcript. MUST be called (by both prover
    /// and verifier) BEFORE any Fiat-Shamir challenge that should bind it.
    fn absorb_commitment_root(&self, commitment: &Self::Commitment, transcript: &mut Transcript);

    /// Verify an opening produced by `MultilinearPcsProve::open_ext`.
    fn verify_ext(
        &self,
        c: &Self::Commitment,
        point: &[Ext],
        value: Ext,
        proof: &Self::ProofExt,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool;
}

impl LigeroPcs {
    /// Verify a BASE-field Ligero opening.
    ///
    /// This is the body of `zkml_proto::hash_pcs::MultilinearPcs::verify` for
    /// `LigeroPcs`; the trait impl in the prover crate delegates here and does
    /// nothing else, so the auditor and the in-process caller run the same code.
    pub fn verify_base<F: FftField + PrimeField>(
        &self,
        c: &LigeroCommitment,
        point: &[F],
        value: F,
        proof: &LigeroProof<F>,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool {
        if crate::skel::v4port::active() {
            return false;
        }
        let lc = lc_split(n_vars, self.queries);
        let m_cols = 1usize << lc;
        let m_rows = 1usize << (n_vars - lc);
        let n_enc = 2 * m_cols;
        // The opening POINT is public, but its length is what fixes the row/column
        // split; a point of the wrong length would index `eq_row` out of the
        // weights actually derived from it. Reject rather than panic.
        if point.len() != n_vars {
            return false;
        }
        // NO BASE-FIELD OPENING OF A HIDING COMMITMENT. The mask row (channel B,
        // [`absorb_mask_root_and_claim`]) is built on the GF(p²) path, the only
        // path a production hiding commitment takes (the base `open`/`verify`
        // have no production caller). A second, UNMASKED way to open a hiding
        // commitment would be the channel-B defect kept alive on a side door, so
        // this path refuses the commitment outright; the prover's `open` panics
        // on the same state.
        if c.hide {
            return false;
        }

        if self.queries == 0 || proof.cols.len() != self.queries {
            return false;
        }
        let eq_col = eq_weights(&point[..lc]);
        let eq_row = eq_weights(&point[lc..]);
        // THE HIDING PAD IS DERIVED, NOT READ ([`pad_len`]). `v` carries the
        // eq_row-combination of the pad block after the `m_cols` real coefficients;
        // the evaluation is the combination of the REAL block alone, which is what
        // makes the pad invisible to the multilinear claim. A proof whose `v` is the
        // wrong length for the public `(n_vars, T)` is refused here, as before.
        //
        // `c.hide` is the only new input, and it is not the prover's word: the
        // auditor builds `c` from `stmt.hiding` (`verifier_boundary`), so this
        // is still derived-from-the-statement, and the `v.len()` equality below
        // is what SPENDS it: exactly as `proof.cols.len() != queries` spends
        // `pcs_queries`.
        let pad = pad_len(n_vars, self.queries, c.hide);
        if !hiding_is_a_promise_here(n_vars, self.queries, c.hide) {
            return false;
        }
        if proof.v.len() != m_cols + pad || dot(&proof.v[..m_cols], &eq_col) != value {
            return false;
        }
        // Merkle depth over `n_enc` leaves. NOT soundness-load-bearing, and said so
        // honestly: a wrong-length path already fails the root comparison inside
        // `verify_path` (a short path stops early on a non-root digest, a long one
        // folds past it), and the mutation confirms it: deleting this clause leaves
        // the whole suite green. It is kept as a WORK BOUND: without it the
        // per-query hashing cost is set by the PROOF (a prover can ship an
        // arbitrarily long path and make the verifier fold all of it) rather than by
        // the public shape. The arm-4 assertions in the gate below are regression
        // guards on wrong-length paths in general, not gates on this clause.
        let depth = n_enc.trailing_zeros() as usize;
        // `rs_encode_to`, not `rs_encode`: with a pad the message is longer than
        // `m_cols` but the domain is still the commitment's `n_enc`.
        let v_enc = rs_encode_to(&proof.v, n_enc);
        transcript.absorb_bytes(&c.root);
        absorb_opening(transcript, &proof.v);
        for (jq, col, path) in &proof.cols {
            // `q` is squeezed FRESH per position, in order, so `*jq == q` pins each
            // index to the transcript-derived query set. Duplicates are therefore
            // impossible unless the transcript itself repeats an index (an honest
            // collision): the prover cannot satisfy the count with T copies of one
            // cheap column, because positions 1..T would each fail `*jq != q`.
            let q = challenge_index::<F>(transcript, n_enc);
            if *jq != q || col.len() != m_rows || path.len() != depth {
                return false;
            }
            if !verify_path(hash_col(col), *jq, path, &c.root) {
                return false;
            }
            let combined = (0..m_rows).fold(F::zero(), |s, i| s + eq_row[i] * col[i]);
            if v_enc[*jq] != combined {
                return false;
            }
        }
        true
    }
}

impl MultilinearPcsExt for LigeroPcs {
    type Commitment = LigeroCommitment;
    type ProofExt = LigeroProofExt;

    /// Body moved verbatim from the former inherent `LigeroPcs::absorb_commitment_root`.
    /// It is a transcript image, `S` by force, which is why it lives on the
    /// auditor's side.
    fn absorb_commitment_root(&self, commitment: &Self::Commitment, transcript: &mut Transcript) {
        transcript.absorb_bytes(&commitment.root);
    }

    /// Verify an `open_ext`: the row-combination binds to `value`, and each queried
    /// base codeword column, eq_row-combined in GF(p²), matches `encode(v)` at that
    /// position.
    ///
    /// **This is the terminal binding of the sound inference path**: every weight
    /// opening in a whole-model proof lands here.
    fn verify_ext(
        &self,
        c: &Self::Commitment,
        point: &[Ext],
        value: Ext,
        proof: &Self::ProofExt,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool {
        // No Ligero opening is ever verified at statement version 4.
        if crate::skel::v4port::active() {
            return false;
        }
        let lc = lc_split(n_vars, self.queries);
        let m_cols = 1usize << lc;
        let m_rows = 1usize << (n_vars - lc);
        let n_enc = 2 * m_cols;
        if point.len() != n_vars {
            return false;
        }
        // T IS NOT A PROVER CHOICE: see the twin in `verify_base`. This is the path
        // the resident sound prover calls for EVERY weight, so the empty-cols
        // forgery broke here first. `empty_cols_ligero_opening_is_refused_ext` is
        // the gate.
        if self.queries == 0 || proof.cols.len() != self.queries {
            return false;
        }
        let eq_col = eq_weights_gl2(&point[..lc]);
        let eq_row = eq_weights_gl2(&point[lc..]);
        // The hiding pad: DERIVED from the public `(n_vars, T)` and from the
        // commitment's OWN `hide` (which the auditor built from `stmt.hiding`),
        // never read off the proof. See the twin in `verify_base`. `rs_encode_ext_to`
        // below encodes the whole of `v`, pad included, which is exactly right: the
        // pad IS part of the committed codeword. Only the EVALUATION claim
        // ignores it.
        let pad = pad_len(n_vars, self.queries, c.hide);
        if !hiding_is_a_promise_here(n_vars, self.queries, c.hide) {
            return false;
        }
        if proof.v.len() != m_cols + pad {
            return false;
        }
        // THE MASK ROW IS DERIVED FROM `c.hide` TOO, never read off the proof: a
        // hiding commitment's opening MUST carry one (else `v` is the bare
        // functional channel B reads), an open commitment's MUST NOT (else the
        // codec has two spellings of one proof), and it is one symbol per query.
        let mask_root = match (c.hide, proof.mask_root) {
            (false, None) if proof.mask_cols.is_empty() => None,
            (true, Some(r)) if proof.mask_cols.len() == proof.cols.len() => Some(r),
            _ => return false,
        };
        // Refuse, not panic: `rs_encode_ext_to` below unwraps the same domain.
        if Radix2EvaluationDomain::<Goldilocks>::new(n_enc).is_none() {
            return false;
        }
        let depth = n_enc.trailing_zeros() as usize;
        transcript.absorb_bytes(&c.root);
        // FS ORDER: root, [mask root, claimed value → ρ], v', queries. `ρ = 1` on
        // an open commitment and nothing is absorbed: the v16 transcript.
        let rho = match &mask_root {
            Some(r) => absorb_mask_root_and_claim(transcript, r, value),
            None => <Ext as ark_ff::One>::one(),
        };
        // The evaluation claim reads `ρ·value`: `v' = ρ·v + r` with `r ⊥ eq_col`.
        let dotv =
            eq_col.iter().zip(&proof.v[..m_cols]).fold(Ext::zero(), |s, (a, b)| s + *a * *b);
        if dotv != rho * value {
            return false;
        }
        absorb_opening_ext(transcript, &proof.v);

        crate::profile::timed("vfy.pcs.queries", || {

            let qs: Vec<usize> =
                proof.cols.iter().map(|_| challenge_index::<Goldilocks>(transcript, n_enc)).collect();

            let v_enc = rs_encode_ext_to(&proof.v, n_enc);

            (0..proof.cols.len())
                .into_par_iter()
                .zip(qs.par_iter())
                .all(|(k, q)| {
                    let (jq, col, path) = &proof.cols[k];
                    // `path.len() != depth` is NOT decoration and must not be
                    // dropped when this loop is re-wrapped: `verify_path` walks
                    // the path it is GIVEN, so a short path is a shallow re-root
                    //: the F2 opening forgery. Same clause as the base
                    // `verify_base` twin.
                    if *jq != *q || col.len() != m_rows || path.len() != depth {
                        return false;
                    }
                    if !verify_path(hash_col(col), *jq, path, &c.root) {
                        return false;
                    }
                    let combined =
                        (0..m_rows).fold(Ext::zero(), |s, i| s + eq_row[i] * lift2(col[i]));
                    // encode(v)[jq] = P_v(g^jq). `jq < n_enc`: `*jq == *q` above
                    // and `challenge_index` reduces mod `n_enc`.
                    let enc_j = v_enc[*jq];
                    match &mask_root {
                        None => enc_j == combined,
                        // `Enc(v')[j] = ρ·eq_rowᵀ·col_j + Enc(r)[j]`, the mask
                        // symbol bound to its own root at the SAME index: the
                        // same three clauses as the main column.
                        Some(mroot) => {
                            let (m, mpath) = &proof.mask_cols[k];
                            mpath.len() == depth
                                && verify_path(hash_mask_leaf(m), *jq, mpath, mroot)
                                && enc_j == rho * combined + *m
                        }
                    }
                })
        })
    }
}

// ---------------------------------------------------------------------------
// THE TERMINAL BINDING, GATED FROM INSIDE THE TCB
// ---------------------------------------------------------------------------
