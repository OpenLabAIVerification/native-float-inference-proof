//! Fiat-Shamir transcript: turns the interactive sumcheck protocol into a
//! non-interactive one by deriving verifier challenges from a running hash
//! of everything absorbed so far (label, statement, and prover messages).

use ark_ff::{BigInteger, PrimeField};
use rayon::prelude::*;
use crate::fasr_next::sha_state::ShaState;
use sha2::{Digest, Sha256};
use sha3::Keccak256;

const ABSORB_BLOCK_BYTES: usize = 1 << 19;

fn absorb_block_bytes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("ZKML_ABSORB_BLOCK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.max(4096).next_power_of_two())
            .unwrap_or(ABSORB_BLOCK_BYTES)
    })
}

/// Records per rayon work item in the RETIRED parallel staging fill. Kept
/// because the gate that pins the current serial fill against the body it
/// replaced (`serial_staging_matches_the_parallel_staged_body`) transcribes
/// that body literally, and because the size sweeps straddle it.
#[cfg(test)]
const ABSORB_GRAIN: usize = 1 << 9;

/// Records below which the retired fill ran serially anyway. See
/// [`ABSORB_GRAIN`].
#[cfg(test)]
const ABSORB_PAR_MIN: usize = 1 << 12;

/// Absorbs up to this many bytes are staged on the stack (no allocation at
/// all). Covers sumcheck round polynomials, claim tuples and shape headers --
/// the sites that are hot by call count rather than by element count.
const SMALL_ABSORB_BYTES: usize = 512;

pub struct Transcript {
    state: ShaState,
    #[cfg(feature = "fs_trace")]
    id: u32,
}

/// Statement version 4 draws every challenge in GF(p^3) (`squeeze_coords`
/// with 3 coordinates). A single-coordinate squeeze is a base-field challenge
/// (about d / 2^64 per round); it is refused by name, in prover and verifier.
#[track_caller]
fn refuse_base_field_challenge(what: &str) {
    if zkml_verifier::fasr_next::base_version(crate::skel::stmt_version()) >= zkml_verifier::statement_v14::STMT_V14 {
        let l = std::panic::Location::caller();
        panic!(
            "REFUSED: base-field challenge at statement version 4 ({what}) at {}:{}",
            l.file(),
            l.line()
        );
    }
}

/// Domain tag of [`Transcript::squeeze_coords`]'s per-coordinate digests.
const SQUEEZE_COORDS_TAG: &[u8] = b"zkml.squeeze-coords.v1";

/// `field_k3` init frame: a tag and `field_id` 0x474C0307 (u32 LE, spec 2.2).
#[cfg(feature = "field_k3")]
const FIELD_K3_FRAME: &[u8] = b"zkml.field-id\x07\x03\x4c\x47";

impl Transcript {
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn new(label: &'static [u8]) -> Self {
        Self::new_from_label(label)
    }

    /// [`Transcript::new`] without the `'static` bound.
    ///
    /// The label is hashed immediately and never retained (the struct holds only
    /// the `Sha256` state), so the lifetime was never load-bearing. The auditor
    /// boundary needs this form because a statement that crosses a wire owns its
    /// domain-separation label as DATA: a `&'static [u8]` is a compile-time
    /// constant of the prover's own binary, which is exactly the kind of thing an
    /// out-of-process verifier cannot have.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn new_from_label(label: &[u8]) -> Self {
        let mut state = ShaState::new();
        state.absorb(label);
        // k = 3 builds bind the field before any absorb; k = 2 bytes are unchanged.
        #[cfg(feature = "field_k3")]
        state.absorb(FIELD_K3_FRAME);
        Self {
            state,
            #[cfg(feature = "fs_trace")]
            id: crate::fs_trace::new_id(label, std::panic::Location::caller()),
        }
    }

    /// Absorb raw bytes into the transcript, changing all future challenges.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_bytes(&mut self, bytes: &[u8]) {
        #[cfg(feature = "fs_trace")]
        crate::fs_trace::absorb(self.id, "bytes", std::panic::Location::caller(), bytes.len());

        if crate::profile::enabled() {
            let _g = crate::profile::fs_scope(crate::profile::FsOp::Absorb);
            let t = std::time::Instant::now();
            self.state.absorb(bytes);
            crate::profile::add_hash(t.elapsed().as_nanos() as u64, bytes.len() as u64);
            return;
        }
        self.state.absorb(bytes);
    }

    /// Absorb a field element (canonical little-endian byte encoding).
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_field_element<F: PrimeField>(&mut self, elem: &F) {
        let mut bytes = [0u8; MAX_FE_BYTES];
        let w = fe_bytes::<F>();
        encode_fe(elem, &mut bytes[..w]);
        self.absorb_bytes(&bytes[..w]);
    }

    /// Absorb a run of field elements in their canonical little-endian
    /// encoding. See [`Transcript::absorb_records`] for why this is batched.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_field_elements<F: PrimeField>(&mut self, elems: &[F]) {
        self.absorb_records(elems, fe_bytes::<F>(), encode_fe);
    }

    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_ext_slice(&mut self, xs: &[crate::goldilocks::Ext]) {
        use crate::goldilocks::{ext_coords, EXT_DEGREE};
        const W: usize = fe_bytes::<crate::goldilocks::Goldilocks>();
        self.absorb_records(xs, EXT_DEGREE * W, |x, out| {
            for (i, c) in ext_coords(x).iter().enumerate() {
                encode_fe(c, &mut out[i * W..(i + 1) * W]);
            }
        });
    }

    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_records<T: Sync>(
        &mut self,
        items: &[T],
        width: usize,
        encode: impl Fn(&T, &mut [u8]) + Sync,
    ) {
        self.absorb_records_blocked(items, width, absorb_block_bytes(), encode)
    }

    /// [`Transcript::absorb_records`] with the staging block size named, so a
    /// gate can sweep it. The block size is a TUNING parameter and must not be
    /// observable in the image: `the_block_size_does_not_move_the_image`.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    fn absorb_records_blocked<T: Sync>(
        &mut self,
        items: &[T],
        width: usize,
        block_bytes: usize,
        encode: impl Fn(&T, &mut [u8]) + Sync,
    ) {
        if items.is_empty() || width == 0 {
            return;
        }
        #[cfg(feature = "fs_trace")]
        crate::fs_trace::absorb(self.id, "records", std::panic::Location::caller(), items.len() * width);
        // M0-A metering (see `absorb_bytes`): count the whole encode+hash of the
        // bulk primitive, since the encode is part of what a reveal costs.
        let _meter = crate::profile::enabled().then(std::time::Instant::now);
        let _n_bytes = (items.len() * width) as u64;
        struct Meter(Option<std::time::Instant>, u64);
        impl Drop for Meter {
            fn drop(&mut self) {
                if let Some(t) = self.0 {
                    crate::profile::add_hash(t.elapsed().as_nanos() as u64, self.1);
                }
            }
        }
        let _meter = Meter(_meter, _n_bytes);
        // …and the profile LEAF for the same span (`fs.absorb_bulk` /
        // `nfs.absorb_bulk`). Declared AFTER `_meter` so it is dropped BEFORE it
        // and therefore strictly contains no part of the meter's own work.
        let _fs = crate::profile::fs_scope(crate::profile::FsOp::Bulk);
        // Tiny absorbs are the common case by CALL count -- every sumcheck
        // round absorbs a degree-2/3 round polynomial -- so keep them off the
        // heap entirely.
        if items.len() * width <= SMALL_ABSORB_BYTES {
            let mut small = [0u8; SMALL_ABSORB_BYTES];
            let used = &mut small[..width * items.len()];
            for (e, out) in items.iter().zip(used.chunks_exact_mut(width)) {
                encode(e, out);
            }
            self.state.absorb(&*used);
            return;
        }

        let per_block = (block_bytes / width).max(1);
        let mut buf = vec![0u8; width * per_block.min(items.len())];
        for block in items.chunks(per_block) {
            let used = &mut buf[..width * block.len()];
            for (e, out) in block.iter().zip(used.chunks_exact_mut(width)) {
                encode(e, out);
            }
            self.state.absorb(&*used);
        }
    }

    /// Absorb indices as little-endian `u64` records -- byte-for-byte the
    /// encoding the index reveals in this repo build by hand
    /// (`perm.iter().flat_map(|p| (*p as u64).to_le_bytes()).collect()`), but
    /// without the reallocating `flat_map` collect.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_indices(&mut self, items: &[usize]) {
        self.absorb_records(items, 8, |p: &usize, out| out.copy_from_slice(&(*p as u64).to_le_bytes()));
    }

    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_indices_packed(&mut self, items: &[usize], width: usize) {
        assert!((1..=8).contains(&width), "index width must be 1..=8 bytes, got {width}");
        let cap: u128 = (1u128 << (8 * width)) - 1;
        assert!(
            items.par_iter().all(|&p| (p as u128) <= cap),
            "absorb_indices_packed: an index past {width} bytes MUST NOT be truncated -- two \
             different perms would share a transcript image"
        );

        match width {
            1 => self.absorb_packed::<1>(items),
            2 => self.absorb_packed::<2>(items),
            3 => self.absorb_packed::<3>(items),
            4 => self.absorb_packed::<4>(items),
            5 => self.absorb_packed::<5>(items),
            6 => self.absorb_packed::<6>(items),
            7 => self.absorb_packed::<7>(items),
            _ => self.absorb_packed::<8>(items),
        }
    }

    /// [`Transcript::absorb_indices_packed`] with the width a CONSTANT, so the
    /// per-record write is `W` stores and not a `memcpy` call.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    fn absorb_packed<const W: usize>(&mut self, items: &[usize]) {
        self.absorb_records(items, W, |p: &usize, out| {
            let le = (*p as u64).to_le_bytes();
            out.copy_from_slice(&le[..W]);
        });
    }

    /// As [`Transcript::absorb_indices`], for reveals already held as `u64`
    /// (LogUp multiplicities, digit vectors).
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_u64s(&mut self, items: &[u64]) {
        self.absorb_records(items, 8, |v: &u64, out| out.copy_from_slice(&v.to_le_bytes()));
    }

    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_i64s(&mut self, items: &[i64]) {
        self.absorb_records(items, 8, |v: &i64, out| out.copy_from_slice(&v.to_le_bytes()));
    }

    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_bulk_digest_chunked(&mut self, blob: &[u8], chunk_bytes: usize) {
        #[cfg(feature = "fs_trace")]
        crate::fs_trace::absorb(self.id, "bulk_digest", std::panic::Location::caller(), 24 + 8 + 8 + 32);
        let root = bulk_keccak_root(blob, chunk_bytes);
        self.state.absorb(BULK_DIGEST_TAG);
        self.state.absorb(&(blob.len() as u64).to_le_bytes());
        self.state.absorb(&(chunk_bytes as u64).to_le_bytes());
        self.state.absorb(&root);
    }

    /// [`Transcript::absorb_bulk_digest_chunked`] at the default
    /// [`BULK_CHUNK_BYTES`] granularity.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_bulk_digest(&mut self, blob: &[u8]) {
        self.absorb_bulk_digest_chunked(blob, BULK_CHUNK_BYTES);
    }

    pub fn digest(&self) -> [u8; 32] {
        self.state.digest()
    }

    #[track_caller]
    pub fn squeeze_coords<F: PrimeField>(&mut self, k: u32) -> Vec<F> {
        if k != 3 {
            refuse_base_field_challenge("squeeze_coords with a count other than 3");
        }
        let _g = crate::profile::fs_scope(crate::profile::FsOp::Challenge);
        let s = self.state.digest();
        #[cfg(feature = "fs_trace")]
        crate::fs_trace::squeeze(self.id, "squeeze_coords", std::panic::Location::caller(), k, &s);
        let out: Vec<F> = (0..k)
            .map(|i| {
                let mut h = Sha256::new();
                h.update(SQUEEZE_COORDS_TAG);
                h.update(s);
                h.update(i.to_le_bytes());
                from_digest::<F>(&h.finalize().into())
            })
            .collect();
        #[cfg(feature = "wire-classify")]
        if k == 3 && F::MODULUS_BIT_SIZE <= 64 && zkml_verifier::wire_classify::fs_armed() {
            let c: Vec<u64> = out.iter().map(|x| x.into_bigint().as_ref()[0]).collect();
            zkml_verifier::wire_classify::fs_squeeze([c[0], c[1], c[2]]);
        }
        self.state.absorb(&s);
        out
    }

    #[track_caller]
    pub fn challenge_field_element<F: PrimeField>(&mut self) -> F {
        refuse_base_field_challenge("challenge_field_element");
        // Keyed `fs.challenge` / `nfs.challenge`. By CALL count this is the
        // hottest transcript site in the tree: every sum-check round of every
        // argument draws one: and it is the part that is SEQUENTIAL BY
        // CONSTRUCTION: the challenge depends on the whole prior state, so no
        // amount of hardware can start round `i+1` before round `i` is absorbed.
        // That is why it is worth naming separately from the absorbs.
        let _g = crate::profile::fs_scope(crate::profile::FsOp::Challenge);
        let digest = self.state.digest();
        #[cfg(feature = "fs_trace")]
        crate::fs_trace::squeeze(self.id, "challenge_field_element", std::panic::Location::caller(), 1, &digest);
        self.state.absorb(&digest);
        from_digest::<F>(&digest)
    }
}

/// `LE256(d) mod p` for a challenge. Goldilocks takes the exact fixed-width form `fs::b_from_digest` (equal to
/// `from_le_bytes_mod_order`: `b_from_digest_equals_from_le_bytes_mod_order`); any other field the generic one.
#[inline]
fn from_digest<F: PrimeField>(d: &[u8; 32]) -> F {
    if std::any::TypeId::of::<F>() == std::any::TypeId::of::<crate::goldilocks::Goldilocks>() {
        let b = crate::fasr_next::fs::b_from_digest(d);
        if let Some(f) = (&b as &dyn std::any::Any).downcast_ref::<F>() {
            return *f;
        }
    }
    F::from_le_bytes_mod_order(d)
}

/// Domain-separation tag for [`Transcript::absorb_bulk_digest_chunked`]. Any
/// change to the tree construction below MUST bump the version suffix.
const BULK_DIGEST_TAG: &[u8] = b"zkml.bulk-keccak-tree.v1";

pub const BULK_CHUNK_BYTES: usize = 1 << 20;

/// Minimum (and alignment) for a bulk chunk size. Being `>= 1024` also keeps a
/// leaf preimage from ever being 64 bytes, so a leaf can never be mistaken for
/// an internal node's preimage even without a level tag: belt and braces on
/// top of the shape-determinism argument in
/// [`Transcript::absorb_bulk_digest_chunked`].
const BULK_CHUNK_MIN: usize = 1024;

/// Root of the deterministic Keccak-256 tree over `blob`, split into
/// `chunk_bytes` leaves (the last leaf is short if the length is not a
/// multiple).
///
/// * leaf `i` = `Keccak256(blob[i*c .. min((i+1)*c, len)])`
/// * internal node = `Keccak256(left || right)`: the exact 64-byte preimage of
///   the GPU `merge_kernel`
/// * an odd node at a level is PROMOTED unchanged to the next level (never
///   duplicated: duplication is the classic Merkle malleability footgun, and the
///   leaf count is pinned by the framed length anyway)
/// * the empty blob has zero leaves and root `Keccak256("")`
///
/// The tree shape is a pure function of `(blob.len(), chunk_bytes)`, both of
/// which the caller absorbs; see the soundness notes on
/// [`Transcript::absorb_bulk_digest_chunked`].
///
/// # Panics
/// If `chunk_bytes` is not a power of two `>= BULK_CHUNK_MIN`: a caller-chosen
/// chunk size is part of the statement, so a malformed one is a bug, not a
/// silently-accepted variant.
pub fn bulk_keccak_root(blob: &[u8], chunk_bytes: usize) -> [u8; 32] {
    assert!(
        chunk_bytes >= BULK_CHUNK_MIN && chunk_bytes.is_power_of_two(),
        "bulk chunk size must be a power of two >= {BULK_CHUNK_MIN}, got {chunk_bytes}"
    );
    if blob.is_empty() {
        return Keccak256::new().finalize().into();
    }
    // Level 0: one Keccak per fixed-size chunk, fully data-parallel. The index
    // space is fixed by `chunk_bytes`, so rayon's split points cannot move it.
    let mut level: Vec<[u8; 32]> =
        blob.par_chunks(chunk_bytes).map(|c| Keccak256::digest(c).into()).collect();

    while level.len() > 1 {
        const PAR_MIN: usize = 256;
        let fold = |p: &[[u8; 32]]| -> [u8; 32] {
            if p.len() == 1 {
                return p[0];
            }
            let mut h = Keccak256::new();
            h.update(p[0]);
            h.update(p[1]);
            h.finalize().into()
        };
        level = if level.len() >= PAR_MIN {
            level.par_chunks(2).map(fold).collect()
        } else {
            level.chunks(2).map(fold).collect()
        };
    }
    level[0]
}

/// Widest canonical encoding we need to stage on the stack for a single
/// element (8 limbs = 512-bit field; bn254 and Goldilocks are 4 and 1).
pub(crate) const MAX_FE_BYTES: usize = 64;

/// Width in bytes of `F`'s canonical little-endian encoding. Constant per
/// field: `BigInt::as_ref()` always yields exactly `NUM_LIMBS` u64 limbs.
#[inline]
pub(crate) const fn fe_bytes<F: PrimeField>() -> usize {
    8 * <F::BigInt as BigInteger>::NUM_LIMBS
}

/// The exact byte image the per-element absorb emitted for `e`, written into a
/// caller-provided slice instead of a freshly heap-allocated `Vec`.
#[inline]
pub(crate) fn encode_fe<F: PrimeField>(e: &F, out: &mut [u8]) {
    debug_assert_eq!(out.len(), fe_bytes::<F>());
    for (limb, dst) in e.into_bigint().as_ref().iter().zip(out.chunks_exact_mut(8)) {
        dst.copy_from_slice(&limb.to_le_bytes());
    }
}
