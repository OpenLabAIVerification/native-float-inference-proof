use crate::dyadic::Dyadic;
use crate::transcript::Transcript;

/// Buffer size for one serialized reveal record: the WIDEST any format needs.
///
/// The record itself is [`reveal_record_len`], which is per-format; this is the
/// stack buffer every writer uses, sliced to that length. (`FP32`/`Fixed12`,
/// which have no packed encoding, are the widest at 17 B.)
pub const REVEAL_RECORD_MAX: usize = 17;

#[inline]
pub fn reveal_record_len<T: Dyadic>() -> usize {
    8 + match T::table_bits() {
        Some(bits) => bits.div_ceil(8) as usize,
        None => 9,
    }
}

pub const REVEAL_CHUNK_MAX: usize = 1 << 16;

pub const REVEAL_CHUNK_MIN: usize = 256;

pub const REVEAL_CHUNK_TARGET_LEAVES: usize = 1 << 14;

#[inline]
pub fn reveal_chunk_records(n_records: usize) -> usize {
    if n_records == 0 {
        return REVEAL_CHUNK_MAX;
    }
    n_records.div_ceil(REVEAL_CHUNK_TARGET_LEAVES).clamp(REVEAL_CHUNK_MIN, REVEAL_CHUNK_MAX)
}

pub const REVEAL_TREE_TAG: &[u8] = b"zkml.cast-reveal-sha256-tree.v2";

pub fn absorb_chunk_digests(
    transcript: &mut Transcript,
    n_records: usize,
    record_len: usize,
    chunk_records: usize,
    digests: &[[u8; 32]],
) {
    transcript.absorb_bytes(REVEAL_TREE_TAG);
    transcript.absorb_bytes(&(n_records as u64).to_le_bytes());
    // The record width is now PER FORMAT, so it is a parameter rather than a
    // constant: and it was already in the image, which is what keeps a 9-byte
    // FP8 reveal and a 10-byte BF16 reveal from ever reading as one another.
    transcript.absorb_bytes(&(record_len as u64).to_le_bytes());
    transcript.absorb_bytes(&(chunk_records as u64).to_le_bytes());
    transcript.absorb_bytes(&(digests.len() as u64).to_le_bytes());

    transcript.absorb_records(digests, 32, |d: &[u8; 32], out| out.copy_from_slice(d));
}

/// Serialize one reveal record into its Fiat-Shamir preimage, returning the
/// number of bytes written ([`reveal_record_len::<T>`]). The single source of
/// truth for the byte order, shared by the CPU absorb, the flat serializer
/// feeding the GPU/CPU-reference chunk hash, and the gate test.
///
/// `value ‖ target`:
///
/// * the value is the CENTRED Goldilocks element `(-1)^sign · mag`, as the
///   canonical little-endian u64. Sign-folding is injective because every
///   caller has already established `mag ≤ (p−1)/2`: the prover because
///   `decompose_exact_dyadic` cannot emit more, the verifier because
///   `magnitude_is_canonical` runs BEFORE the absorb. That is also what makes
///   `(sign = true, mag = 0)` unrepresentable rather than merely refused.
/// * the target is `to_bits()` where the format declares a packed encoding, and
///   the unpacked triple otherwise. Note this does NOT retire
///   `Dyadic::is_canonical` at the call sites: `to_bits` ORs where `from_bits`
///   masks, so a non-canonical struct would alias onto a canonical one's bits,
///   and nothing here DECODES the target back out. The reveal loops check
///   `is_canonical` before absorbing, which is exactly what keeps this encoding
///   injective on the accepted set.
#[inline]
pub fn write_reveal_record<T: Dyadic>(buf: &mut [u8; REVEAL_RECORD_MAX], sign: bool, mag: u64, target: T) -> usize {
    /// Goldilocks `p = 2^64 − 2^32 + 1`.
    const P: u64 = 0xFFFF_FFFF_0000_0001;

    let m = mag % P;
    let value = if sign && m != 0 { P - m } else { m };
    buf[0..8].copy_from_slice(&value.to_le_bytes());
    match T::table_bits() {
        Some(bits) => {
            let n = bits.div_ceil(8) as usize;
            buf[8..8 + n].copy_from_slice(&target.to_bits().to_le_bytes()[..n]);
            8 + n
        }
        None => {
            let (ts, tm, tk) = target.dyadic();
            buf[8] = ts as u8;
            buf[9..13].copy_from_slice(&tm.to_le_bytes());
            buf[13..17].copy_from_slice(&tk.to_le_bytes());
            17
        }
    }
}
