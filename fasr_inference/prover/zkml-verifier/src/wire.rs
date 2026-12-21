use core::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireError {
    /// Fewer bytes remain than the type needs.
    Truncated,

    BadLength,
    /// A discriminant byte (`Option` tag, enum tag) is not a value the type uses.
    BadTag,
    /// A field limb is not the canonical representative (`>= p`), a `bool` byte is
    /// not 0 or 1, or a bounded integer is out of range.
    NonCanonical,
    /// The buffer decoded successfully but bytes remain. A proof with a payload
    /// stapled to the end is not the proof it decodes to.
    TrailingBytes,
    /// The framing magic or version does not match.
    BadFraming,
    /// A well-formed v6/v7 DEV statement record (`0xF6`/`0xF7`) refused in a record (`!stmt_dev`) build.
    DevNotOfRecord(u8),
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            WireError::Truncated => "truncated input",
            WireError::BadLength => "length prefix exceeds the remaining bytes",
            WireError::BadTag => "unknown discriminant",
            WireError::NonCanonical => "non-canonical encoding",
            WireError::TrailingBytes => "trailing bytes after a complete value",
            WireError::BadFraming => "bad magic or version",
            WireError::DevNotOfRecord(v) => crate::fasr_next::dev_refusal(*v)
                .unwrap_or("DEV statement version is not of record"),
        };
        f.write_str(s)
    }
}

impl std::error::Error for WireError {}

/// The up-front reservation of a decoded `Vec`: at most `n`, and at most
/// the bytes left over `size_of::<T>()`, so an element whose memory exceeds
/// its wire bytes cannot make a crafted count reserve more than the input.
pub fn reserve_for<T>(n: usize, remaining: usize) -> usize {
    n.min(remaining / std::mem::size_of::<T>().max(1))
}

pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    /// Bytes not yet consumed.
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    pub fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8], WireError> {
        if n > self.remaining() {
            return Err(WireError::Truncated);
        }
        let s = &self.buf[self.pos..self.pos + n];
        // S4 WC: span recorder of the full-wire classifier (0 cost with the feature off).
        #[cfg(feature = "wire-classify")]
        crate::wire_classify::record(self.pos, n);
        self.pos += n;
        Ok(s)
    }

    pub fn u8(&mut self) -> Result<u8, WireError> {
        Ok(self.take(1)?[0])
    }

    pub fn bool(&mut self) -> Result<bool, WireError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),

            _ => Err(WireError::NonCanonical),
        }
    }

    pub fn u32(&mut self) -> Result<u32, WireError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn u64(&mut self) -> Result<u64, WireError> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    pub fn i64(&mut self) -> Result<i64, WireError> {
        Ok(self.u64()? as i64)
    }

    pub fn varint(&mut self) -> Result<u64, WireError> {
        let mut out: u64 = 0;
        let mut shift: u32 = 0;
        loop {
            let b = self.u8()?;
            let payload = u64::from(b & 0x7f);
            // Past 63 bits there is nowhere for the value to go, and at exactly
            // 63 only one bit remains: anything else would silently wrap.
            if shift >= 64 || (shift == 63 && payload > 1) {
                return Err(WireError::NonCanonical);
            }
            out |= payload << shift;
            if b & 0x80 == 0 {
                if shift > 0 && payload == 0 {
                    return Err(WireError::NonCanonical);
                }
                return Ok(out);
            }
            shift += 7;
        }
    }

    /// `n` packed bits, LSB-first within each byte, as written by
    /// [`put_bits`]. The unused high bits of the final byte MUST be zero, for
    /// the same injectivity reason [`Reader::varint`] refuses a non-minimal
    /// encoding: otherwise 2^k byte strings would decode to one bit vector.
    pub fn bits(&mut self, n: usize) -> Result<Vec<bool>, WireError> {
        let bytes = self.take(n.div_ceil(8))?.to_vec();
        if let Some(&last) = bytes.last() {
            let used = n % 8;
            if used != 0 && (last >> used) != 0 {
                return Err(WireError::NonCanonical);
            }
        }
        Ok((0..n).map(|i| bytes[i / 8] >> (i % 8) & 1 == 1).collect())
    }

    pub fn u128(&mut self) -> Result<u128, WireError> {
        let b = self.take(16)?;
        let mut a = [0u8; 16];
        a.copy_from_slice(b);
        Ok(u128::from_le_bytes(a))
    }

    /// `f64` travels as its IEEE-754 bit pattern, so the round trip is bit-exact
    /// for every value including `-0.0` and the NaN payloads (`to_bits`/
    /// `from_bits`, never a decimal formatting round trip).
    pub fn f64(&mut self) -> Result<f64, WireError> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// A `usize` on the wire is a `u64`. A value that does not fit the running
    /// platform's `usize` is refused rather than truncated.
    pub fn usize(&mut self) -> Result<usize, WireError> {
        usize::try_from(self.u64()?).map_err(|_| WireError::BadLength)
    }

    pub fn arr32(&mut self) -> Result<[u8; 32], WireError> {
        let b = self.take(32)?;
        let mut a = [0u8; 32];
        a.copy_from_slice(b);
        Ok(a)
    }

    pub fn read_len(&mut self) -> Result<usize, WireError> {
        #[cfg(feature = "wire-classify")]
        let _wc_len = crate::wire_classify::scope("len");
        let n = self.u64()?;
        let n = usize::try_from(n).map_err(|_| WireError::BadLength)?;
        if n > self.remaining() {
            return Err(WireError::BadLength);
        }
        Ok(n)
    }

    /// A length-prefixed byte string.
    pub fn bytes(&mut self) -> Result<Vec<u8>, WireError> {
        let n = self.read_len()?;
        Ok(self.take(n)?.to_vec())
    }

    /// A length-prefixed sequence, each element decoded by `f`.
    pub fn vec<T, F>(&mut self, mut f: F) -> Result<Vec<T>, WireError>
    where
        F: FnMut(&mut Reader<'a>) -> Result<T, WireError>,
    {
        let n = self.read_len()?;
        let mut out = Vec::with_capacity(reserve_for::<T>(n, self.remaining()));
        #[cfg(test)]
        tests::RESERVED.with(|c| c.set((out.capacity(), self.remaining())));
        for _ in 0..n {
            out.push(f(self)?);
        }
        Ok(out)
    }

    /// An `Option`, tagged `0` / `1`.
    pub fn opt<T, F>(&mut self, f: F) -> Result<Option<T>, WireError>
    where
        F: FnOnce(&mut Reader<'a>) -> Result<T, WireError>,
    {
        let tag = {
            #[cfg(feature = "wire-classify")]
            let _wc_tag = crate::wire_classify::scope("tag");
            self.u8()?
        };
        match tag {
            0 => Ok(None),
            1 => Ok(Some(f(self)?)),
            _ => Err(WireError::BadTag),
        }
    }

    /// Assert the value consumed the whole buffer.
    pub fn finish(&self) -> Result<(), WireError> {
        if self.is_empty() { Ok(()) } else { Err(WireError::TrailingBytes) }
    }
}

// ---------------------------------------------------------------------------
// writing: free functions over a `Vec<u8>`, mirroring `Reader` one for one
// ---------------------------------------------------------------------------

pub fn put_u8(w: &mut Vec<u8>, v: u8) {
    w.push(v);
}
pub fn put_bool(w: &mut Vec<u8>, v: bool) {
    w.push(v as u8);
}
pub fn put_u32(w: &mut Vec<u8>, v: u32) {
    w.extend_from_slice(&v.to_le_bytes());
}
pub fn put_u64(w: &mut Vec<u8>, v: u64) {
    w.extend_from_slice(&v.to_le_bytes());
}
pub fn put_i64(w: &mut Vec<u8>, v: i64) {
    w.extend_from_slice(&(v as u64).to_le_bytes());
}
pub fn put_u128(w: &mut Vec<u8>, v: u128) {
    w.extend_from_slice(&v.to_le_bytes());
}
pub fn put_f64(w: &mut Vec<u8>, v: f64) {
    put_u64(w, v.to_bits());
}
pub fn put_usize(w: &mut Vec<u8>, v: usize) {
    put_u64(w, v as u64);
}
/// Minimal LEB128. The decoder ([`Reader::varint`]) refuses anything else, so
/// this is the only encoding of `v` that will ever be accepted.
pub fn put_varint(w: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            w.push(b);
            return;
        }
        w.push(b | 0x80);
    }
}
/// Bits packed LSB-first, eight to a byte, high bits of the final byte zeroed.
/// The length is NOT written: the caller already knows it, and writing it twice
/// is how a length and its payload get to disagree.
pub fn put_bits(w: &mut Vec<u8>, v: &[bool]) {
    let mut byte = 0u8;
    for (i, &b) in v.iter().enumerate() {
        byte |= (b as u8) << (i % 8);
        if i % 8 == 7 {
            w.push(byte);
            byte = 0;
        }
    }
    if v.len() % 8 != 0 {
        w.push(byte);
    }
}
pub fn put_arr32(w: &mut Vec<u8>, v: &[u8; 32]) {
    w.extend_from_slice(v);
}
pub fn put_len(w: &mut Vec<u8>, n: usize) {
    put_u64(w, n as u64);
}
pub fn put_bytes(w: &mut Vec<u8>, v: &[u8]) {
    put_len(w, v.len());
    w.extend_from_slice(v);
}
pub fn put_vec<T, F: FnMut(&mut Vec<u8>, &T)>(w: &mut Vec<u8>, v: &[T], mut f: F) {
    put_len(w, v.len());
    for x in v {
        f(w, x);
    }
}
pub fn put_opt<T, F: FnOnce(&mut Vec<u8>, &T)>(w: &mut Vec<u8>, v: &Option<T>, f: F) {
    match v {
        None => w.push(0),
        Some(x) => {
            w.push(1);
            f(w, x);
        }
    }
}

// ---------------------------------------------------------------------------
// framing
// ---------------------------------------------------------------------------

/// Magic for a `(statement, proof)` container. Present so that pointing the
/// verifier at the wrong file is a `BadFraming`, not a confusing decode error
/// three levels deep.
#[cfg(not(feature = "field_k3"))]
pub const MAGIC: &[u8; 8] = b"ZKMLPRF1";
/// A `field_k3` (GF(p^3)) container: the other build refuses it at byte 0.
#[cfg(feature = "field_k3")]
pub const MAGIC: &[u8; 8] = b"ZKMLPRF3";

pub const VERSION: u32 = 35;

/// What one [`VERSION`] bump changed. See [`SOUNDNESS_EPOCH`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Break {
    /// The bytes moved and the claim did not. A file written under the previous
    /// version misparses (or the Fiat–Shamir image differs), so the bump is
    /// mandatory: but a verifier at the previous version, given a proof it CAN
    /// read, establishes exactly the same thing about the run.
    Layout,
    /// The bump changed what an accepting verifier ESTABLISHES: a binding that
    /// did not exist, a Fiat–Shamir ordering that was exploitable, a value the
    /// verifier used to be handed and now derives, a soundness parameter.
    Soundness,
}

/// One entry per [`VERSION`], `VERSION_BREAKS[v - 1]` describing version `v`.
/// Each is a judgement over that version's paragraph above, and it is written
/// HERE AND NOWHERE ELSE: a prose table restating the classifications would be
/// the same value in two places, which is how `FTREE_QUERIES` and two
/// `LOOKUP_QUERIES` were still `40` after the `T = 241` sweep.
///
/// **The length is enforced by the TYPE, not by a test.** `[Break; VERSION as
/// usize]` makes a bump with no classification a compile error, which is why
/// there is no `VERSION_BREAKS.len() == VERSION` assertion anywhere: it could
/// never fail, and an assertion that cannot fail is decoration standing where an
/// auditor expects a gate.
pub const VERSION_BREAKS: [Break; VERSION as usize] = [

    Break::Soundness,
    // 2: the per-row denominators left the statement, and the verifier ALWAYS
    // computed them; the copy existed only to be compared against them.
    Break::Layout,
    // 3: the committed-cast discharge and the row-scale certificate: two
    // arguments a v2 verifier cannot check at all.
    Break::Soundness,
    // 4: the relocation. "The Fiat–Shamir image did not move one byte."
    Break::Layout,
    // 5: opening batching. The FS image DID move and nothing more or less is
    // established: the entry that proves a floor on `VERSION` is the wrong
    // instrument.
    Break::Layout,

    Break::Soundness,
    // 7: the tokens are bound at both ends. A v6 accept named no input and no
    // output.
    Break::Soundness,
    // 8: the requant domain is DECLARED rather than inferred from the shape of a
    // proof field: the eleven-times defect class, named as such in that paragraph.
    Break::Soundness,
    // 9: 9b, the soundness parameter. (9a is bit-identical and would be `Layout`
    // on its own.)
    Break::Soundness,
    // 10: the committed wide-exp reaches the wire. Eight bytes with the flag
    // off, and an argument no v9 verifier can check with it on: version 3's
    // grounds. The justification, and the two objections to it, are in that
    // version's paragraph above.
    Break::Soundness,
    // 11: `s_max` leaves the wire. A clause the verifier used to make on a
    // value it was HANDED is now made on a committed column by two LogUp slots
    // no v10 verifier runs.
    Break::Soundness,
    // 12: the MLP gather table stops being the data. Two arms a v11 verifier
    // cannot run, and at version 2 the `perm` reveal is replaced by a LogUp plus
    // an anchor rather than narrowed. Version 3's grounds.
    Break::Soundness,
    // 13: the MLP operand edge can be committed. An arm a v12 verifier cannot
    // run; validated at the MLP half, not yet whole-model.
    Break::Soundness,
    // 14: …and now whole-model. One more field in `HCommittedProof` (the odd
    // witness), and with it a tightening row a v13 verifier could not check at
    // all on this arm. Layout AND establishment: version 3's grounds.
    Break::Soundness,
    // 15: the hiding pad stops being an environment variable and becomes a
    // per-commitment statement field. A v14 auditor read the pad width off its
    // own environment; a v15 one derives it from the proof and re-prices it.
    Break::Soundness,
    // 16: the fraction-tree lookup arms and the committed requant reach the
    // wire. Two arguments a v15 verifier cannot run at all, and the cast's
    // lookup gains a discriminant byte a v15 reader misparses. Version 3's
    // grounds.
    Break::Soundness,
    // 17: the Ligero mask row. A hiding opening's row is now a blend the
    // prover cannot steer, bound before `ρ`; a v16 verifier misparses every
    // hiding opening from the mask root onwards. Open commitments unchanged.
    Break::Soundness,
    // 18: the committed row scales. A v17 verifier cannot check the arm at
    // all: no batch, no opening, no declared exponents, and it reads the new
    // section as the `x0` opening. Version 3's grounds.
    Break::Soundness,
    // 19: the prompt left the statement. A v17/v18 verifier cannot check the
    // embedding MEMBERSHIP argument at all and misparses every v19 statement
    // from the prompt tag onwards.
    Break::Soundness,
    // 20: the membership argument's SECOND fold point. A v19 verifier accepts
    // the one-point argument, which is 2^-95.5 at the reference shape and below
    // the 2^-100 floor: not a misparse but an acceptance of something weaker
    // than the floor, which is what `Break::Soundness` is for.
    Break::Soundness,
    // 21: the range argument over the committed row scales. A v20 verifier
    // accepts a committed ZERO row scale: one token row's normalization deleted,
    // with nothing on the wire to screen it. Not a misparse, an acceptance.
    Break::Soundness,
    // 22: the committed wide-exp's fraction-tree lookup arm. An argument a v21
    // verifier cannot run, and `CommittedWideExpProof::lookup` gains a
    // discriminant byte a v21 reader misparses. Version 3's and version 16's
    // grounds, on the third family.
    Break::Soundness,
    // 23: the MLP perm indices become varints. Bytes moved, claim did not:
    // version 2's grounds.
    Break::Layout,
    // 24: ONE α per layer for the committed wide-exp's tree. An argument a v23
    // verifier cannot run (two new proof shapes it cannot parse), and what an
    // accepting verifier establishes moves: a union statement at a union
    // Schwartz-Zippel bound, on one α bound to every block's columns. Version
    // 3's grounds.
    Break::Soundness,
    // 25: the shared-α arm's SECOND independent α. A v24 verifier accepts the
    // one-α argument, which is 2^-97.5 at the reference layer and below the
    // 2^-100 floor: not a misparse but an acceptance of something weaker than
    // the floor, which is what `Break::Soundness` is for. Version 20's grounds,
    // on the second argument to need them.
    Break::Soundness,
    // 26: the committed wide-exp fuses its columns and batches its openings.
    // A v25 verifier cannot check the fused arm, and 29 direct PCS openings
    // become one opening plus a Schwartz-Zippel reduction: the accept set
    // moves. Version 3's grounds.
    Break::Soundness,
    // 27: THE WHOLE-RESPONSE OUTPUT STATEMENT. `out_pos`/`out_token` become
    // `prompt_len` + `response`, the head reveals R rows instead of one under a
    // NEW transcript domain tag, and one batched sum-check ties them to the
    // logits multilinear. What an accepting verifier establishes MOVES in both
    // directions: it now binds R positions and the teacher-forcing chain
    // between them, and the single claimed row is no longer pinned at a binary
    // point. A v26 verifier cannot parse the head, and a v26 statement read as
    // v27 would be an R it did not choose. Version 3's grounds.
    Break::Soundness,
    // 28: THE LOGIT ROWS ARE COMMITTED. A v27 verifier cannot parse the head's
    // committed section and has no range argument to run, and what an accepting
    // verifier establishes MOVES: the index tie was a plaintext comparison over
    // every entry of every claimed row and is now a committed lookup over the
    // differences. Version 21's grounds: a screen that does not survive
    // commitment, re-expressed as a lookup: on the argument that publishes the
    // unembedding.
    Break::Soundness,

    Break::Soundness,
    // 30: THE SUFFIX TIE. The private-prompt arm gains teacher forcing as an
    // argument: every public row `[prompt_len, S)` of `x0` is the table row its
    // public id names, response then pad. A private accept can now be a whole
    // response with its fed tokens bound, where v29 bound one argmax; a v29
    // reader misparses every v30 private-arm proof. Version 27's grounds.
    Break::Soundness,
    // 31: `s_max` looked up once per ROW on the shared-α wide-exp arm. Same
    // statement (membership is blind to multiplicity), new bytes and FS image,
    // and a bound that only strengthens (195.0 -> 196.9 bits). Version 2's
    // grounds.
    Break::Layout,
    // 32: THE SLOT-COLLAPSED FUSED BATCH. Same claims, same root, one opening;
    // the reduction runs over `n` after a slot point squeezed behind every value
    // it weighs, at a TIGHTER Schwartz-Zippel bound. Bytes moved, the claim did
    // not: version 5's grounds.
    Break::Layout,
    // 33: #109 P6: the public mask column `mm` leaves the committed set; the
    // verifier evaluates `block_mask_mle` where it opened the column, and the
    // Schwartz–Zippel tie that pinned the column to it is gone with it. Same
    // statement, one error term fewer: version 32's grounds.
    Break::Layout,
    // 34: the committed requant's columns FUSED (one hiding commitment per
    // head, one batched opening) under `HidingPolicy::ACTIVATIONS`. Same
    // statement, same constraints; new bytes and FS image. Version 2's
    // grounds.
    Break::Layout,
    // 35: `mlp.normed` committed under cast version 2, with a one-element
    // argmax exhibit the `mlp.normed_op` row reads: an argument no v34 verifier
    // can check. Version 10's grounds.
    Break::Soundness,
];

/// The highest version in `breaks` whose bump was [`Break::Soundness`]. Split out
/// of [`SOUNDNESS_EPOCH`] so a test can assert the DERIVATION: that appending a
/// layout-only bump does not move the answer and appending a soundness one does ,
/// instead of only noticing the number change.
pub const fn soundness_epoch(breaks: &[Break]) -> u32 {
    let (mut i, mut last) = (0, 0);
    while i < breaks.len() {
        if matches!(breaks[i], Break::Soundness) {
            last = i as u32 + 1;
        }
        i += 1;
    }
    last
}

pub const SOUNDNESS_EPOCH: u32 = soundness_epoch(&VERSION_BREAKS);

/// Write `MAGIC | VERSION | len(statement) | statement | len(proof) | proof`.
pub fn frame(statement: &[u8], proof: &[u8]) -> Vec<u8> {
    let mut w = Vec::with_capacity(statement.len() + proof.len() + 32);
    w.extend_from_slice(MAGIC);
    put_u32(&mut w, VERSION);
    put_bytes(&mut w, statement);
    put_bytes(&mut w, proof);
    w
}

/// Inverse of [`frame`]. Rejects bad magic, an unknown version, a length prefix
/// that overruns the buffer, and trailing bytes.
pub fn unframe(buf: &[u8]) -> Result<(Vec<u8>, Vec<u8>), WireError> {
    let mut r = Reader::new(buf);
    if r.take(8)? != &MAGIC[..] {
        return Err(WireError::BadFraming);
    }
    if r.u32()? != VERSION {
        return Err(WireError::BadFraming);
    }
    let s = r.bytes()?;
    let p = r.bytes()?;
    r.finish()?;
    Ok((s, p))
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_crafted_count_cannot_reserve_more_than_the_input() {

        type Big = [u64; 8192];
        assert_eq!(reserve_for::<Big>(1 << 20, 1 << 20), 16);
        assert_eq!(reserve_for::<u8>(7, 100), 7);
        assert_eq!(reserve_for::<()>(5, 5), 5);
        let mut buf = (1u64 << 20).to_le_bytes().to_vec();
        buf.resize(8 + (1 << 20), 0xAB);
        let mut r = Reader::new(&buf);
        let mut k = 0usize;
        let got = r.vec(|r| {
            k += 1;
            if k > 2 {
                return Err(WireError::BadTag);
            }
            Ok(Box::new([r.u8()? as u64; 8192]) as Box<Big>)
        });
        assert!(got.is_err(), "clean refusal, no abort");
        let mut r = Reader::new(&buf);
        let _: Result<Vec<Big>, _> = r.vec(|_| Err(WireError::BadTag));
        // Allocation probe: the up-front capacity of that decode, inline T.
        let (cap, left) = RESERVED.with(|c| c.get());
        assert!(cap <= left / std::mem::size_of::<Big>(), "reserved {cap} Big for {left} bytes");
    }

    thread_local! {
        /// `(capacity, bytes left)` of the last [`Reader::vec`] reservation.
        pub(super) static RESERVED: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    }
    use super::*;

    #[test]
    fn primitives_round_trip_bit_exactly() {
        let mut w = Vec::new();
        put_bool(&mut w, true);
        put_u32(&mut w, 0xdead_beef);
        put_u64(&mut w, u64::MAX);
        put_i64(&mut w, -7);
        put_u128(&mut w, u128::MAX - 3);
        put_f64(&mut w, -0.0);
        put_f64(&mut w, core::f64::consts::PI);
        put_arr32(&mut w, &[7u8; 32]);
        put_bytes(&mut w, b"hello");
        let mut r = Reader::new(&w);
        assert!(r.bool().unwrap());
        assert_eq!(r.u32().unwrap(), 0xdead_beef);
        assert_eq!(r.u64().unwrap(), u64::MAX);
        assert_eq!(r.i64().unwrap(), -7);
        assert_eq!(r.u128().unwrap(), u128::MAX - 3);
        // `-0.0 == 0.0` in IEEE comparison, so assert on the BITS: this is what
        // "bit-exact" has to mean for a float.
        assert_eq!(r.f64().unwrap().to_bits(), (-0.0f64).to_bits());
        assert_eq!(r.f64().unwrap(), core::f64::consts::PI);
        assert_eq!(r.arr32().unwrap(), [7u8; 32]);
        assert_eq!(r.bytes().unwrap(), b"hello");
        assert_eq!(r.finish(), Ok(()));
    }

    #[test]
    fn a_forged_length_prefix_is_rejected_not_allocated() {
        let mut w = Vec::new();
        put_u64(&mut w, u64::MAX);
        let mut r = Reader::new(&w);
        assert_eq!(r.read_len(), Err(WireError::BadLength));

        // …and the merely-optimistic case: 4 elements claimed, 3 bytes left.
        let mut w = Vec::new();
        put_len(&mut w, 4);
        w.extend_from_slice(&[1, 2, 3]);
        let mut r = Reader::new(&w);
        assert_eq!(r.read_len(), Err(WireError::BadLength));
    }

    #[test]
    fn truncation_at_every_position_is_an_error_and_never_a_panic() {
        let mut w = Vec::new();
        put_bytes(&mut w, b"abcdefgh");
        put_u64(&mut w, 42);
        for cut in 0..w.len() {
            let mut r = Reader::new(&w[..cut]);
            // Whatever it returns, it must RETURN. The gate is that this loop
            // completes; a panic here is the defect class this module exists for.
            let _ = r.bytes().and_then(|_| r.u64());
        }
    }

    #[test]
    fn a_non_binary_bool_byte_is_refused() {
        let w = vec![2u8];
        assert_eq!(Reader::new(&w).bool(), Err(WireError::NonCanonical));
    }

    #[test]
    fn an_unknown_option_tag_is_refused() {
        let w = vec![9u8];
        assert_eq!(Reader::new(&w).opt(|r| r.u32()), Err(WireError::BadTag));
    }

    #[test]
    fn trailing_bytes_are_refused() {
        let mut w = Vec::new();
        put_u32(&mut w, 1);
        w.push(0);
        let mut r = Reader::new(&w);
        assert_eq!(r.u32(), Ok(1));
        assert_eq!(r.finish(), Err(WireError::TrailingBytes));
    }

    #[test]
    fn framing_round_trips_and_rejects_tampering() {
        let f = frame(b"stmt", b"proof");
        assert_eq!(unframe(&f), Ok((b"stmt".to_vec(), b"proof".to_vec())));

        let mut bad = f.clone();
        bad[0] ^= 1;
        assert_eq!(unframe(&bad), Err(WireError::BadFraming));

        let mut badv = f.clone();
        badv[8] ^= 0xff;
        assert_eq!(unframe(&badv), Err(WireError::BadFraming));

        for stale in 1..VERSION {
            let mut old = f.clone();
            old[8..12].copy_from_slice(&stale.to_le_bytes());
            assert_eq!(
                unframe(&old),
                Err(WireError::BadFraming),
                "a v{stale} .zkp must be REFUSED, never reinterpreted under the v{VERSION} layout"
            );
        }
        // …and a FUTURE version too, which the `!=` in `unframe` gives for free
        // and which a `<` would not: a v4 file is as unreadable here as a v1.
        let mut future = f.clone();
        future[8..12].copy_from_slice(&(VERSION + 1).to_le_bytes());
        assert_eq!(unframe(&future), Err(WireError::BadFraming));

        // A tampered inner LENGTH PREFIX (the statement's) must be a clean error.
        let mut badlen = f.clone();
        badlen[12..20].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(unframe(&badlen), Err(WireError::BadLength));

        for cut in 0..f.len() {
            assert!(unframe(&f[..cut]).is_err(), "truncation at {cut} must reject");
        }
        let mut extra = f.clone();
        extra.push(0);
        assert_eq!(unframe(&extra), Err(WireError::TrailingBytes));
    }

    #[test]
    fn every_short_byte_string_that_decodes_as_a_varint_re_encodes_to_itself() {
        let mut check = |bytes: &[u8]| {
            let mut r = Reader::new(bytes);
            if let Ok(v) = r.varint() {
                let used = bytes.len() - r.remaining();
                let mut w = Vec::new();
                put_varint(&mut w, v);
                assert_eq!(
                    &w[..],
                    &bytes[..used],
                    "{bytes:?} decodes to {v} but {v} encodes to {w:?} — two spellings of one value"
                );
            }
        };
        for a in 0u16..=255 {
            check(&[a as u8]);
            for b in 0u16..=255 {
                check(&[a as u8, b as u8]);
            }
        }
        // Longer strings, deterministically pseudo-random (no dependency): a
        // 64-bit xorshift is enough to cover the continuation-bit patterns that
        // matter, and every accepted string still has to satisfy the same law.
        let mut x: u64 = 0x2545_F491_4F6C_DD1D;
        let mut buf = [0u8; 12];
        for _ in 0..200_000 {
            for b in buf.iter_mut() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *b = (x >> 24) as u8;
            }
            for len in 3..=12 {
                check(&buf[..len]);
            }
        }
    }

    #[test]
    fn every_short_byte_string_that_decodes_as_a_bitmap_re_encodes_to_itself() {
        for n in 0usize..=16 {
            let need = n.div_ceil(8);
            for a in 0u16..=255 {
                for b in 0u16..=255 {
                    let bytes = [a as u8, b as u8];
                    if need > 2 {
                        continue;
                    }
                    let mut r = Reader::new(&bytes[..need]);
                    if let Ok(v) = r.bits(n) {
                        assert_eq!(v.len(), n);
                        let mut w = Vec::new();
                        put_bits(&mut w, &v);
                        assert_eq!(&w[..], &bytes[..need], "two spellings of one {n}-bit vector");
                        assert!(r.is_empty(), "a bitmap must consume exactly its bytes");
                    }
                }
            }
        }
    }

    #[test]
    fn a_truncated_varint_or_bitmap_is_an_error() {
        // A continuation byte with nothing after it.
        assert_eq!(Reader::new(&[0x80]).varint(), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[0xFF, 0xFF]).varint(), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[]).varint(), Err(WireError::Truncated));
        // A bitmap wanting two bytes and given one.
        assert_eq!(Reader::new(&[0u8]).bits(9), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[]).bits(1), Err(WireError::Truncated));
        assert_eq!(Reader::new(&[]).bits(0), Ok(vec![]));
    }
}
