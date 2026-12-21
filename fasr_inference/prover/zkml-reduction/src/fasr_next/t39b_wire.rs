use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::Tag;

/// 4-byte wire magic prefix for all T39b proof sections.
pub const T39B_WIRE_MAGIC: [u8; 4] = *b"T39B";
/// Canonical wire version byte for `P-T39B-U`.
pub const T39B_WIRE_VERSION: u8 = 1;

/// Wire section kind tag for [`MaskedLsPairProof`].
pub const KIND_MASKED_LS_PAIR: u8 = 1;
/// Wire section kind tag for [`RldBatchProof`].
pub const KIND_RLD_BATCH: u8 = 2;
/// Wire section kind tag for [`WoRaisedFinalsProof`].
pub const KIND_WO_RAISED_FINALS: u8 = 3;
/// Wire section kind tag for [`SinkGMaskedIpProof`].
pub const KIND_SINK_G_MASKED_IP: u8 = 4;

/// Maximum witness groups inside a single [`MaskedLsPairProof`].
pub const MAX_PAIR_GROUPS: usize = 16;
/// Maximum deep subtree or table depth inside a [`MaskedLsPairProof`].
pub const MAX_PAIR_DEPTH: usize = 32;
/// Maximum sum-check rounds inside an [`RldBatchProof`].
pub const MAX_RLD_ROUNDS: usize = 32;
/// Maximum univariate round degree inside an [`RldBatchProof`].
///
/// This equals `msc_prove::MASK_DEGREE_MAX`. T39b uses at most degree 5.
pub const MAX_RLD_DEG: usize = 7;
/// Maximum raised atom hats or receiver terms inside an [`RldBatchProof`].
pub const MAX_RLD_HATS: usize = 2_048;
/// Maximum attention heads inside a [`WoRaisedFinalsProof`].
pub const MAX_WO_HEADS: usize = 256;
/// Fixed number of rounds in [`SinkGMaskedIpProof`] (`log2(65_536) = 16`).
pub const SINK_G_ROUNDS: usize = 16;
/// Number of active F-1 finals per head: `[sg, mlo, mhi]`.
pub const WO_HEAD_FINALS: usize = 3;

// Domain-separated FS tags for T39b verifier components. Compose and W3 use
// these exact bytes. Pair starts with PAIR_DOMAIN. RLD order is RLD_DOMAIN,
// MSC_MU_T/MSC_EPS, SC_ROUND/SC_CH, then SC_FINALS. F-1 starts with
// WO_DOMAIN and absorbs one WO_FINALS frame per head. SinkG uses the six
// SINKG tags below in declaration order, with ROUND/CH repeated 16 times.
pub const TAG_T39B_PAIR_DOMAIN: Tag = Tag::new(b"t39b/pair/domain");
pub const TAG_T39B_RLD_DOMAIN: Tag = Tag::new(b"t39b/rld/domain");
pub const TAG_T39B_WO_DOMAIN: Tag = Tag::new(b"t39b/wo/domain");
pub const TAG_T39B_WO_FINALS: Tag = Tag::new(b"t39b/wo/finals");
pub const TAG_T39B_SINKG_DOMAIN: Tag = Tag::new(b"t39b/sinkg/domain");
pub const TAG_T39B_SINKG_MU_T: Tag = Tag::new(b"t39b/sinkg/mu_t");
pub const TAG_T39B_SINKG_EPS: Tag = Tag::new(b"t39b/sinkg/eps");
pub const TAG_T39B_SINKG_ROUND: Tag = Tag::new(b"t39b/sinkg/round");
pub const TAG_T39B_SINKG_CH: Tag = Tag::new(b"t39b/sinkg/ch");
pub const TAG_T39B_SINKG_HAT: Tag = Tag::new(b"t39b/sinkg/hat");

// Named fail-closed wire refusal strings.
pub const NAME_T39B_WIRE_TRUNCATED: &str = "t39b wire truncated input";
pub const NAME_T39B_WIRE_TRAILING: &str = "t39b wire trailing bytes after payload";
pub const NAME_T39B_WIRE_MAGIC: &str = "t39b wire bad magic header";
pub const NAME_T39B_WIRE_VERSION: &str = "t39b wire unsupported version";
pub const NAME_T39B_WIRE_FLAGS: &str = "t39b wire unsupported flags";
pub const NAME_T39B_WIRE_KIND: &str = "t39b wire unexpected section kind";
pub const NAME_T39B_WIRE_FIELD_DEGREE: &str = "t39b wire field extension degree mismatch";
pub const NAME_T39B_WIRE_NONCANONICAL: &str = "t39b wire non-canonical Goldilocks limb";
pub const NAME_T39B_WIRE_LENGTH: &str = "t39b wire invalid count or shape bound";
pub const NAME_T39B_WIRE_RLD_KIND: &str = "t39b wire unknown RLD consumer kind";
pub const NAME_T39B_WIRE_LAYER_SHAPE: &str = "t39b wire layer section differs from the record shape";
pub const NAME_T39B_WIRE_SINKG_PRESENCE: &str = "t39b wire SinkG section present off the last layer or absent on it";

/// Named refusal returned by T39b wire encode/decode helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T39bWireError {
    Truncated,
    TrailingBytes,
    BadMagic,
    BadVersion(u8),
    BadFlags(u8),
    BadKind { expected: u8, got: u8 },
    FieldDegreeMismatch { expected: u8, got: u8 },
    NonCanonicalLimb,
    InvalidLength,
    BadRldKind(u8),
    LayerShape(&'static str),
    SinkGPresence { layer: u16, last: bool },
}

impl T39bWireError {
    /// Stable refusal name for logs and tests.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Truncated => NAME_T39B_WIRE_TRUNCATED,
            Self::TrailingBytes => NAME_T39B_WIRE_TRAILING,
            Self::BadMagic => NAME_T39B_WIRE_MAGIC,
            Self::BadVersion(_) => NAME_T39B_WIRE_VERSION,
            Self::BadFlags(_) => NAME_T39B_WIRE_FLAGS,
            Self::BadKind { .. } => NAME_T39B_WIRE_KIND,
            Self::FieldDegreeMismatch { .. } => NAME_T39B_WIRE_FIELD_DEGREE,
            Self::NonCanonicalLimb => NAME_T39B_WIRE_NONCANONICAL,
            Self::InvalidLength => NAME_T39B_WIRE_LENGTH,
            Self::BadRldKind(_) => NAME_T39B_WIRE_RLD_KIND,
            Self::LayerShape(_) => NAME_T39B_WIRE_LAYER_SHAPE,
            Self::SinkGPresence { .. } => NAME_T39B_WIRE_SINKG_PRESENCE,
        }
    }
}

impl core::fmt::Display for T39bWireError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for T39bWireError {}

struct Writer {
    out: Vec<u8>,
}

impl Writer {
    fn with_header<C: ChallengeField>(kind: u8) -> Self {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(&T39B_WIRE_MAGIC);
        out.push(T39B_WIRE_VERSION);
        out.push(kind);
        out.push(C::DEGREE as u8);
        out.push(0u8); // reserved flags byte, must be 0 in v1
        Self { out }
    }

    fn u8(&mut self, v: u8) {
        self.out.push(v);
    }

    fn u16(&mut self, v: u16) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    /// `u32` LE length, then `body`; refuses a body above [`MAX_T39B_SUBSECTION_BYTES`].
    fn sub(&mut self, body: &[u8]) -> Result<(), T39bWireError> {
        if body.len() > MAX_T39B_SUBSECTION_BYTES {
            return Err(T39bWireError::InvalidLength);
        }
        self.out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        self.out.extend_from_slice(body);
        Ok(())
    }

    fn ext<C: ChallengeField>(&mut self, x: C) {
        let start = self.out.len();
        self.out.resize(start + C::DEGREE * 8, 0u8);
        x.write_le(&mut self.out[start..]);
    }

    fn ext_slice<C: ChallengeField>(&mut self, xs: &[C]) {
        for &x in xs {
            self.ext(x);
        }
    }

    fn finish(self) -> Vec<u8> {
        self.out
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn open<C: ChallengeField>(buf: &'a [u8], expected_kind: u8) -> Result<Self, T39bWireError> {
        let mut r = Self { buf, pos: 0 };
        let magic = r.take(4)?;
        if magic != T39B_WIRE_MAGIC {
            return Err(T39bWireError::BadMagic);
        }
        let ver = r.u8()?;
        if ver != T39B_WIRE_VERSION {
            return Err(T39bWireError::BadVersion(ver));
        }
        let kind = r.u8()?;
        if kind != expected_kind {
            return Err(T39bWireError::BadKind { expected: expected_kind, got: kind });
        }
        let deg = r.u8()?;
        if deg as usize != C::DEGREE {
            return Err(T39bWireError::FieldDegreeMismatch {
                expected: C::DEGREE as u8,
                got: deg,
            });
        }
        let flags = r.u8()?;
        if flags != 0 {
            return Err(T39bWireError::BadFlags(flags));
        }
        Ok(r)
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], T39bWireError> {
        let end = self.pos.checked_add(n).ok_or(T39bWireError::Truncated)?;
        if end > self.buf.len() {
            return Err(T39bWireError::Truncated);
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, T39bWireError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, T39bWireError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, T39bWireError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// 1 length-prefixed sub-section; the cap is checked before the take.
    fn sub(&mut self) -> Result<&'a [u8], T39bWireError> {
        let n = self.u32()? as usize;
        if n > MAX_T39B_SUBSECTION_BYTES {
            return Err(T39bWireError::InvalidLength);
        }
        self.take(n)
    }

    fn ext<C: ChallengeField>(&mut self) -> Result<C, T39bWireError> {
        let bytes = self.take(C::DEGREE * 8)?;
        C::read_le(bytes).ok_or(T39bWireError::NonCanonicalLimb)
    }

    fn ext_array<C: ChallengeField, const N: usize>(&mut self) -> Result<[C; N], T39bWireError> {
        let mut out = [C::zero(); N];
        for slot in &mut out {
            *slot = self.ext()?;
        }
        Ok(out)
    }

    fn ext_vec<C: ChallengeField>(&mut self, count: usize) -> Result<Vec<C>, T39bWireError> {
        let need = count.checked_mul(C::DEGREE * 8).ok_or(T39bWireError::Truncated)?;
        if need > self.remaining() {
            return Err(T39bWireError::Truncated);
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.ext()?);
        }
        Ok(out)
    }

    fn finish(self) -> Result<(), T39bWireError> {
        if self.pos != self.buf.len() {
            return Err(T39bWireError::TrailingBytes);
        }
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// 1. MaskedLsPairProof (RP, CP8, CP16: generic W6 masked pair form)
// -----------------------------------------------------------------------------

/// Masked ragged top level (`a` or `b`, 1 round of degree 4, 3 children).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedLsRaggedLevel<C> {
    pub mu_t: C,
    /// Round evaluations at `[0, 2, 3, 4]`; `g(1)` is derived from `chat0 - (1 - z) g(0)`.
    pub round: [C; 4],
    pub children: [C; 3],
}

/// Masked binary split level joining two witness groups (1 round of degree 4, 4 children).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedLsSplitLevel<C> {
    pub mu_t: C,
    /// Round evaluations at `[0, 2, 3, 4]`.
    pub round: [C; 4],
    /// Children `[a0, b0, a1, b1]`.
    pub children: [C; 4],
}

/// Masked deep level `idx` (`0..depth`): `idx` degree-3 rounds + 1 degree-4 round + 4 children.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedLsDeepLevel<C> {
    pub mu_t: C,
    /// Evaluations at `[0, 2, 3]` for rounds `0..idx`.
    pub rounds_mid: Vec<[C; 3]>,
    /// Evaluations at `[0, 2, 3, 4]` for final round `idx`.
    pub round_last: [C; 4],
    /// Children `[a0, b0, a1, b1]`.
    pub children: [C; 4],
}

/// Generic W6-form masked LogUp pair proof for RP (`T=25`), CP8 (`T=8`), or CP16 (`T=16`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedLsPairProof<C> {
    pub table_depth: u8,
    pub wit_group_depths: Vec<u8>,
    /// Blinded witness unit root `[(P_W + c Q_W) d_W, Q_W d_W]`.
    pub w_unit_root: [C; 2],
    pub w_rag_a: MaskedLsRaggedLevel<C>,
    pub w_rag_b: MaskedLsRaggedLevel<C>,
    pub w_splits: Vec<MaskedLsSplitLevel<C>>,
    pub w_groups: Vec<Vec<MaskedLsDeepLevel<C>>>,
    /// Blinded table unit root `[(P_T + c Q_T) d_T, Q_T d_T]`.
    pub t_unit_root: [C; 2],
    pub t_rag_a: MaskedLsRaggedLevel<C>,
    pub t_rag_b: MaskedLsRaggedLevel<C>,
    pub t_deep: Vec<MaskedLsDeepLevel<C>>,
}

fn write_ragged<C: ChallengeField>(w: &mut Writer, lv: &MaskedLsRaggedLevel<C>) {
    w.ext(lv.mu_t);
    w.ext_slice(&lv.round);
    w.ext_slice(&lv.children);
}

fn read_ragged<C: ChallengeField>(r: &mut Reader<'_>) -> Result<MaskedLsRaggedLevel<C>, T39bWireError> {
    let mu_t = r.ext()?;
    let round = r.ext_array::<C, 4>()?;
    let children = r.ext_array::<C, 3>()?;
    Ok(MaskedLsRaggedLevel { mu_t, round, children })
}

fn write_split<C: ChallengeField>(w: &mut Writer, lv: &MaskedLsSplitLevel<C>) {
    w.ext(lv.mu_t);
    w.ext_slice(&lv.round);
    w.ext_slice(&lv.children);
}

fn read_split<C: ChallengeField>(r: &mut Reader<'_>) -> Result<MaskedLsSplitLevel<C>, T39bWireError> {
    let mu_t = r.ext()?;
    let round = r.ext_array::<C, 4>()?;
    let children = r.ext_array::<C, 4>()?;
    Ok(MaskedLsSplitLevel { mu_t, round, children })
}

fn write_deep<C: ChallengeField>(w: &mut Writer, lv: &MaskedLsDeepLevel<C>) {
    w.ext(lv.mu_t);
    for mid in &lv.rounds_mid {
        w.ext_slice(mid);
    }
    w.ext_slice(&lv.round_last);
    w.ext_slice(&lv.children);
}

fn read_deep<C: ChallengeField>(
    r: &mut Reader<'_>,
    idx: usize,
) -> Result<MaskedLsDeepLevel<C>, T39bWireError> {
    let need_elems = 1usize
        .checked_add(idx.checked_mul(3).ok_or(T39bWireError::InvalidLength)?)
        .and_then(|v| v.checked_add(8))
        .ok_or(T39bWireError::InvalidLength)?;
    let need_bytes = need_elems.checked_mul(C::DEGREE * 8).ok_or(T39bWireError::Truncated)?;
    if need_bytes > r.remaining() {
        return Err(T39bWireError::Truncated);
    }
    let mu_t = r.ext()?;
    let mut rounds_mid = Vec::with_capacity(idx);
    for _ in 0..idx {
        rounds_mid.push(r.ext_array::<C, 3>()?);
    }
    let round_last = r.ext_array::<C, 4>()?;
    let children = r.ext_array::<C, 4>()?;
    Ok(MaskedLsDeepLevel { mu_t, rounds_mid, round_last, children })
}

impl<C: ChallengeField> MaskedLsPairProof<C> {
    /// Validate internal shape invariants before encoding or verifying.
    pub fn check_shape(&self) -> Result<(), T39bWireError> {
        let td = self.table_depth as usize;
        if td == 0 || td > MAX_PAIR_DEPTH || self.t_deep.len() != td {
            return Err(T39bWireError::InvalidLength);
        }
        let g = self.wit_group_depths.len();
        if g == 0 || g > MAX_PAIR_GROUPS || self.w_splits.len() != g - 1 || self.w_groups.len() != g {
            return Err(T39bWireError::InvalidLength);
        }
        for (gi, &d_u8) in self.wit_group_depths.iter().enumerate() {
            let d = d_u8 as usize;
            if d == 0 || d > MAX_PAIR_DEPTH || self.w_groups[gi].len() != d {
                return Err(T39bWireError::InvalidLength);
            }
            for (idx, lv) in self.w_groups[gi].iter().enumerate() {
                if lv.rounds_mid.len() != idx {
                    return Err(T39bWireError::InvalidLength);
                }
            }
        }
        for (idx, lv) in self.t_deep.iter().enumerate() {
            if lv.rounds_mid.len() != idx {
                return Err(T39bWireError::InvalidLength);
            }
        }
        Ok(())
    }

    /// Encode into canonical versioned bytes. Refuses malformed proof shapes.
    pub fn encode(&self) -> Result<Vec<u8>, T39bWireError> {
        self.check_shape()?;
        let mut w = Writer::with_header::<C>(KIND_MASKED_LS_PAIR);
        w.u8(self.table_depth);
        w.u8(self.wit_group_depths.len() as u8);
        for &d in &self.wit_group_depths {
            w.u8(d);
        }
        w.ext_slice(&self.w_unit_root);
        write_ragged(&mut w, &self.w_rag_a);
        write_ragged(&mut w, &self.w_rag_b);
        for sp in &self.w_splits {
            write_split(&mut w, sp);
        }
        for grp in &self.w_groups {
            for lv in grp {
                write_deep(&mut w, lv);
            }
        }
        w.ext_slice(&self.t_unit_root);
        write_ragged(&mut w, &self.t_rag_a);
        write_ragged(&mut w, &self.t_rag_b);
        for lv in &self.t_deep {
            write_deep(&mut w, lv);
        }
        Ok(w.finish())
    }

    /// Fail-closed decode from untrusted bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, T39bWireError> {
        let mut r = Reader::open::<C>(bytes, KIND_MASKED_LS_PAIR)?;
        let table_depth = r.u8()?;
        let td = table_depth as usize;
        if td == 0 || td > MAX_PAIR_DEPTH {
            return Err(T39bWireError::InvalidLength);
        }
        let g = r.u8()? as usize;
        if g == 0 || g > MAX_PAIR_GROUPS {
            return Err(T39bWireError::InvalidLength);
        }
        let mut wit_group_depths = Vec::with_capacity(g);
        for _ in 0..g {
            let d = r.u8()?;
            if d == 0 || (d as usize) > MAX_PAIR_DEPTH {
                return Err(T39bWireError::InvalidLength);
            }
            wit_group_depths.push(d);
        }
        let w_unit_root = r.ext_array::<C, 2>()?;
        let w_rag_a = read_ragged(&mut r)?;
        let w_rag_b = read_ragged(&mut r)?;
        let mut w_splits = Vec::with_capacity(g - 1);
        for _ in 0..(g - 1) {
            w_splits.push(read_split(&mut r)?);
        }
        let mut w_groups = Vec::with_capacity(g);
        for &d_u8 in &wit_group_depths {
            let d = d_u8 as usize;
            let mut grp = Vec::with_capacity(d);
            for idx in 0..d {
                grp.push(read_deep(&mut r, idx)?);
            }
            w_groups.push(grp);
        }
        let t_unit_root = r.ext_array::<C, 2>()?;
        let t_rag_a = read_ragged(&mut r)?;
        let t_rag_b = read_ragged(&mut r)?;
        let mut t_deep = Vec::with_capacity(td);
        for idx in 0..td {
            t_deep.push(read_deep(&mut r, idx)?);
        }
        r.finish()?;
        Ok(Self {
            table_depth,
            wit_group_depths,
            w_unit_root,
            w_rag_a,
            w_rag_b,
            w_splits,
            w_groups,
            t_unit_root,
            t_rag_a,
            t_rag_b,
            t_deep,
        })
    }
}

// -----------------------------------------------------------------------------
// 2. RldBatchProof (RLD18, RLD23, GATE DS, B1 DS)
// -----------------------------------------------------------------------------

/// S3 batched FULL consumer identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RldKind {
    Rld18 = 1,
    Rld23 = 2,
    Gate = 3,
    B1 = 4,
}

impl RldKind {
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(v: u8) -> Result<Self, T39bWireError> {
        match v {
            1 => Ok(Self::Rld18),
            2 => Ok(Self::Rld23),
            3 => Ok(Self::Gate),
            4 => Ok(Self::B1),
            other => Err(T39bWireError::BadRldKind(other)),
        }
    }

    /// Record `1x4096x16` round count (`18 + 23 + 25 + 25 = 91` R-B frames per layer).
    pub const fn record_rounds(self) -> usize {
        match self {
            Self::Rld18 => 18,
            Self::Rld23 => 23,
            Self::Gate => 25,
            Self::B1 => 25,
        }
    }
}

/// Masked FULL DS proof for an S3 consumer (`RLD18`, `RLD23`, `GATE`, or `B1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RldBatchProof<C> {
    pub kind: RldKind,
    pub mu_t: C,
    /// `n_rounds` univariate round messages; round `j` holds `deg_j + 1` evaluations (`2..=9`).
    pub rounds: Vec<Vec<C>>,
    /// Raised atom finals `hat_i = atom_i~(rho) + kappa_i * m_i`.
    pub hats: Vec<C>,
    /// Optional explicit receiver scalars (empty in standard 0xF6 form; screened against spec).
    pub receiver_terms: Vec<C>,
}

impl<C: ChallengeField> RldBatchProof<C> {
    /// Validate internal shape bounds before encoding or verifying.
    pub fn check_shape(&self) -> Result<(), T39bWireError> {
        if self.rounds.is_empty() || self.rounds.len() > MAX_RLD_ROUNDS {
            return Err(T39bWireError::InvalidLength);
        }
        for rd in &self.rounds {
            if rd.len() < 2 || rd.len() > MAX_RLD_DEG + 1 {
                return Err(T39bWireError::InvalidLength);
            }
        }
        if self.hats.len() > MAX_RLD_HATS || self.receiver_terms.len() > MAX_RLD_HATS {
            return Err(T39bWireError::InvalidLength);
        }
        Ok(())
    }

    /// Encode into canonical versioned bytes.
    pub fn encode(&self) -> Result<Vec<u8>, T39bWireError> {
        self.check_shape()?;
        let mut w = Writer::with_header::<C>(KIND_RLD_BATCH);
        w.u8(self.kind.to_u8());
        w.u8(self.rounds.len() as u8);
        w.u16(self.hats.len() as u16);
        w.u16(self.receiver_terms.len() as u16);
        w.ext(self.mu_t);
        for rd in &self.rounds {
            w.u8(rd.len() as u8);
            w.ext_slice(rd);
        }
        w.ext_slice(&self.hats);
        w.ext_slice(&self.receiver_terms);
        Ok(w.finish())
    }

    /// Fail-closed decode from untrusted bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, T39bWireError> {
        let mut r = Reader::open::<C>(bytes, KIND_RLD_BATCH)?;
        let kind = RldKind::from_u8(r.u8()?)?;
        let n_rounds = r.u8()? as usize;
        if n_rounds == 0 || n_rounds > MAX_RLD_ROUNDS {
            return Err(T39bWireError::InvalidLength);
        }
        let n_hats = r.u16()? as usize;
        let n_recv = r.u16()? as usize;
        if n_hats > MAX_RLD_HATS || n_recv > MAX_RLD_HATS {
            return Err(T39bWireError::InvalidLength);
        }
        let mu_t = r.ext()?;
        let mut rounds = Vec::with_capacity(n_rounds);
        for _ in 0..n_rounds {
            let rlen = r.u8()? as usize;
            if rlen < 2 || rlen > MAX_RLD_DEG + 1 {
                return Err(T39bWireError::InvalidLength);
            }
            rounds.push(r.ext_vec(rlen)?);
        }
        let hats = r.ext_vec(n_hats)?;
        let receiver_terms = r.ext_vec(n_recv)?;
        r.finish()?;
        Ok(Self { kind, mu_t, rounds, hats, receiver_terms })
    }
}

// -----------------------------------------------------------------------------
// 3. WoRaisedFinalsProof (F-1: 32 x 3 active wo finals, +96 R-S, 0 R-B)
// -----------------------------------------------------------------------------

/// Raised finals for one attention head's `wo` requant unit at `rho_wo`:
/// `[sg_hat, mlo_hat, mhi_hat]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WoHeadFinals<C> {
    pub hats: [C; WO_HEAD_FINALS],
}

/// Layer-wide F-1 proof carrying `[sg,mlo,mhi]` for all 32 heads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WoRaisedFinalsProof<C> {
    pub heads: Vec<WoHeadFinals<C>>,
}

impl<C: ChallengeField> WoRaisedFinalsProof<C> {
    /// Validate head count bounds.
    pub fn check_shape(&self) -> Result<(), T39bWireError> {
        if self.heads.is_empty() || self.heads.len() > MAX_WO_HEADS {
            return Err(T39bWireError::InvalidLength);
        }
        Ok(())
    }

    /// Encode into canonical versioned bytes.
    pub fn encode(&self) -> Result<Vec<u8>, T39bWireError> {
        self.check_shape()?;
        let mut w = Writer::with_header::<C>(KIND_WO_RAISED_FINALS);
        w.u16(self.heads.len() as u16);
        for h in &self.heads {
            w.ext_slice(&h.hats);
        }
        Ok(w.finish())
    }

    /// Fail-closed decode from untrusted bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, T39bWireError> {
        let mut r = Reader::open::<C>(bytes, KIND_WO_RAISED_FINALS)?;
        let n_heads = r.u16()? as usize;
        if n_heads == 0 || n_heads > MAX_WO_HEADS {
            return Err(T39bWireError::InvalidLength);
        }
        let need = n_heads
            .checked_mul(WO_HEAD_FINALS)
            .and_then(|n| n.checked_mul(C::DEGREE * 8))
            .ok_or(T39bWireError::Truncated)?;
        if need > r.remaining() {
            return Err(T39bWireError::Truncated);
        }
        let mut heads = Vec::with_capacity(n_heads);
        for _ in 0..n_heads {
            heads.push(WoHeadFinals { hats: r.ext_array::<C, WO_HEAD_FINALS>()? });
        }
        r.finish()?;
        Ok(Self { heads })
    }
}

// -----------------------------------------------------------------------------
// 4. SinkGMaskedIpProof (N3-SINKG-IP-F6: 16-round masked IP sum-check)
// -----------------------------------------------------------------------------

/// Masked 16-round degree-2 inner-product proof for `N3-SINKG-IP-F6` on layer 15:
/// proves `<Y_rho, G_tab> + kappa_g * m_G = a_g` using 16 `R-B` round frames and
/// 1 `R-S` scalar group (`m_y`) raising `y_g_hat = G_tab~(r_g) * Y_rho~(r_g) + kappa_y * m_y`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SinkGMaskedIpProof<C> {
    pub mu_t: C,
    /// 16 degree-2 rounds `[h_j(0), h_j(1), h_j(2)]`.
    pub rounds: [[C; 3]; SINK_G_ROUNDS],
    /// Raised final `G_tab~(r_g) * Y_rho~(r_g) + r_15 * (1 - r_15) * m_y`.
    pub y_g_hat: C,
}

impl<C: ChallengeField> SinkGMaskedIpProof<C> {
    /// Encode into canonical versioned bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer::with_header::<C>(KIND_SINK_G_MASKED_IP);
        w.ext(self.mu_t);
        for rd in &self.rounds {
            w.ext_slice(rd);
        }
        w.ext(self.y_g_hat);
        w.finish()
    }

    /// Fail-closed decode from untrusted bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, T39bWireError> {
        let mut r = Reader::open::<C>(bytes, KIND_SINK_G_MASKED_IP)?;
        let need = (1 + SINK_G_ROUNDS * 3 + 1) * C::DEGREE * 8;
        if r.remaining() < need {
            return Err(T39bWireError::Truncated);
        }
        let mu_t = r.ext()?;
        let mut rounds = [[C::zero(); 3]; SINK_G_ROUNDS];
        for rd in &mut rounds {
            *rd = r.ext_array::<C, 3>()?;
        }
        let y_g_hat = r.ext()?;
        r.finish()?;
        Ok(Self { mu_t, rounds, y_g_hat })
    }
}

// -----------------------------------------------------------------------------
// 5. T39bLayerWire (1 layer of P-T39B-U sections at exact 0xF6)
// -----------------------------------------------------------------------------

/// Wire section kind tag for [`T39bLayerWire`].
pub const KIND_T39B_LAYER: u8 = 5;
/// Byte cap of 1 sub-section of a [`T39bLayerWire`], checked before the take.
pub const MAX_T39B_SUBSECTION_BYTES: usize = 1 << 24;
/// Cap on the layer index and on the model layer count of a [`T39bLayerWire`].
pub const MAX_T39B_LAYERS: usize = 64;

/// Sub-section names of a [`T39bLayerWire`] in `0xF6` wire order (`sink_g` only on the last layer).
pub const T39B_LAYER_ORDER: [&str; 9] = ["rp", "cp8", "cp16", "rld18", "rld23", "gate", "b1", "wo", "sink_g"];
/// Sub-section names of a [`T39bLayerWire`] in `0xF7` wire order (`sink_g` (`X3`) then `sink_g_x2` (`X2`) on all layers).
pub const T39B_LAYER_ORDER_V7: [&str; 10] = [
    "rp", "cp8", "cp16", "rld18", "rld23", "gate", "b1", "wo", "sink_g", "sink_g_x2",
];

/// All `P-T39B-U` proof parts of 1 layer at exact `0xF6` or `0xF7`.
///
/// Wire: `T39B` header (kind 5) | `u16` layer | `u8` sink_g tag (`0`: none, `1`: `sink_g` only
/// at `0xF6` L15, `2`: `sink_g` then `sink_g_x2` at `0xF7` all layers) | for each present part in
/// [`T39B_LAYER_ORDER_V7`]: `u32` LE length, then the part's own `T39B`-framed bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct T39bLayerWire<C> {
    pub layer: u16,
    pub rp: MaskedLsPairProof<C>,
    pub cp8: MaskedLsPairProof<C>,
    pub cp16: MaskedLsPairProof<C>,
    pub rld18: RldBatchProof<C>,
    pub rld23: RldBatchProof<C>,
    pub gate: RldBatchProof<C>,
    pub b1: RldBatchProof<C>,
    pub wo: WoRaisedFinalsProof<C>,
    /// Site 0 (`X3`) `SinkG` proof (`0xF6`: last layer only; `0xF7`: all layers).
    pub sink_g: Option<SinkGMaskedIpProof<C>>,
    /// Site 1 (`X2`) `SinkG` proof (`0xF7`: all layers; `None` at `0xF6`).
    pub sink_g_x2: Option<SinkGMaskedIpProof<C>>,
}

fn rld_slots<C>(w: &T39bLayerWire<C>) -> [(&RldBatchProof<C>, RldKind); 4] {
    [(&w.rld18, RldKind::Rld18), (&w.rld23, RldKind::Rld23), (&w.gate, RldKind::Gate), (&w.b1, RldKind::B1)]
}

fn check_pair_record<C>(p: &MaskedLsPairProof<C>, table: usize, wit: &[usize], what: &'static str) -> Result<(), T39bWireError> {
    let depths_ok = p.wit_group_depths.len() == wit.len()
        && p.wit_group_depths.iter().zip(wit).all(|(&d, &want)| d as usize == want);
    if p.table_depth as usize != table || !depths_ok {
        return Err(T39bWireError::LayerShape(what));
    }
    Ok(())
}

fn check_rld_record<C>(p: &RldBatchProof<C>, kind: RldKind, atoms: usize, what: &'static str) -> Result<(), T39bWireError> {
    let degs = crate::fasr_next::rld::rld_record_degs(kind);
    let rounds_ok = p.rounds.len() == degs.len() && p.rounds.iter().zip(&degs).all(|(rd, &d)| rd.len() == d + 1);
    if p.kind != kind || !rounds_ok || p.hats.len() != atoms || !p.receiver_terms.is_empty() {
        return Err(T39bWireError::LayerShape(what));
    }
    Ok(())
}

impl<C: ChallengeField> T39bLayerWire<C> {
    fn check_kinds(&self) -> Result<(), T39bWireError> {
        if self.layer as usize >= MAX_T39B_LAYERS {
            return Err(T39bWireError::InvalidLength);
        }
        if self.sink_g.is_none() && self.sink_g_x2.is_some() {
            return Err(T39bWireError::InvalidLength);
        }
        for (p, want) in rld_slots(self) {
            if p.kind != want {
                return Err(T39bWireError::BadRldKind(p.kind.to_u8()));
            }
        }
        Ok(())
    }

    /// Encode into canonical versioned bytes. Refuses a part in the wrong RLD slot.
    pub fn encode(&self) -> Result<Vec<u8>, T39bWireError> {
        self.check_kinds()?;
        let sink_g_tag = match (&self.sink_g, &self.sink_g_x2) {
            (None, None) => 0u8,
            (Some(_), None) => 1u8,
            (Some(_), Some(_)) => 2u8,
            (None, Some(_)) => return Err(T39bWireError::InvalidLength),
        };
        let mut w = Writer::with_header::<C>(KIND_T39B_LAYER);
        w.u16(self.layer);
        w.u8(sink_g_tag);
        w.sub(&self.rp.encode()?)?;
        w.sub(&self.cp8.encode()?)?;
        w.sub(&self.cp16.encode()?)?;
        for (p, _) in rld_slots(self) {
            w.sub(&p.encode()?)?;
        }
        w.sub(&self.wo.encode()?)?;
        if let Some(sg) = &self.sink_g {
            w.sub(&sg.encode())?;
        }
        if let Some(sg2) = &self.sink_g_x2 {
            w.sub(&sg2.encode())?;
        }
        Ok(w.finish())
    }

    /// Fail-closed decode from untrusted bytes: every part decodes to its exact end.
    pub fn decode(bytes: &[u8]) -> Result<Self, T39bWireError> {
        let mut r = Reader::open::<C>(bytes, KIND_T39B_LAYER)?;
        let layer = r.u16()?;
        let sink_g_count = match r.u8()? {
            0 => 0u8,
            1 => 1,
            2 => 2,
            _ => return Err(T39bWireError::InvalidLength),
        };
        let rp = MaskedLsPairProof::decode(r.sub()?)?;
        let cp8 = MaskedLsPairProof::decode(r.sub()?)?;
        let cp16 = MaskedLsPairProof::decode(r.sub()?)?;
        let rld18 = RldBatchProof::decode(r.sub()?)?;
        let rld23 = RldBatchProof::decode(r.sub()?)?;
        let gate = RldBatchProof::decode(r.sub()?)?;
        let b1 = RldBatchProof::decode(r.sub()?)?;
        let wo = WoRaisedFinalsProof::decode(r.sub()?)?;
        let sink_g = if sink_g_count >= 1 { Some(SinkGMaskedIpProof::decode(r.sub()?)?) } else { None };
        let sink_g_x2 = if sink_g_count >= 2 { Some(SinkGMaskedIpProof::decode(r.sub()?)?) } else { None };
        r.finish()?;
        let out = Self { layer, rp, cp8, cp16, rld18, rld23, gate, b1, wo, sink_g, sink_g_x2 };
        out.check_kinds()?;
        Ok(out)
    }

    /// Screen the `1x4096x16` record shape of layer `self.layer` in a model of `n_layers` at
    /// statement byte `stmt`: pair depths (`RP_GN3_DEPTH = 16` on L15 at `0xF6`;
    /// `RP_GN3_DEPTH_V7_STEP_C = 20` on all layers at `0xF7`), RLD rounds, degrees and atom
    /// counts, empty receiver terms, 32 `wo` heads, and SinkG presence (`1` on L15 at `0xF6`,
    /// `2` (`sink_g` + `sink_g_x2`) on all layers at `0xF7`).
    pub fn check_record_shape_at(&self, stmt: u8, n_layers: usize) -> Result<(), T39bWireError> {
        use crate::fasr_next::rld::{B1_ATOMS, GATE_ATOMS, RLD18_ATOMS, RLD23_ATOMS};
        use crate::fasr_next::t39b_plan as plan;
        let layer = self.layer as usize;
        if n_layers == 0 || n_layers > MAX_T39B_LAYERS || layer >= n_layers {
            return Err(T39bWireError::LayerShape("layer index outside the model"));
        }
        let last = layer + 1 == n_layers;
        let is_v7 = zkml_verifier::fasr_next::is_v7zk(stmt);
        if is_v7 {
            if self.sink_g.is_none() || self.sink_g_x2.is_none() {
                return Err(T39bWireError::SinkGPresence { layer: self.layer, last });
            }
        } else if self.sink_g.is_some() != last || self.sink_g_x2.is_some() {
            return Err(T39bWireError::SinkGPresence { layer: self.layer, last });
        }
        let config = plan::T39bPlanConfig::for_layer_at(stmt, layer, n_layers);
        let mut rp = vec![plan::RP_G18_DEPTH, plan::RP_G23_DEPTH, plan::RP_G25A_DEPTH, plan::RP_G25B_DEPTH];
        if config.has_g_n3 {
            rp.push(config.g_n3_depth);
        }
        check_pair_record(&self.rp, plan::RP_TABLE_DEPTH, &rp, "rp")?;
        check_pair_record(&self.cp8, plan::CP8_TABLE_DEPTH, &[plan::CP8_WIT_DEPTH], "cp8")?;
        check_pair_record(&self.cp16, plan::CP16_TABLE_DEPTH, &[plan::CP16_WIT_DEPTH], "cp16")?;
        check_rld_record(&self.rld18, RldKind::Rld18, RLD18_ATOMS, "rld18")?;
        check_rld_record(&self.rld23, RldKind::Rld23, RLD23_ATOMS, "rld23")?;
        check_rld_record(&self.gate, RldKind::Gate, GATE_ATOMS, "gate")?;
        check_rld_record(&self.b1, RldKind::B1, B1_ATOMS, "b1")?;
        if self.wo.heads.len() != crate::fasr_next::exp::d29::HEADS_RECORD {
            return Err(T39bWireError::LayerShape("wo"));
        }
        Ok(())
    }

    pub fn check_record_shape(&self, n_layers: usize) -> Result<(), T39bWireError> {
        self.check_record_shape_at(zkml_verifier::fasr_next::STMT_DEV_V6ZK, n_layers)
    }
}

/// 1 byte range of an encoded [`T39bLayerWire`]. `label` ends in `/fe` for field elements and
/// in `/struct` for magic, version, kind, degree, flags, layer index, counts, depths and lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct T39bSpan {
    pub start: usize,
    pub len: usize,
    pub label: &'static str,
}

const HEADER_BYTES: usize = 8;

fn part_labels(part: &str) -> (&'static str, &'static str) {
    match part {
        "rp" => ("t39b/rp/struct", "t39b/rp/fe"),
        "cp8" => ("t39b/cp8/struct", "t39b/cp8/fe"),
        "cp16" => ("t39b/cp16/struct", "t39b/cp16/fe"),
        "rld18" => ("t39b/rld18/struct", "t39b/rld18/fe"),
        "rld23" => ("t39b/rld23/struct", "t39b/rld23/fe"),
        "gate" => ("t39b/gate/struct", "t39b/gate/fe"),
        "b1" => ("t39b/b1/struct", "t39b/b1/fe"),
        "wo" => ("t39b/wo/struct", "t39b/wo/fe"),
        _ => ("t39b/sink_g/struct", "t39b/sink_g/fe"),
    }
}

struct SpanWalk<'a> {
    buf: &'a [u8],
    pos: usize,
    out: Vec<T39bSpan>,
}

impl SpanWalk<'_> {
    fn mark(&mut self, n: usize, label: &'static str) -> Result<(), T39bWireError> {
        let pos = self.pos;
        let end = pos.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or(T39bWireError::Truncated)?;
        let extend = matches!(self.out.last(), Some(s) if s.label == label && s.start + s.len == pos);
        if extend {
            if let Some(s) = self.out.last_mut() {
                s.len += n;
            }
        } else if n > 0 {
            self.out.push(T39bSpan { start: pos, len: n, label });
        }
        self.pos = end;
        Ok(())
    }

    fn byte(&self, off: usize) -> Result<u8, T39bWireError> {
        self.buf.get(self.pos + off).copied().ok_or(T39bWireError::Truncated)
    }

    fn u32_at(&self, off: usize) -> Result<usize, T39bWireError> {
        Ok(u32::from_le_bytes([self.byte(off)?, self.byte(off + 1)?, self.byte(off + 2)?, self.byte(off + 3)?]) as usize)
    }

    /// 1 part body of `len` bytes, already decoded by its own `decode`.
    fn part(&mut self, part: &str, len: usize, elem: usize) -> Result<(), T39bWireError> {
        let (st, fe) = part_labels(part);
        let end = self.pos + len;
        match self.byte(5)? {
            KIND_MASKED_LS_PAIR => {
                let g = self.byte(HEADER_BYTES + 1)? as usize;
                self.mark(HEADER_BYTES + 2 + g, st)?;
            }
            KIND_RLD_BATCH => {
                let n_rounds = self.byte(HEADER_BYTES + 1)? as usize;
                self.mark(HEADER_BYTES + 6, st)?;
                self.mark(elem, fe)?;
                for _ in 0..n_rounds {
                    let rlen = self.byte(0)? as usize;
                    self.mark(1, st)?;
                    self.mark(rlen * elem, fe)?;
                }
            }
            KIND_WO_RAISED_FINALS => self.mark(HEADER_BYTES + 2, st)?,
            KIND_SINK_G_MASKED_IP => self.mark(HEADER_BYTES, st)?,
            got => return Err(T39bWireError::BadKind { expected: KIND_T39B_LAYER, got }),
        }
        let rest = end.checked_sub(self.pos).ok_or(T39bWireError::InvalidLength)?;
        if rest % elem != 0 {
            return Err(T39bWireError::InvalidLength);
        }
        self.mark(rest, fe)
    }
}

/// The spans of an encoded [`T39bLayerWire`]: contiguous, in order, and covering every byte.
/// Decodes `bytes` first, so it refuses exactly the inputs [`T39bLayerWire::decode`] refuses.
pub fn t39b_layer_spans<C: ChallengeField>(bytes: &[u8]) -> Result<Vec<T39bSpan>, T39bWireError> {
    let wire = T39bLayerWire::<C>::decode(bytes)?;
    let elem = C::DEGREE * 8;
    let mut w = SpanWalk { buf: bytes, pos: 0, out: Vec::new() };
    w.mark(HEADER_BYTES + 3, "t39b/layer/struct")?;
    let n_parts = match (&wire.sink_g, &wire.sink_g_x2) {
        (None, None) => 8,
        (Some(_), None) => 9,
        (Some(_), Some(_)) => 10,
        (None, Some(_)) => return Err(T39bWireError::InvalidLength),
    };
    for part in &T39B_LAYER_ORDER_V7[..n_parts] {
        let len = w.u32_at(0)?;
        w.mark(4, "t39b/layer/struct")?;
        w.part(part, len, elem)?;
    }
    if w.pos != bytes.len() {
        return Err(T39bWireError::TrailingBytes);
    }
    Ok(w.out)
}
