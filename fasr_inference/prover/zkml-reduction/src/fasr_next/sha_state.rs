use sha2::block_api::compress256;

const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaState {
    pub h: [u32; 8],
    pub buf: [u8; 64],
    pub buf_len: u8,
    pub _pad: [u8; 7],
    /// Bytes absorbed so far.
    pub total_len_bytes: u64,
}

/// Integration steps only: hand-off is refused outside one and under
/// ZKML_GPURES=1 (the `Transcript::import_state` door, request row).
pub fn handoff_allowed(integration_flag: bool, gpures_all: bool) -> Result<(), &'static str> {
    if gpures_all || !integration_flag {
        return Err("gpures: transcript state hand-off outside an integration step");
    }
    Ok(())
}

/// Wire size of `to_bytes`: 32 + 64 + 1 + 7 pad + 8 = 112 B.
pub const SHA_STATE_BYTES: usize = 112;

impl Default for ShaState {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaState {
    pub fn new() -> Self {
        Self { h: IV, buf: [0; 64], buf_len: 0, _pad: [0; 7], total_len_bytes: 0 }
    }

    pub fn absorb(&mut self, mut data: &[u8]) {
        self.total_len_bytes += data.len() as u64;
        if self.buf_len > 0 {
            let have = self.buf_len as usize;
            let take = (64 - have).min(data.len());
            self.buf[have..have + take].copy_from_slice(&data[..take]);
            self.buf_len += take as u8;
            data = &data[take..];
            if self.buf_len < 64 {
                return;
            }
            let b = self.buf;
            compress256(&mut self.h, &[b]);
            self.buf_len = 0;
        }
        let (blocks, rest) = data.as_chunks::<64>();
        if !blocks.is_empty() {
            compress256(&mut self.h, blocks);
        }
        self.buf = [0; 64];
        self.buf[..rest.len()].copy_from_slice(rest);
        self.buf_len = rest.len() as u8;
    }

    /// Finalize a copy: the state does not change.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = self.h;
        let mut tail = [0u8; 128];
        let n = self.buf_len as usize;
        tail[..n].copy_from_slice(&self.buf[..n]);
        tail[n] = 0x80;
        let blocks = if n < 56 { 1 } else { 2 };
        let end = blocks * 64;
        tail[end - 8..end].copy_from_slice(&(self.total_len_bytes * 8).to_be_bytes());
        for i in 0..blocks {
            let mut b = [0u8; 64];
            b.copy_from_slice(&tail[i * 64..(i + 1) * 64]);
            compress256(&mut h, &[b]);
        }
        let mut out = [0u8; 32];
        for (i, w) in h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    /// Host export: a copy of the state.
    pub fn export(&self) -> ShaState {
        *self
    }

    /// Host import: continues the stream from `s`.
    pub fn import(s: ShaState) -> Result<Self, &'static str> {
        if s.buf_len > 63 {
            return Err("sha state: buf_len above 63");
        }
        if s.buf[s.buf_len as usize..].iter().any(|b| *b != 0) {
            return Err("sha state: nonzero bytes past buf_len");
        }
        if s._pad.iter().any(|b| *b != 0) {
            return Err("sha state: nonzero padding");
        }
        if (s.total_len_bytes % 64) as u8 != s.buf_len {
            return Err("sha state: total_len_bytes does not match buf_len");
        }
        Ok(s)
    }

    /// Device image: h (LE u32 x 8), buf, buf_len, 7 zero bytes, total_len LE.
    pub fn to_bytes(&self) -> [u8; SHA_STATE_BYTES] {
        let mut o = [0u8; SHA_STATE_BYTES];
        for (i, w) in self.h.iter().enumerate() {
            o[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        o[32..96].copy_from_slice(&self.buf);
        o[96] = self.buf_len;
        o[97..104].copy_from_slice(&self._pad);
        o[104..112].copy_from_slice(&self.total_len_bytes.to_le_bytes());
        o
    }

    pub fn from_bytes(b: &[u8; SHA_STATE_BYTES]) -> Result<Self, &'static str> {
        let mut h = [0u32; 8];
        for (i, w) in h.iter_mut().enumerate() {
            *w = u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        }
        let mut buf = [0u8; 64];
        buf.copy_from_slice(&b[32..96]);
        let mut _pad = [0u8; 7];
        _pad.copy_from_slice(&b[97..104]);
        let s = Self { h, buf, buf_len: b[96], _pad, total_len_bytes: u64::from_le_bytes(b[104..112].try_into().unwrap()) };
        Self::import(s)
    }
}
