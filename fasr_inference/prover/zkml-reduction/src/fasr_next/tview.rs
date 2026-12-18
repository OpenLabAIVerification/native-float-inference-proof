use super::field::B;
use super::fs::{KIND_ABSORB, KIND_SQUEEZE, FsChain, Tag, header, le256_mod};
use crate::transcript::Transcript;

pub struct TView<'a> {
    t: &'a mut Transcript,
}

impl<'a> TView<'a> {
    pub fn new(t: &'a mut Transcript) -> Self {
        TView { t }
    }
}

impl FsChain for TView<'_> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        #[cfg(feature = "test-support")]
        crate::a14_trace::note(crate::a14_trace::Stream::T, crate::a14_trace::Kind::Absorb, tag.bytes());
        let mut b = header(KIND_ABSORB, tag, payload.len());
        b.extend_from_slice(payload);
        self.t.absorb_bytes(&b);
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        #[cfg(feature = "test-support")]
        crate::a14_trace::note(crate::a14_trace::Stream::T, crate::a14_trace::Kind::Squeeze, tag.bytes());
        self.t.absorb_bytes(&header(KIND_SQUEEZE, tag, 0));
        self.t.squeeze_coords::<B>(k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        assert!(n > 0, "index over an empty range");
        #[cfg(feature = "test-support")]
        crate::a14_trace::note(crate::a14_trace::Stream::T, crate::a14_trace::Kind::Squeeze, tag.bytes());
        self.t.absorb_bytes(&header(KIND_SQUEEZE, tag, 0));
        let s = self.t.digest();
        self.t.absorb_bytes(&s);
        le256_mod(&s, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.t.digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        None
    }
}
