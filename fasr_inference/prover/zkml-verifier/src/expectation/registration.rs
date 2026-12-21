//! Model owner registration container and wire codec.
//!
//! Pure move from `expectation.rs` (Seam S0Z; owned by lane Z3A).

use crate::sound_inference::{Dims, LayerRoots, LeafFracs, RopeStatement};
use crate::wire::{self, Reader, WireError};
use crate::Root;

use super::{LayerExpectation, ModelExpectation, PinMode};

#[derive(Clone, Debug, PartialEq, Default)]
pub struct ModelRegistration {
    pub dims: Dims,
    pub rope: RopeStatement,
    /// The leaf exponent of any gather of the registered embedding table: a
    /// property of the table's format, which is why an owner can publish it once
    /// while `x0_root` itself is per-prompt.
    pub x0_frac: u32,
    pub w_unemb_root: Root,
    pub w_unemb_frac: u32,
    pub w_embed_root: Root,
    /// In LAYER order, layer 0 first.
    pub layers: Vec<LayerExpectation>,
}

/// Distinct from [`super::EXPECT_MAGIC`] and from `wire::MAGIC`, for the same
/// reason they are distinct from each other: a registration is not an
/// expectation (it pins no run) and handing one to `--expect` must be a decode
/// failure rather than a file that silently pins nothing.
pub const REGISTRATION_MAGIC: &[u8; 8] = b"ZKMLREG1";

/// Its own version line, independent of [`super::EXPECT_VERSION`] and of
/// `wire::VERSION`: a registration outlives the proofs made against it, so it
/// must not be re-issued (which means re-committing, which means a new root and
/// a link proof) because an unrelated layout moved.
pub const REGISTRATION_VERSION: u32 = 1;

/// Read the framing magic and registration version word without decoding the
/// body. Used by the statement-version admission door (R-W2) so version-1,
/// version-2 and version-6 files are dispatched strictly by statement version.
pub fn peek_registration_version(buf: &[u8]) -> Result<u32, WireError> {
    let mut r = Reader::new(buf);
    if r.take(8)? != &REGISTRATION_MAGIC[..] {
        return Err(WireError::BadFraming);
    }
    r.u32()
}

impl ModelRegistration {
    /// `REGISTRATION_MAGIC | REGISTRATION_VERSION | fields`, canonical and
    /// deterministic: it is what an owner signs.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(REGISTRATION_MAGIC);
        wire::put_u32(&mut w, REGISTRATION_VERSION);
        self.dims.put(&mut w);
        self.rope.put(&mut w);
        wire::put_u32(&mut w, self.x0_frac);
        wire::put_arr32(&mut w, &self.w_unemb_root);
        wire::put_u32(&mut w, self.w_unemb_frac);
        wire::put_arr32(&mut w, &self.w_embed_root);
        wire::put_vec(&mut w, &self.layers, |w, l| {
            l.roots.put(w);
            l.leaves.put(w);
        });
        w
    }

    /// Inverse of [`Self::to_bytes`], and TOTAL like every decoder in this file.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WireError> {
        let mut r = Reader::new(buf);
        if r.take(8)? != &REGISTRATION_MAGIC[..] {
            return Err(WireError::BadFraming);
        }
        if r.u32()? != REGISTRATION_VERSION {
            return Err(WireError::BadFraming);
        }
        let out = ModelRegistration {
            dims: Dims::get(&mut r)?,
            rope: RopeStatement::get(&mut r)?,
            x0_frac: r.u32()?,
            w_unemb_root: r.arr32()?,
            w_unemb_frac: r.u32()?,
            w_embed_root: r.arr32()?,
            layers: r.vec(|r| {
                Ok(LayerExpectation { roots: LayerRoots::get(r)?, leaves: LeafFracs::get(r)? })
            })?,
        };
        r.finish()?;
        Ok(out)
    }

    /// The expectation an auditor holding this registration and its own
    /// `(token_ids, prompt_len, response)` pins with.
    ///
    /// The model half comes from here; the RUN half and both policy floors are
    /// the auditor's arguments, which is the whole division of labour Route 2
    /// rests on. [`ModelExpectation::x0_root`] is left zero and is not compared
    /// under [`PinMode::Registered`]; see [`ModelExpectation::check`].
    #[allow(clippy::too_many_arguments)]
    pub fn expectation(
        &self,
        min_soundness_epoch: u32,
        min_pcs_queries: usize,
        // THE AUDITOR'S, not the registration's. A registration is about the
        // MODEL and a profile is about the RUN: `private-weights` and
        // `private-prompt` share a registration, and it is the auditor who says
        // which of the two it is being shown.
        profile: crate::profile::Profile,
        token_ids: Option<Vec<u32>>,
        prompt_len: u32,
        response: Vec<u32>,
        eos_ids: Vec<u32>,
    ) -> ModelExpectation {
        ModelExpectation {
            min_soundness_epoch,
            pin: PinMode::Registered,
            profile,
            dims: self.dims,
            rope: self.rope.clone(),
            x0_root: [0u8; 32],
            x0_frac: self.x0_frac,
            w_unemb_root: self.w_unemb_root,
            w_unemb_frac: self.w_unemb_frac,
            w_embed_root: self.w_embed_root,
            token_ids,
            prompt_len,
            response,
            eos_ids,
            min_pcs_queries,
            layers: self.layers.clone(),
            stmt: None,
            design: None,
            v4: None,
            reg_mr14: None,
        }
    }
}
