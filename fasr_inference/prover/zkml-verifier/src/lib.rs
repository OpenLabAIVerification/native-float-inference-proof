#![forbid(unsafe_code)]

pub mod db_commit;
pub mod ew_guard;
pub mod expectation;
pub mod fasr_next;
pub mod frac_table_v6;
pub mod len_fields_v6;
pub mod profile;
pub mod reg_oracle_guard;
pub mod registration_v4;
pub mod sound_inference;
pub mod statement_v13;
pub mod statement_v14;
pub mod train_step;
pub mod wire;
#[cfg(feature = "wire-classify")]
pub mod wire_classify;

/// A Goldilocks base-field element in canonical `u64` form.
///
/// The boundary speaks integers, not field types: `Goldilocks` is an arkworks
/// Montgomery type living in the prover crate, and naming it here would be the
/// dependency this crate exists to refuse.
pub type Fe = u64;

/// A `GF(p^2)` element as `(c0, c1)` in canonical `u64` form.
#[cfg(not(feature = "field_k3"))]
pub type Fe2 = [u64; 2];
/// The challenge-field element of a `field_k3` build: `(c0, c1, c2)`, GF(p^3).
#[cfg(feature = "field_k3")]
pub type Fe2 = [u64; 3];

/// A Merkle root: the entirety of a Ligero commitment (`hash_pcs::
/// LigeroCommitment` is a newtype over exactly this).
pub type Root = [u8; 32];
