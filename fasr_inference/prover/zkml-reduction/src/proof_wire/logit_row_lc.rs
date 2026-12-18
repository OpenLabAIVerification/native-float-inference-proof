use crate::committed_logit_row::{CommittedLogitRowProof, HEAD_FT_INSTANCES_V6};
use crate::fasr_next::ft_stack::RtieMaskedProof;
use crate::goldilocks::Ext as E;
use zkml_verifier::wire::{Reader, WireError};

use super::{put_batch_unit, ProofWire, TailUnit};

/// Wire tag of `LogitRowFt::ArgmaxLc` inside `put_opt_logit_rows_c` / `get_opt_logit_rows_c`.
pub const TAG_ARGMAX_LC: u8 = 3;

/// Write only the 2 masked head FT instances (used by `ProofWire::put` and `put_tag3`).
pub fn put_ft_only(w: &mut Vec<u8>, ft: &[RtieMaskedProof<E>; HEAD_FT_INSTANCES_V6]) {
    for inst in ft {
        inst.put(w);
    }
}

/// Write tag `3` (`ArgmaxLc`) committed logit-row payload: tag byte + `[ft; 2]` + batch + open.
/// Emits zero `root`, `max`, `rho_at`, or `xi_at` bytes.
pub fn put_tag3(
    w: &mut Vec<u8>,
    c: &CommittedLogitRowProof,
    ft: &[RtieMaskedProof<E>; HEAD_FT_INSTANCES_V6],
) {
    w.push(TAG_ARGMAX_LC);
    put_ft_only(w, ft);
    put_batch_unit(w, &c.batch, TailUnit::Clear("logit_row_batch"));
    c.open.put(w);
}

/// Decode tag `3` (`ArgmaxLc`): `[ft; 2] ++ batch ++ open`, after the tag byte the caller read.
pub fn get_tag3(r: &mut Reader<'_>) -> Result<CommittedLogitRowProof, WireError> {
    let f0 = RtieMaskedProof::<E>::get(r)?;
    let f1 = RtieMaskedProof::<E>::get(r)?;
    let batch = super::get_batch_unit(r, TailUnit::Clear("logit_row_batch"))?;
    let open = crate::hash_pcs::LigeroProofExt::get(r)?;
    Ok(CommittedLogitRowProof {
        root: [0u8; 32],
        max: Vec::new(),
        rho_at: <E as ark_ff::Zero>::zero(),
        xi_at: <E as ark_ff::Zero>::zero(),
        ft: crate::committed_logit_row::LogitRowFt::ArgmaxLc(Box::new([f0, f1])),
        batch,
        open,
    })
}
