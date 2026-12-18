use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroPcs, LigeroProverState, MultilinearPcsProve};
use zkml_reduction::commitment_link::{link_point, CommitmentLink};
use zkml_reduction::hash_pcs::LigeroCommitment;

pub fn prove_link(
    pcs: &LigeroPcs,
    old: (&LigeroProverState<Goldilocks>, &LigeroCommitment),
    new: (&LigeroProverState<Goldilocks>, &LigeroCommitment),
    n_vars: usize,
) -> CommitmentLink {
    let (old_p, old_c) = old;
    let (new_p, new_c) = new;
    // THE POINT IS DERIVED, NOT CHOSEN: one definition, called by both sides, and
    // it absorbs BOTH roots before squeezing. See the module doc in
    // `zkml_reduction::commitment_link` for why `root_b` has to be in there.
    let (mut t, point) = link_point(&old_c.root, &new_c.root, n_vars);
    let (value, old_open) = pcs.open_ext(old_p, &point, &mut t);
    let (_v2, new_open) = pcs.open_ext(new_p, &point, &mut t);
    CommitmentLink {
        old_root: old_c.root,
        new_root: new_c.root,
        n_vars,
        value,
        old_open,
        new_open,
    }
}
