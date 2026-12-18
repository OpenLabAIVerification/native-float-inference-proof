use crate::goldilocks::{Goldilocks as B, Ext as E};
use crate::logup::{prove_committed_lookup, verify_committed_lookup, CommittedLookupProof};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use std::collections::HashMap;

use crate::goldilocks::lift;

/// Summed multiplicities of `table` entries across ALL `columns` (every column
/// drawn from the same public `table`). `None` if any value in any column is not
/// in the table: an honest prover cannot then build the merged argument.
pub fn merged_multiplicities(columns: &[&[B]], table: &[B]) -> Option<Vec<u64>> {
    let idx: HashMap<B, usize> = table.iter().enumerate().map(|(j, &t)| (t, j)).collect();
    let mut m = vec![0u64; table.len()];
    for col in columns {
        for &w in col.iter() {
            let j = *idx.get(&w)?;
            m[j] += 1;
        }
    }
    Some(m)
}

/// Grand LHS Σ_c Σ_i 1/(α − w_{c,i}) over every entry of every column. `None`
/// only if α coincides with a witness value (negligible probability for a random
/// α over GF(p²)).
pub fn merged_lhs(alpha: E, columns: &[&[B]]) -> Option<E> {
    let mut s = E::zero();
    for col in columns {
        for &w in col.iter() {
            s += (alpha - lift(w)).inverse()?;
        }
    }
    Some(s)
}

/// RHS Σ_j M_j/(α − t_j) from the public table and the summed multiplicities.
/// `None` only if α coincides with a table entry (negligible probability).
pub fn merged_rhs(alpha: E, table: &[B], m: &[u64]) -> Option<E> {
    if m.len() != table.len() {
        return None;
    }
    let mut s = E::zero();
    for (&tj, &mj) in table.iter().zip(m) {
        let inv = (alpha - lift(tj)).inverse()?;
        s += crate::goldilocks::lift(B::from(mj)) * inv;
    }
    Some(s)
}

/// The merged-lookup identity check at a random `alpha`: `true` iff the batched
/// LHS over all columns equals the RHS built from the claimed summed
/// multiplicities. This is the O(entries) prover-side identity whose SUCCINCT
/// (O(log n) + O(|table|)) discharge is exactly the two committed sum-checks
/// already built per-column in `logup.rs`.
pub fn check_merged_identity(columns: &[&[B]], table: &[B], m: &[u64], alpha: E) -> bool {
    match (merged_lhs(alpha, columns), merged_rhs(alpha, table, m)) {
        (Some(lhs), Some(rhs)) => lhs == rhs,
        _ => false,
    }
}

pub fn prove_committed_batch_lookup(
    columns: &[&[B]],
    table: &[B],
    transcript: &mut Transcript,
) -> Option<CommittedLookupProof> {
    let concat: Vec<B> = columns.iter().flat_map(|c| c.iter().copied()).collect();
    assert!(
        concat.len().is_power_of_two(),
        "batched witness length (Σ column lengths) must be a power of two"
    );
    prove_committed_batch_lookup_concat(&concat, table, transcript)
}

/// Batched committed lookup over an ALREADY-concatenated witness (the flat
/// `Σ_c len_c`-length column). `total_len` must be a power of two.
pub fn prove_committed_batch_lookup_concat(
    concat: &[B],
    table: &[B],
    transcript: &mut Transcript,
) -> Option<CommittedLookupProof> {
    prove_committed_lookup(concat, table, transcript)
}

pub fn verify_committed_batch_lookup(
    table: &[B],
    total_len_log2: usize,
    transcript: &mut Transcript,
    proof: &CommittedLookupProof,
) -> bool {
    verify_committed_lookup(table, total_len_log2, transcript, proof)
}
