use sha3::{Digest, Keccak256};

/// Domain separators, `zkml/<name>/vN` per `scale.rs`'s convention. Leaf and
/// node tags differ so a 64-byte internal node can never be reinterpreted as a
/// two-token leaf (the classic second-preimage attack on unseparated Merkle
/// trees), and the PRP tag keeps `κ` out of both.
pub const SHARD_LEAF_TAG: &[u8] = b"zkml/shard-leaf/v1";
pub const SHARD_NODE_TAG: &[u8] = b"zkml/shard-node/v1";
pub const SHARD_PRP_TAG: &[u8] = b"zkml/shard-prp/v1";
/// The empty-slot leaf, for datasets whose sequence count is not a power of two.
/// Tagged separately so a padding slot cannot be opened as a real sequence.
pub const SHARD_PAD_TAG: &[u8] = b"zkml/shard-pad/v1";
/// The per-step batch commitment ([`TokenCommitment`]). Separate from the shard
/// leaf tag because the two hash different messages for different readers: the
/// leaf is `H_D`'s, unsalted and positioned; this one is the STATEMENT's, salted
/// and indexed by step.
pub const TRAIN_TOKENS_TAG: &[u8] = b"zkml/train-tokens/v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenCommitment {
    pub digest: [u8; 32],
    pub n_tokens: u64,
}

impl TokenCommitment {
    /// The 40 bytes a statement carries, framed so no two commitments collide by
    /// re-segmentation.
    pub fn absorb_bytes(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[..32].copy_from_slice(&self.digest);
        out[32..].copy_from_slice(&self.n_tokens.to_le_bytes());
        out
    }
}

/// The auditor's copy of a step's batch. **Not part of the statement**, and
/// deliberately a separate type from [`TokenCommitment`] so that "what is
/// published" and "what the verifier is handed out of band" cannot be confused
/// by reading a struct literal.
#[derive(Clone, Copy, Debug)]
pub struct TokenOpening<'a> {
    pub ids: &'a [usize],

    pub salt: [u8; 32],
}

impl<'a> TokenOpening<'a> {
    pub fn new(ids: &'a [usize], salt: [u8; 32]) -> Self {
        Self { ids, salt }
    }

    /// `H(TAG ‖ step ‖ salt ‖ len ‖ ids)`.
    ///
    /// `step` is inside the hash, so a batch commitment cannot be lifted from
    /// one step index to another even by the party that produced it: the
    /// statement-level half of the freshness obligation the shard opening gets
    /// from its derived position.
    pub fn commitment(&self, step: u64) -> TokenCommitment {
        let mut h = Keccak256::new();
        h.update(TRAIN_TOKENS_TAG);
        h.update(step.to_le_bytes());
        h.update(self.salt);
        h.update((self.ids.len() as u64).to_le_bytes());
        for &t in self.ids {
            h.update((t as u64).to_le_bytes());
        }
        TokenCommitment { digest: h.finalize().into(), n_tokens: self.ids.len() as u64 }
    }

    /// Does this opening open `c` at step `step`?
    pub fn opens(&self, step: u64, c: &TokenCommitment) -> bool {
        self.commitment(step) == *c
    }

    /// The batch as [`verify_shard`] wants it: one sequence of `seq_len` tokens.
    ///
    /// A training step's `token_ids` is one flat window; the dataset tree's leaf
    /// is a whole sequence. At `seqs_per_worker = 1` they are the same object and
    /// this is the only conversion needed.
    ///
    /// `seq_len == 0` returns EMPTY rather than panicking in `chunks`. The caller
    /// that matters is [`crate::train_run::verify_run`], which calls this BEFORE
    /// [`verify_shard`] gets to refuse the degenerate dataset: so a published
    /// `DatasetCommitment { seq_len: 0 }` aborted the auditor instead of being
    /// refused (round 12, RT12-C). The refusal itself stays where it belongs, in
    /// `verify_shard`'s `EmptyDataset` row.
    pub fn as_sequences(&self, seq_len: u32) -> Vec<Vec<u32>> {
        if seq_len == 0 {
            return Vec::new();
        }
        self.ids
            .chunks(seq_len as usize)
            .map(|c| c.iter().map(|&t| t as u32).collect())
            .collect()
    }
}

/// The public dataset commitment `H_D`, plus the two dimensions the statement
/// needs in order to recompute a position. All three are public parameters of
/// the run, fixed at setup and (in the full design) carried in `H_Z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DatasetCommitment {
    pub root: [u8; 32],
    /// Number of SEQUENCES, not tokens. The leaf is a whole sequence: that is
    /// what divides the verifier's `log|D|` term by the sequence length, and it
    /// is the reason the cost lands four orders of magnitude under `A`.
    pub n_seq: u64,
    pub seq_len: u32,
}

/// The per-worker opening a local step proof carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardOpening {
    /// One Merkle path per sequence, root-last-exclusive (siblings bottom-up).
    /// The POSITIONS are deliberately NOT a field: they are recomputed by
    /// [`verify_shard`] from `(κ, t, w, i)`. A declared position is exactly the
    /// hole this module closes.
    pub paths: Vec<Vec<[u8; 32]>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShardFault {
    /// The worker presented a different number of sequences than the schedule
    /// assigns it.
    BatchShape { declared: usize, derived: usize },
    /// A sequence is not `seq_len` tokens.
    SeqShape { index: usize, declared: usize, derived: u32 },
    /// A Merkle path is not `ceil(log2(n_seq))` long.
    PathShape { index: usize, declared: usize, derived: usize },
    /// Obligations (1)+(2): the sequence the forward consumed does not hash,
    /// at the position the schedule DERIVES, into `H_D`. This is the one fault
    /// a substituted shard produces: the tokens may be perfectly good dataset
    /// members, at a position that is not this worker's.
    NotAtScheduledPosition { index: usize, position: u64 },
    /// Obligation (3): two sequences of one step landed on one position. Cannot
    /// happen while positions are derived (the derivation is injective); it is
    /// checked anyway, because it is the row that catches a broken derivation
    /// rather than a lying prover.
    Collision { position: u64 },

    Coverage { missing: u64 },
    /// The dataset is degenerate (no sequences, or empty sequences).
    EmptyDataset,

    BadWindow { workers: u32, seqs_per_worker: u32, worker: u32 },
}

/// The step's window, refused rather than asserted. Shared by [`verify_shard`]
/// and [`covers_step_exactly`] because both derive positions from it and
/// [`schedule_position`]: a DERIVATION, not a verifier: panics on a window it
/// cannot honour.
fn check_window(workers: u32, seqs_per_worker: u32, worker: u32) -> Result<(), ShardFault> {
    if workers == 0 || seqs_per_worker == 0 || worker >= workers {
        return Err(ShardFault::BadWindow { workers, seqs_per_worker, worker });
    }
    Ok(())
}

fn ceil_log2(n: u64) -> usize {
    if n <= 1 {
        0
    } else {
        (u64::BITS - (n - 1).leading_zeros()) as usize
    }
}

/// `H(LEAF ‖ j ‖ ids)`: the position is INSIDE the leaf, so a valid sequence
/// cannot be relocated to another slot even by a prover who holds the whole
/// tree.
pub fn shard_leaf(position: u64, ids: &[u32]) -> [u8; 32] {
    let mut h = Keccak256::new();
    h.update(SHARD_LEAF_TAG);
    h.update(position.to_le_bytes());
    h.update((ids.len() as u64).to_le_bytes());
    for &t in ids {
        h.update(t.to_le_bytes());
    }
    h.finalize().into()
}

fn pad_leaf(position: u64) -> [u8; 32] {
    let mut h = Keccak256::new();
    h.update(SHARD_PAD_TAG);
    h.update(position.to_le_bytes());
    h.finalize().into()
}

fn shard_node(l: &[u8; 32], r: &[u8; 32]) -> [u8; 32] {
    let mut h = Keccak256::new();
    h.update(SHARD_NODE_TAG);
    h.update(l);
    h.update(r);
    h.finalize().into()
}

/// The whole Merkle tree, levels bottom-up. Only the prover holds this; the
/// verifier holds [`DatasetCommitment`] alone.
pub struct DatasetTree {
    pub commitment: DatasetCommitment,
    levels: Vec<Vec<[u8; 32]>>,
}

impl DatasetTree {
    /// `H_D` over a corpus already chunked into fixed-length sequences.
    pub fn commit(seqs: &[Vec<u32>], seq_len: u32) -> Result<Self, ShardFault> {
        if seqs.is_empty() || seq_len == 0 {
            return Err(ShardFault::EmptyDataset);
        }
        for (i, s) in seqs.iter().enumerate() {
            if s.len() != seq_len as usize {
                return Err(ShardFault::SeqShape { index: i, declared: s.len(), derived: seq_len });
            }
        }
        let n_seq = seqs.len() as u64;
        let depth = ceil_log2(n_seq);
        let width = 1usize << depth;
        let mut level: Vec<[u8; 32]> = (0..width)
            .map(|j| if j < seqs.len() { shard_leaf(j as u64, &seqs[j]) } else { pad_leaf(j as u64) })
            .collect();
        let mut levels = vec![level.clone()];
        while level.len() > 1 {
            level = level.chunks(2).map(|c| shard_node(&c[0], &c[1])).collect();
            levels.push(level.clone());
        }
        let root = levels.last().unwrap()[0];
        Ok(Self { commitment: DatasetCommitment { root, n_seq, seq_len }, levels })
    }

    /// The sibling path for slot `j`, bottom-up.
    pub fn path(&self, j: u64) -> Vec<[u8; 32]> {
        let mut idx = j as usize;
        let mut out = Vec::new();
        for level in &self.levels[..self.levels.len() - 1] {
            out.push(level[idx ^ 1]);
            idx >>= 1;
        }
        out
    }
}

fn merkle_root_from_path(mut node: [u8; 32], mut idx: u64, path: &[[u8; 32]]) -> [u8; 32] {
    for sib in path {
        node = if idx & 1 == 0 { shard_node(&node, sib) } else { shard_node(sib, &node) };
        idx >>= 1;
    }
    node
}

/// A balanced Feistel network keyed by `κ`, a bijection on `[0, 2^bits)`.
///
/// Four rounds is the standard Luby–Rackoff bound for a strong PRP; the round
/// function is Keccak, which is what the rest of the stack already hashes with.
/// Unpredictability is NOT the security goal here (see the module doc): the
/// goal is that the map is a fixed bijection no worker can influence: so the
/// round count is chosen for the bijection property and the domain separation,
/// not to resist cryptanalysis of the order.
fn prf(kappa: &[u8; 32], round: u8, width: usize, r: u64) -> u64 {
    let mut h = Keccak256::new();
    h.update(SHARD_PRP_TAG);
    h.update(kappa);
    h.update([round, width as u8]);
    h.update(r.to_le_bytes());
    let d: [u8; 32] = h.finalize().into();
    u64::from_le_bytes(d[..8].try_into().unwrap())
}

fn feistel(kappa: &[u8; 32], bits: usize, x: u64) -> u64 {
    match bits {
        0 => return 0,
        // A one-bit domain has exactly two bijections; take the keyed one.
        1 => return x ^ (prf(kappa, 0, 1, 0) & 1),
        _ => {}
    }
    // ALTERNATING (unbalanced) Feistel: each round is
    // `(L, R) ↦ (R, L ⊕ trunc_{|L|}(F(R)))`, which swaps the two halves' WIDTHS.
    // Each round is invertible (`R = L'`, `L = R' ⊕ trunc(F(L'))`), so the
    // composition is a bijection on `[0, 2^bits)`; four rounds is even, so the
    // widths return to their original assignment before the final packing.
    let (mut lb, mut rb) = (bits / 2, bits - bits / 2);
    let (mut l, mut r) = (x >> rb, x & ((1u64 << rb) - 1));
    for round in 0u8..4 {
        let f = prf(kappa, round, rb, r) & ((1u64 << lb) - 1);
        let (nl, nr) = (r, l ^ f);
        l = nl;
        r = nr;
        std::mem::swap(&mut lb, &mut rb);
    }
    debug_assert_eq!((lb, rb), (bits / 2, bits - bits / 2), "four rounds must restore the widths");
    (l << rb) | r
}

/// `π_κ`: a bijection on `[0, n_seq)` by cycle-walking [`feistel`].
///
/// Cycle-walking (Black–Rogaway) preserves bijectivity: iterating a permutation
/// of the larger domain until the image lands in the sub-domain is itself a
/// permutation of the sub-domain. Expected iterations `< 2`; the cap makes a
/// pathological key a panic rather than a hang.
pub fn prp(kappa: &[u8; 32], n_seq: u64, x: u64) -> u64 {
    assert!(x < n_seq, "prp input {x} outside [0, {n_seq})");
    let bits = ceil_log2(n_seq);
    let mut y = x;
    for _ in 0..1024 {
        y = feistel(kappa, bits, y);
        if y < n_seq {
            return y;
        }
    }
    panic!("cycle-walking did not terminate for n_seq={n_seq}");
}

pub fn schedule_position(
    kappa: &[u8; 32],
    n_seq: u64,
    workers: u32,
    seqs_per_worker: u32,
    t: u64,
    w: u32,
    i: u32,
) -> u64 {
    assert!(w < workers && i < seqs_per_worker, "position outside the step's window");
    let per_step = workers as u128 * seqs_per_worker as u128;
    let linear = (t as u128 * per_step + w as u128 * seqs_per_worker as u128 + i as u128) % n_seq as u128;
    prp(kappa, n_seq, linear as u64)
}

/// VERIFIER. Refuses unless every sequence the forward consumed is the one the
/// schedule assigns this worker at this step, opened into `H_D`.
///
/// `ids` is the token-id vector the local proof's embedding gather actually
/// indexes with: that tie is the whole point, and it is the part §7 of the
/// design document has to wire into the statement. Handing this function a
/// vector that is not the one the spine consumed proves nothing.
pub fn verify_shard(
    dc: &DatasetCommitment,
    kappa: &[u8; 32],
    workers: u32,
    seqs_per_worker: u32,
    t: u64,
    w: u32,
    ids: &[Vec<u32>],
    opening: &ShardOpening,
) -> Result<Vec<u64>, ShardFault> {
    if dc.n_seq == 0 || dc.seq_len == 0 {
        return Err(ShardFault::EmptyDataset);
    }
    check_window(workers, seqs_per_worker, w)?;
    if ids.len() != seqs_per_worker as usize {
        return Err(ShardFault::BatchShape { declared: ids.len(), derived: seqs_per_worker as usize });
    }
    if opening.paths.len() != seqs_per_worker as usize {
        return Err(ShardFault::BatchShape { declared: opening.paths.len(), derived: seqs_per_worker as usize });
    }
    let depth = ceil_log2(dc.n_seq);
    let mut positions = Vec::with_capacity(ids.len());
    for (i, seq) in ids.iter().enumerate() {
        if seq.len() != dc.seq_len as usize {
            return Err(ShardFault::SeqShape { index: i, declared: seq.len(), derived: dc.seq_len });
        }
        if opening.paths[i].len() != depth {
            return Err(ShardFault::PathShape { index: i, declared: opening.paths[i].len(), derived: depth });
        }
        // DERIVED, not read off the proof.
        let j = schedule_position(kappa, dc.n_seq, workers, seqs_per_worker, t, w, i as u32);
        let leaf = shard_leaf(j, seq);
        if merkle_root_from_path(leaf, j, &opening.paths[i]) != dc.root {
            return Err(ShardFault::NotAtScheduledPosition { index: i, position: j });
        }
        positions.push(j);
    }
    // Independent coverage row: the derivation is injective, so this can only
    // fire on a BUG in the derivation: which is exactly what it is for.
    let mut sorted = positions.clone();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        if pair[0] == pair[1] {
            return Err(ShardFault::Collision { position: pair[0] });
        }
    }
    Ok(positions)
}

pub fn covers_step_exactly(
    kappa: &[u8; 32],
    n_seq: u64,
    workers: u32,
    seqs_per_worker: u32,
    t: u64,
    shards: &[Vec<u64>],
) -> Result<(), ShardFault> {
    if n_seq == 0 {
        return Err(ShardFault::EmptyDataset);
    }
    check_window(workers, seqs_per_worker, 0)?;
    if shards.len() != workers as usize {
        return Err(ShardFault::BatchShape { declared: shards.len(), derived: workers as usize });
    }
    let mut got: Vec<u64> = shards.iter().flatten().copied().collect();
    let mut want: Vec<u64> = (0..workers)
        .flat_map(|w| {
            (0..seqs_per_worker).map(move |i| (w, i))
        })
        .map(|(w, i)| schedule_position(kappa, n_seq, workers, seqs_per_worker, t, w, i))
        .collect();
    got.sort_unstable();
    want.sort_unstable();
    if got == want {
        return Ok(());
    }
    let missing = want.iter().find(|p| !got.contains(p)).copied().unwrap_or(u64::MAX);
    Err(ShardFault::Coverage { missing })
}
