pub const CTX_LEAF: &str = "fasr-zkml 2026-11-06 spec-v1 merkle leaf";
pub const CTX_NODE: &str = "fasr-zkml 2026-11-06 spec-v1 merkle node";
pub const SALT_TAG: &[u8; 16] = b"fasr.c2p.salt.v1";

pub type Digest = [u8; 32];

/// The fixed-width 32-byte salt label.
pub fn salt_label(layer: u32, oracle: u32, leaf: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(SALT_TAG);
    l[16..20].copy_from_slice(&layer.to_le_bytes());
    l[20..24].copy_from_slice(&oracle.to_le_bytes());
    l[24..].copy_from_slice(&leaf.to_le_bytes());
    l
}

/// The 32-byte salt of 1 leaf.
pub fn leaf_salt(seed: &[u8; 32], layer: u32, oracle: u32, leaf: u64) -> [u8; 32] {
    *blake3::keyed_hash(seed, &salt_label(layer, oracle, leaf)).as_bytes()
}

/// Kind tag of a random base cell under H1: a data-row pad or a ZK mask cell.
pub const PAD_TAG: &[u8; 16] = b"fasr.c2p.pad.v1\0";

/// The fixed-width 32-byte label of 1 random cell: `PAD_TAG || u32 layer ||
/// u32 oracle || u64 cell` (LE), cell = index in the commitment's cells.
pub fn pad_label(layer: u32, oracle: u32, cell: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(PAD_TAG);
    l[16..20].copy_from_slice(&layer.to_le_bytes());
    l[20..24].copy_from_slice(&oracle.to_le_bytes());
    l[24..].copy_from_slice(&cell.to_le_bytes());
    l
}

/// 1 random base cell: `keyed_hash(seed, pad_label)` read as a LE u256, mod
/// p (bias at most 2^-192 per cell).
pub fn pad_cell(seed: &[u8; 32], layer: u32, oracle: u32, cell: u64) -> u64 {
    let h = blake3::keyed_hash(seed, &pad_label(layer, oracle, cell));
    let p = super::gl::P as u128;
    h.as_bytes().chunks_exact(8).rev().fold(0u128, |acc, c| {
        let limb = u64::from_le_bytes(c.try_into().expect("8 bytes")) as u128;
        ((acc << 64) | limb) % p
    }) as u64
}

/// The key material of a leaf: `u32 tree_domain || u64 len || salt || body`.
pub fn leaf_bytes(tree_domain: u32, salt: Option<&[u8; 32]>, body: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(12 + 32 + body.len());
    v.extend_from_slice(&tree_domain.to_le_bytes());
    v.extend_from_slice(&(body.len() as u64).to_le_bytes());
    if let Some(s) = salt {
        v.extend_from_slice(s);
    }
    v.extend_from_slice(body);
    v
}

pub fn leaf_digest(tree_domain: u32, salt: Option<&[u8; 32]>, body: &[u8]) -> Digest {
    blake3::derive_key(CTX_LEAF, &leaf_bytes(tree_domain, salt, body))
}

pub fn node(l: &Digest, r: &Digest) -> Digest {
    let mut km = [0u8; 64];
    km[..32].copy_from_slice(l);
    km[32..].copy_from_slice(r);
    blake3::derive_key(CTX_NODE, &km)
}

/// A complete binary tree over `2^depth` leaf digests. `levels[0]` = leaves.
#[derive(Clone, Debug)]
pub struct Tree {
    pub depth: u32,
    pub levels: Vec<Vec<Digest>>,
}

impl Tree {
    pub fn build(leaves: Vec<Digest>) -> Tree {
        assert!(leaves.len().is_power_of_two(), "leaf count {} is not 2^d", leaves.len());
        let depth = leaves.len().trailing_zeros();
        let mut levels = vec![leaves];
        while levels.last().map_or(0, |l| l.len()) > 1 {
            let up: Vec<Digest> = levels
                .last()
                .expect("a level")
                .chunks_exact(2)
                .map(|c| node(&c[0], &c[1]))
                .collect();
            levels.push(up);
        }
        Tree { depth, levels }
    }

    pub fn root(&self) -> Digest {
        self.levels[self.depth as usize][0]
    }

    /// `depth` siblings of leaf `q`, bottom-up.
    pub fn path(&self, q: u64) -> Vec<Digest> {
        let mut out = Vec::with_capacity(self.depth as usize);
        let mut i = q as usize;
        for lvl in 0..self.depth as usize {
            out.push(self.levels[lvl][i ^ 1]);
            i >>= 1;
        }
        out
    }
}

/// `true` iff `path` has exactly `depth` siblings, `q < 2^depth`, and the
/// recomputed root equals `root`.
pub fn verify_path(root: &Digest, depth: u32, q: u64, leaf: &Digest, path: &[Digest]) -> bool {
    if path.len() != depth as usize || depth >= 64 || q >> depth != 0 {
        return false;
    }
    let mut h = *leaf;
    let mut i = q;
    for s in path {
        h = if i & 1 == 0 { node(&h, s) } else { node(s, &h) };
        i >>= 1;
    }
    &h == root
}

/// Count of sibling digests a pruned multiproof sends for the sorted unique
/// leaf set `qs` of a depth-`depth` tree: siblings that are neither opened
/// nor derivable from opened leaves.
pub fn multiproof_siblings(depth: u32, qs: &[u64]) -> usize {
    let mut cur: Vec<u64> = qs.to_vec();
    cur.dedup();
    let mut sent = 0usize;
    for _ in 0..depth {
        let mut next = Vec::with_capacity(cur.len());
        let mut k = 0;
        while k < cur.len() {
            let q = cur[k];
            if k + 1 < cur.len() && cur[k + 1] == q ^ 1 {
                k += 2;
            } else {
                sent += 1;
                k += 1;
            }
            next.push(q >> 1);
        }
        next.dedup();
        cur = next;
    }
    sent
}
