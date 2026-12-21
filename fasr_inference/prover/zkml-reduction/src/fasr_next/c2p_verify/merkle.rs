//! Salted column leaves and fixed-depth BLAKE3 paths (spec 2.2, 10.6).

use std::sync::OnceLock;

pub const CTX_LEAF: &str = "fasr-zkml 2026-11-06 spec-v1 merkle leaf";
pub const CTX_NODE: &str = "fasr-zkml 2026-11-06 spec-v1 merkle node";

fn leaf_hasher() -> &'static blake3::Hasher {
    static H: OnceLock<blake3::Hasher> = OnceLock::new();
    H.get_or_init(|| blake3::Hasher::new_derive_key(CTX_LEAF))
}

fn node_hasher() -> &'static blake3::Hasher {
    static H: OnceLock<blake3::Hasher> = OnceLock::new();
    H.get_or_init(|| blake3::Hasher::new_derive_key(CTX_NODE))
}

/// `derive_key(leaf, u32 tree_domain || u64 len(body) || [salt] || body)`.
pub fn leaf_digest(tree_domain: u32, salt: Option<&[u8]>, body: &[u8]) -> [u8; 32] {
    let mut h = leaf_hasher().clone();
    h.update(&tree_domain.to_le_bytes());
    h.update(&(body.len() as u64).to_le_bytes());
    if let Some(s) = salt {
        h.update(s);
    }
    h.update(body);
    *h.finalize().as_bytes()
}

/// `derive_key(node, left || right)`.
pub fn node_digest(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = node_hasher().clone();
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

/// Rebuild the root from leaf `q` and its siblings (bottom-up); the path must
/// have exactly `depth` siblings and `q < 2^depth`.
pub fn path_ok(leaf: [u8; 32], q: u64, depth: u32, siblings: &[u8], root: &[u8; 32]) -> bool {
    if depth > 32 || siblings.len() != 32 * depth as usize || q >> depth != 0 {
        return false;
    }
    let mut cur = leaf;
    let mut idx = q;
    for s in siblings.chunks_exact(32) {
        let s: &[u8; 32] = s.try_into().expect("32-byte chunk");
        cur = if idx & 1 == 0 { node_digest(&cur, s) } else { node_digest(s, &cur) };
        idx >>= 1;
    }
    &cur == root
}
