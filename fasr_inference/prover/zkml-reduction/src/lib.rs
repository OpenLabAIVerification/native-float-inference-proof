pub mod bf16;
pub mod cast;
pub mod cast_exact_ref;
pub mod class_a_v6;
pub mod committed_cast_lean;
pub mod committed_cast_logup;
pub mod committed_requant;
pub mod committed_requant_skeleton;
pub mod committed_logit_row;
pub mod committed_wide_exp;
pub mod committed_rowscale;
pub mod den_stack;
pub mod drmsnorm;
pub mod dyadic;
pub mod embed_scatter;

pub mod fasr_next;
pub mod field_bound;
pub mod fixed;
pub mod fp16;
pub mod fp32;
pub mod fp8;
pub mod goldilocks;
pub mod simd_dot;
pub mod hadamard;
pub mod commitment_link;
pub mod hash_pcs;
pub mod logup_ftree_verify;
pub mod lookup;
pub mod matmul;
pub mod pcs;
pub mod privacy_profile;
pub mod profile;
pub mod proof_wire;
pub mod registry;
/// **THE AUDITOR'S RESIDENT HALVES**: same paths as `zkml_proto::resident`.
pub mod resident;
pub mod reveal_record;
pub mod rope;
pub mod rowscale_certify;
pub mod runtime;
pub mod rsqrt;
pub mod scale;
pub mod skel;
pub mod sumcheck_form_b;
pub mod stmt_v13;

/// **THE AUDITOR'S STARK-BET HALVES**: same paths as `zkml_proto::stark`.
pub mod stark;
pub mod sumcheck;
pub mod sumcheck_ext;
/// **THE SCAN SUBSTRATE AND THE BOUNDARY GATES.** Test-only: `zkml-proto`'s
/// `[dev-dependencies]` turns `test-support` on, so the prover's censuses share
/// this one manifest-derived enumeration of the workspace instead of keeping a
/// second, drifting copy of it. See the module docs for the defect class.
#[cfg(any(test, feature = "test-support"))]
pub mod tcb_scan;
#[cfg(feature = "fs_trace")]
pub mod fs_trace;
/// CC-14 A14 order trace (tags only, test builds; no byte moves).
#[cfg(feature = "test-support")]
pub mod a14_trace;

pub mod transcript;
pub mod verifier_boundary;
pub mod wipe;
pub mod wide_exp;
pub mod wide;
