pub use zkml_reduction::{
    bf16, dyadic, fixed, fp16, fp32, fp8, goldilocks, profile, registry, reveal_record,
    transcript, wide,
};

// The mu0 mutant switch is a test hook: refused outside the test build.
#[cfg(all(feature = "msc_test_hooks", not(test)))]
compile_error!("msc_test_hooks is test-only: the unmasked-claim copy switch never ships");

// The 1:1 twins and their device tests take GF(p^2) operands.
#[cfg(all(feature = "field_k3", any(feature = "cuda", feature = "gk_test")))]
compile_error!("field_k3 builds with cuda_kernels only: ICICLE and the gk_test twins are GF(p^2)");

pub mod attention;
pub mod backend;
pub mod cast;

pub mod cast_census;

pub mod committed_cast;

pub mod committed_cast_lean;
pub mod committed_requant;
pub mod committed_wide_exp;

pub use zkml_reduction::field_bound;

pub mod gpu_dispatch;
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub mod gpu_ntt;
/// Parts 9 & 11 masked RTIE fraction-tree GPU prover at exact `0xF6` (DEC-62 constant-flow).
#[cfg(feature = "cuda_kernels")]
pub mod gpu_ft_rtie;
/// T39b reusable GPU masked LogUp* tile sources (`RangeWit`, `RangeTab`, `CodeWit`, `YTab`)
/// and `RLD18` chunked batched masked body driver (0 `.cu` edits).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", any(test, feature = "skel")))]
pub mod gpu_ls_masked;
/// The C2' commit and opening on the GPU (cuda/c2p), byte-equal to the CPU
/// reference; the Fiat-Shamir chain stays on the host.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub mod c2p_gpu;

#[cfg(feature = "cuda_kernels")]
pub mod den_slots;
/// R-WRANGE constant-flow GPU twin (`cuda/reg/wrange.cu`, `DEC-62`), matching
/// `zkml_verifier::registration_v4::wrange` over Goldilocks `GF(p^3)`.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
pub mod gpu_wrange;
pub mod gpu_rowstream;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))] pub mod gpu_ew_norm;
#[cfg(all(test, feature = "cuda_kernels", feature = "field_k3"))]
extern crate self as zkml_proto;

/// CC-54 P1 descale constant-flow GPU twin (cuda/p1/descale.cu), statement 0xF6.
#[cfg(feature = "cuda_kernels")]
pub mod gpu_p1_descale;

pub mod nvcc_arch;

pub mod nvtx;
// NOT feature-gated on purpose: `gpu_ntt` above vanishes on the default build and
// takes its tests with it, so the CPU reference models of the CUDA kernels (and
// their GPU-free gates) live here where `cargo test --lib` always runs them.
pub mod gpu_ref_models;
pub mod gpu_pipeline;
/// The 1:1 GPU port: twins behind one flag per module, off by default.
pub mod gpu1to1;

pub mod grad_trace;
/// **THE GPU-RESIDENT PROVER**: `resident::{spine, attn, mlp, model, head, …}`.
/// See the module doc for the grouping and the import convention.
pub mod resident;
pub mod commitment_link;
pub mod hash_pcs;
pub mod hide_seed;
#[cfg(feature = "leak_gate_seed")]
pub mod leak_gate_seed;
/// Goldilocks / GF(p²) on canonical `u64` limbs: the prover-side alternative
/// to arkworks' Montgomery backend. Used by [`logup_ftree`]'s `Spec` arm;
/// nothing on a default path touches it.
pub mod spec_gl;
pub mod logup;

pub mod logup_ftree;
pub mod logup_committed;
pub mod logup_float_cast;
/// **THE STARK BET**: `stark::{attn, mlp, model, train, …}`, `base` + `ext` per op.
pub mod stark;
pub mod hadamard;
pub mod lookup;
pub mod matmul;
pub mod mixed;
pub mod ozaki_int8;
// GF(p^2)-split GEMV reference with no caller; left out of a field_k3 build.
#[cfg(not(feature = "field_k3"))]
pub mod ozaki_field;
pub mod ozaki_float;
pub mod ozaki_grad;
pub mod pcs;
pub mod scale;

pub mod shard_bind;
#[cfg(feature = "skel")]
pub mod skel;
pub mod seed_exit;
pub mod v4_route;

pub mod train_run;

pub mod run_artefact;
pub mod reduce;

/// Test values in `goldilocks::Ext` that keep the k = 2 values and draw order.
#[cfg(test)]
pub(crate) mod test_ext {
    use crate::goldilocks::{ext_from_coords, Ext, Goldilocks};
    /// `c0 + c1 X`; a field_k3 build adds the fixed term `91 X^2`.
    pub(crate) fn ext(c0: Goldilocks, c1: Goldilocks) -> Ext {
        ext_from_coords(core::array::from_fn(|i| [c0, c1, Goldilocks::from(91u64)][i]))
    }
    /// Each coordinate from `f`, in order: c0, c1, then c2 at k = 3.
    pub(crate) fn ext_draw(mut f: impl FnMut() -> Goldilocks) -> Ext {
        ext_from_coords(core::array::from_fn(|_| f()))
    }
}
pub mod rowscale_certify;
pub mod runtime;

pub mod no_core;
pub mod rope;

pub mod toy_model;
/// `ZKML_V13_CENSUS=1`: read-only maxima for the spec v1.3 bounds.
pub mod v13_census;
pub mod stmt_v13;
pub mod expect_v14;

pub mod proof_wire;
pub mod train_boundary;
pub mod train_wire;
pub mod verifier_boundary;
pub mod sumcheck;
pub mod sumcheck_ext;
pub mod transpose;
pub mod wide_exp;
pub mod witness_ingest;
