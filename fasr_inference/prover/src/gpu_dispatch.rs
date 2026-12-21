use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock};

pub use crate::nvcc_arch::ArchVerdict;

// ---------------------------------------------------------------------------
// WHAT A DISPATCH SITE IS: the static table
// ---------------------------------------------------------------------------

/// Does an in-tree device kernel compute this site's work, and if not, why not?
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    /// Yes. The `&str` names the entry point, so the claim is checkable.
    InTree(&'static str),

    None(&'static str),
}

/// When the site's device arm can fire at all.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gating {
    /// The device arm is tried on every call, in every mode.
    Always,
    /// The device arm sits behind a MODE predicate that is off in a default
    /// sound run. Named so `ZKML_REQUIRE_RESIDENCY` can say WHY a site could not
    /// honour it instead of aborting a legitimate run.
    Mode(&'static str),
}

/// May the party that pays this cost route it to the kernel?
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Policy {
    /// Yes: the prover owns this call site.
    Prover,

    AuditorBarred(&'static str),
    /// The kernel exists and this particular call site does not route to it.
    /// In-principle only, and a WIRING gap: cheap to close, so worth naming
    /// separately from a policy bar that never will be.
    NotWired(&'static str),
}

/// One dispatch site: a profile key, and everything the apportionment needs to
/// classify the seconds accrued under it.
#[derive(Clone, Copy, Debug)]
pub struct Site {
    /// The census key AND the [`crate::profile`] key whose seconds this site
    /// accounts for. **These must be the same string.** A site named
    /// `commit.encode` against a scope keyed `commit.cpu.encode` records visits
    /// and contributes zero seconds: invisible, and exactly the failure the
    /// `commit.*` family had.
    pub key: &'static str,
    /// The `profile::TRAIN_LEAF_PREFIXES` LEAF this key is part of. Equal to
    /// `key` when the site covers the whole leaf; a `sub.`-prefixed `key` with a
    /// different `leaf` covers PART of it, and only that part is credited to A.
    pub leaf: &'static str,
    pub kernel: Kernel,
    pub gating: Gating,
    pub policy: Policy,
}

impl Site {
    /// Does a device kernel exist for this work at all?
    pub fn eligible_in_principle(&self) -> bool {
        matches!(self.kernel, Kernel::InTree(_))
    }
    /// …and is the party that pays for it allowed to use it?
    pub fn eligible_under_policy(&self) -> bool {
        self.eligible_in_principle() && self.policy == Policy::Prover
    }
    /// Can this site be held to `ZKML_REQUIRE_RESIDENCY=1`?
    pub fn honours_require_residency(&self) -> bool {
        self.eligible_in_principle() && self.gating == Gating::Always
    }
    /// One line saying why it cannot, when it cannot.
    pub fn cannot_honour_reason(&self) -> Option<&'static str> {
        match (self.kernel, self.gating) {
            (Kernel::None(why), _) => Some(why),
            (_, Gating::Mode(m)) => Some(m),
            _ => None,
        }
    }
}

const fn s(
    key: &'static str,
    leaf: &'static str,
    kernel: Kernel,
    gating: Gating,
    policy: Policy,
) -> Site {
    Site { key, leaf, kernel, gating, policy }
}

pub const SITES: &[Site] = &[
    // -- the 23 resident ops (src/gpu_pipeline.rs) --------------------------
    s("res.restrict", "res.restrict", Kernel::InTree("gpu_ntt::restrict_resident_dev_single (cuda/gl2_restrict.cu)"), Gating::Always, Policy::Prover),
    s("res.eq", "res.eq", Kernel::InTree("gpu_ntt::eq_weights_ext_gpu (cuda/gl2_ext_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.lift", "res.lift", Kernel::InTree("gpu_ntt::lift_base_to_ext_gpu (cuda/gl2_ext_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.rlc", "res.rlc", Kernel::InTree("gpu_ntt::rlc_ext_gpu (cuda/gl2_ext_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.witness_gemm", "res.witness_gemm", Kernel::InTree("gpu_ntt::ozaki_gemm_recombine_resident_dev (cuda/ozaki_*.cu)"), Gating::Always, Policy::Prover),

    s("sub.ozaki.limb_gemm", "res.witness_gemm", Kernel::InTree("gpu_ntt::ozaki_int8_gemm_batched (cuda/ozaki_int8_gemm.cu — needs ZKML_CUDA_ARCH=sm_XX, `all-major` CANNOT compile its WMMA)"), Gating::Always, Policy::Prover),
    s("res.sumcheck", "res.sumcheck", Kernel::InTree("gpu_ntt::sumcheck_resident_dev (cuda/gl2_sumcheck.cu)"), Gating::Always, Policy::Prover),
    s("res.sumcheck_masked", "res.sumcheck_masked", Kernel::InTree("gpu_ntt::sumcheck_resident_dev_masked (cuda/gl2_sumcheck.cu)"), Gating::Mode("private-weights at statement version 4 (MSC form D)"), Policy::Prover),
    s("res.sumcheck3_masked", "res.sumcheck3_masked", Kernel::InTree("gpu_ntt::sumcheck3_resident_dev_masked_d (cuda/gl2_sumcheck3.cu)"), Gating::Mode("private-weights at statement version 4 (MSC form D, 3 operand round, Sc3Open)"), Policy::Prover),
    // NOT eligible, and this is a CORRECTION: the site was in the A-set purely
    // because it is a `Probe`, and its own doc says there is deliberately no
    // device arm.
    s("res.sumcheck_batch", "res.sumcheck_batch", Kernel::None(
        "Host path for the small per-claim sumcheck batches.",
    ), Gating::Always, Policy::Prover),
    s("res.sumcheck3", "res.sumcheck3", Kernel::InTree("gpu_ntt::sumcheck3_resident_dev (cuda/gl2_sumcheck3.cu)"), Gating::Always, Policy::Prover),

    s("res.product_sum", "res.product_sum", Kernel::InTree("gpu_ntt::product_sum_ext_gpu (cuda/gl2_ext_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.hadamard", "res.hadamard", Kernel::InTree("gpu_ntt::resident_hadamard_dev (cuda/resident_field_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.dmul", "res.dmul", Kernel::InTree("gpu_ntt::resident_dmul_dev (cuda/resident_mlp_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.gather", "res.gather", Kernel::InTree("gpu_ntt::resident_gather_dev (cuda/resident_mlp_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.rmsnorm", "res.rmsnorm", Kernel::InTree("gpu_ntt::resident_rmsnorm_dev (cuda/resident_mlp_ops.cu)"), Gating::Always, Policy::Prover),
    s("res.drmsnorm", "res.drmsnorm", Kernel::InTree("gpu_ntt::resident_drmsnorm_dev (cuda/resident_mlp_ops.cu)"), Gating::Always, Policy::Prover),

    s("res.cast", "res.cast", Kernel::InTree("gpu_ntt::cast_quantize_gpu + GpuMatrix::register (cuda/cast_quantize.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    s("res.transpose", "res.transpose", Kernel::InTree("gpu_ntt::resident_transpose_dev (cuda/resident_field_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    s("res.sgd", "res.sgd", Kernel::InTree("gpu_ntt::resident_sgd_dev (cuda/resident_field_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    s("res.add", "res.add", Kernel::InTree("gpu_ntt::resident_add_dev (cuda/resident_field_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    s("res.affine", "res.affine", Kernel::InTree("gpu_ntt::resident_gl_affine_dev (cuda/resident_attn_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),
    s("res.rowdot", "res.rowdot", Kernel::InTree("gpu_ntt::resident_gl_rowdot_dev (cuda/resident_attn_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),

    s("res.rowsum", "res.rowsum", Kernel::InTree("gpu_ntt::resident_softmax_rowsum_dev (cuda/resident_attn_ops.cu)"), Gating::Mode("skip_witness_oracle: ZKML_TIMING_ONLY or ZKML_LAZY_MIRROR"), Policy::Prover),

    s("res.rope", "res.rope", Kernel::InTree("gpu_ntt::rope_apply_gpu (cuda/rope_apply.cu)"), Gating::Mode("timing_only ONLY (placeholder-fed: ZKML_TIMING_ONLY)"), Policy::Prover),
    s("res.wide_exp", "res.wide_exp", Kernel::InTree("gpu_ntt::wide_exp_fixed_gpu (cuda/wide_exp.cu)"), Gating::Mode("timing_only ONLY (placeholder-fed: ZKML_TIMING_ONLY)"), Policy::Prover),
    s("res.requant", "res.requant", Kernel::InTree("gpu_ntt::softmax_requant_gpu (cuda/resident_attn_ops.cu)"), Gating::Mode("timing_only ONLY (placeholder-fed: ZKML_TIMING_ONLY)"), Policy::Prover),

    s("sub.wexp.eval", "arg.wide_exp", Kernel::InTree("gpu_ntt::eval_base_at_ext_multi_gpu (cuda/gl2_restrict.cu), via sumcheck_ext::eval_base_at_ext_multi"), Gating::Mode("n_vars >= GPU_MIN_VARS = 20 (2^22 at seq 2048, 2^24 at the seq-4096 reference)"), Policy::Prover),

    s("sub.wexp.eval.gpu", "arg.wide_exp", Kernel::InTree("gpu_ntt::eval_base_at_ext_multi_gpu (cuda/gl2_restrict.cu), via sumcheck_ext::eval_base_at_ext_multi"), Gating::Mode("the ELECTED device arm: cuda build AND n_vars >= GPU_MIN_VARS = 20"), Policy::Prover),
    // Stacked zero-check rounds 1..; cast and requant tails share the key.
    s("sub.zc.tail.gpu", "arg.wide_exp", Kernel::InTree("gpu_ntt::prove3_ext_gpu (cuda/gl2_sumcheck3.cu), via sumcheck_ext::prove3_ext_stacked"), Gating::Mode("ZKML_GPU_ZC_TAIL and folded length >= ZKML_GPU_ZC_TAIL_MIN (default 2^20)"), Policy::Prover),

    s("commit.cpu.encode", "commit.cpu.encode", Kernel::InTree("gpu_ntt::ligero_commit / ntt_batch_u64 (cuda/goldilocks_ntt.cu)"), Gating::Always, Policy::Prover),
    s("sub.commit.cpu.leafhash", "commit.cpu.tree", Kernel::InTree("zkml_ligero_commit's column hash (cuda/keccak_merkle.cu), returned as `leaves`"), Gating::Always, Policy::Prover),
    // The MERKLE FOLD above the leaves is host in BOTH paths: `finish_commit_gpu`
    // calls the same `build_tree`. Not a site; it stays in C, which is the
    // finding: `commit.cpu.tree` is not wholly eligible.
    s("sub.commit.shadow.cast_values", "hst.master_shadow", Kernel::InTree("cast::gpu_quantize_to_dyadic -> gpu_ntt::cast_quantize_gpu (cuda/cast_quantize.cu)"), Gating::Mode("ZKML_GPU_RESIDENT (sumcheck_ext::resident_enabled)"), Policy::Prover),
    s("open.v", "open.v", Kernel::InTree("LigeroProverState::gpu_msg.restrict -> cuda/gl2_restrict.cu (the `open.v.gpu` arm)"), Gating::Always, Policy::Prover),

    s("commit.gpu.encode", "commit.gpu.encode", Kernel::InTree("gpu_ntt::ligero_commit / ntt_batch_u64 (cuda/goldilocks_ntt.cu)"), Gating::Always, Policy::Prover),
    s("commit.pad", "commit.pad", Kernel::None(
        "host staging: `fill_padded` writes the zero-padded canonical-u64 rows that \
         `ligero_commit` takes by HOST pointer. A redesign removes this by keeping the \
         message resident; it does not accelerate it.",
    ), Gating::Always, Policy::Prover),
    s("commit.finish", "commit.finish", Kernel::None(
        "`finish_commit_gpu` is the host tail in BOTH arms: `colmajor_par` + `build_tree`, \
         plus the column hash itself in the BATCHED arm (`leaves: None`).",
    ), Gating::Always, Policy::Prover),
    s("open.v.gpu", "open.v.gpu", Kernel::InTree("LigeroProverState::gpu_msg.restrict (cuda/gl2_restrict.cu)"), Gating::Always, Policy::Prover),

    s("arg.ftree.gkr", "arg.ftree.gkr", Kernel::InTree("gpu_ntt::ftree_layer_sumcheck_gpu (two lock-step cuda/gl2_sumcheck3.cu contexts)"), Gating::Mode("ZKML_FTREE_GPU=1 (default OFF) AND layer width >= logup_ftree::FTREE_GPU_MIN_WIDTH = 2^13"), Policy::Prover),

    s("arg.ftree.fused", "arg.ftree.fused", Kernel::InTree("gpu_ntt::FtLayerDev (cuda/gl2_ftree_layer.cu, one fused context)"), Gating::Mode("ZKML_FTREE_GPU=4 (default OFF) AND layer width >= logup_ftree::FTREE_GPU_MIN_WIDTH = 2^13"), Policy::Prover),

    // -- THE PROVER-SIDE CAST (src/cast.rs) ---------------------------------
    s("cast.absorb", "cast.absorb", Kernel::InTree("gpu_ntt::sha256_chunk_digests_pooled / reveal_digests_resident_cached (cuda/sha256_batched.cu)"), Gating::Mode("ZKML_GPU_REVEAL / ZKML_GPU_RESIDENT"), Policy::Prover),
    s("cast.evals", "cast.evals", Kernel::InTree("gpu_ntt::eval_base_at_ext_multi_gpu / eval_base_at_ext_multi_resident (cuda/gl2_restrict.cu)"), Gating::Always, Policy::NotWired(
        "`prove_chained_multi_ext` evaluates PER SLICE through the scalar \
         `eval_base_at_ext`, which has no dispatch; only the single-point \
         `prove_chained_ext` arm reaches `eval_base_at_ext_multi`. A wiring gap, \
         not an absent kernel.",
    )),

    s("sub.vfy.tie.absorb", "vfy.master_tie", Kernel::InTree("gpu_ntt::sha256_chunk_digests_pooled (cuda/sha256_batched.cu) — what the PROVER runs on these exact bytes"), Gating::Always, Policy::AuditorBarred(
        "The verifier uses absorb_revealed_cpu, with no GPU driver dependency.",
    )),
    s("sub.vfy.tie.eval_out", "vfy.master_tie", Kernel::InTree("gpu_ntt::eval_base_at_ext_multi_gpu (cuda/gl2_restrict.cu)"), Gating::Always, Policy::AuditorBarred(
        "the auditor's `zkml_reduction::sumcheck_ext::eval_base_at_ext` is the reference and \
         has no `gpu_ntt` edge by construction",
    )),
    s("sub.vfy.tie.eval_wide", "vfy.master_tie", Kernel::InTree("gpu_ntt::eval_base_at_ext_multi_gpu (cuda/gl2_restrict.cu)"), Gating::Always, Policy::AuditorBarred(
        "the auditor's `zkml_reduction::sumcheck_ext::eval_base_at_ext` is the reference and \
         has no `gpu_ntt` edge by construction",
    )),

    s("hst.fp8_frac", "hst.fp8_frac", Kernel::None(
        "The FP8 reduction scans codes held on the host, not the scaled device image.",
    ), Gating::Always, Policy::Prover),
    // -- the 1:1 GPU port: one site per twin key. Mode-gated: a twin runs only
    // with its module flag (or ZKML_1TO1_ALL) on, so `ZKML_REQUIRE_RESIDENCY=1`
    // cannot hold them in a default run. A gate holds them by name
    // (`ZKML_REQUIRE_RESIDENCY=<site>,..`).
    s("sub.1to1.k2.materialize", "res.materialize", Kernel::InTree("gpu1to1::k2::hook_materialize (H34) (cuda/1to1/k2_*.cu)"), Gating::Mode("ZKML_1TO1_K2 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k2.materialize_ext", "res.materialize_ext", Kernel::InTree("gpu1to1::k2::hook_materialize_ext (cuda/1to1/k2_*.cu)"), Gating::Mode("ZKML_1TO1_K2 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k2.adopt", "res.adopt", Kernel::InTree("gpu1to1::k2::hook_adopt (H35) (cuda/1to1/k2_*.cu)"), Gating::Mode("ZKML_1TO1_K2 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k2.slab", "commit.gpu.encode", Kernel::InTree("gpu1to1::k5::commit_slab, the R-12 (g) commit region (cuda/1to1/k2_*.cu)"), Gating::Mode("ZKML_1TO1_SLAB (unset follows ZKML_1TO1_K2)"), Policy::Prover),
    s("sub.1to1.k3.sc2", "res.sumcheck", Kernel::InTree("gpu1to1::k3::prove2 (H1, H2) (cuda/1to1/k3_*.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k3.sc3", "res.sumcheck3", Kernel::InTree("gpu1to1::k3::prove3, prove3_tail, prove3_stacked (cuda/1to1/k3_*.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k3.zc_tail", "arg.wide_exp", Kernel::InTree("gpu1to1::k3::hook_zc_tail (H3) (cuda/1to1/k3_*.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k3.batch", "res.sumcheck_batch", Kernel::InTree("gpu1to1::k3::hook_batch (prove_batch_instances_ext) (cuda/1to1/k3_batch.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k3.res2", "res.sumcheck", Kernel::InTree("gpu1to1::k3::hook_sumcheck_resident (cuda/1to1/k3_*.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k3.res3", "res.sumcheck3", Kernel::InTree("gpu1to1::k3::hook_sumcheck3_resident (cuda/1to1/k3_*.cu)"), Gating::Mode("ZKML_1TO1_K3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k4.build", "arg.ftree.build", Kernel::InTree("gpu1to1::k4::hook_build (H4) (cuda/1to1/k4_*.cu)"), Gating::Mode("ZKML_1TO1_K4 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a3.side", "arg.ftree.gkr", Kernel::InTree("gpu1to1::a3::hook_side_at, hook_side_folded (H5, H6) (cuda/1to1/a3_*.cu)"), Gating::Mode("ZKML_1TO1_A3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a3.virtual", "arg.ftree.gkr", Kernel::InTree("gpu1to1::a3::hook_gkr_pair (H6b) (cuda/1to1/a3_*.cu)"), Gating::Mode("ZKML_1TO1_A3 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k5.commit", "commit.gpu.encode", Kernel::InTree("gpu1to1::k5::hook_commit (H8, H10) (cuda/1to1/k5_*.cu)"), Gating::Mode("ZKML_1TO1_K5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k5.commit_many", "commit.gpu.encode", Kernel::InTree("gpu1to1::k5::hook_commit_many (H9) (cuda/1to1/k5_*.cu)"), Gating::Mode("ZKML_1TO1_K5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k5.open_v", "open.v", Kernel::InTree("gpu1to1::k5::hook_open_v (H11) (cuda/1to1/k5_*.cu)"), Gating::Mode("ZKML_1TO1_K5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.k5.open_v_host", "open.v", Kernel::InTree("gpu1to1::k5::hook_open_v_host (H11b) (cuda/1to1/k5_*.cu)"), Gating::Mode("ZKML_1TO1_K5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1a.witness", "arg.wide_exp", Kernel::InTree("gpu1to1::a1a::hook_build_witness (H16) (cuda/1to1/a1a_*.cu)"), Gating::Mode("ZKML_1TO1_A1A or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1b.columns", "arg.wide_exp", Kernel::InTree("gpu1to1::a1b::hook_col_message, hook_sm_message (H17) (cuda/1to1/a1b_*.cu)"), Gating::Mode("ZKML_1TO1_A1B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1b.mult", "arg.wide_exp", Kernel::InTree("gpu1to1::a1b::hook_mult_agg (H18) (cuda/1to1/a1b_*.cu)"), Gating::Mode("ZKML_1TO1_A1B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1b.resolve", "arg.wide_exp", Kernel::InTree("gpu1to1::a1b::hook_resolve (H19) (cuda/1to1/a1b_*.cu)"), Gating::Mode("ZKML_1TO1_A1B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1b.deltas", "arg.wide_exp", Kernel::InTree("gpu1to1::a1b_deltas::hook_block_witness (H36) (cuda/1to1/a1b_deltas.cu)"), Gating::Mode("ZKML_1TO1_A1B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1c.commit", "arg.wide_exp", Kernel::InTree("gpu1to1::a1c::hook_data_commit_fused, hook_data_commit_cols (H20) (cuda/1to1/a1c_*.cu)"), Gating::Mode("ZKML_1TO1_A1C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a1c.zc0", "arg.wide_exp", Kernel::InTree("gpu1to1::a1c::hook_zerocheck (H21) (cuda/1to1/a1c_*.cu)"), Gating::Mode("ZKML_1TO1_A1C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2a.witness", "arg.ccast_lean", Kernel::InTree("gpu1to1::a2a::hook_witness (H22, 8 slots) (cuda/1to1/a2a_*.cu)"), Gating::Mode("ZKML_1TO1_A2A or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2a.zc0", "arg.ccast_lean", Kernel::InTree("gpu1to1::a2a::hook_zerocheck (H23, 8 slots) (cuda/1to1/a2a_*.cu)"), Gating::Mode("ZKML_1TO1_A2A or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2a.cast_blocked", "res.cast", Kernel::InTree("gpu1to1::a2a::hook_cast_blocked (H38) (cuda/1to1/a2a_castblk.cu)"), Gating::Mode("ZKML_1TO1_A2A or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2b.witness", "arg.ccast_lean", Kernel::InTree("gpu1to1::a2b::hook_witness (H22, 16 slots) (cuda/1to1/a2b_*.cu)"), Gating::Mode("ZKML_1TO1_A2B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2b.zc0", "arg.ccast_lean", Kernel::InTree("gpu1to1::a2b::hook_zerocheck (H23, 16 slots) (cuda/1to1/a2b_*.cu)"), Gating::Mode("ZKML_1TO1_A2B or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2c.wvals", "arg.ccast_lean", Kernel::InTree("gpu1to1::a2c::hook_wvals (H24) (cuda/1to1/a2c_*.cu)"), Gating::Mode("ZKML_1TO1_A2C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2c.mult", "arg.ftree.mult", Kernel::InTree("gpu1to1::a2c::hook_multiplicities_ext (H7) (cuda/1to1/a2c_*.cu)"), Gating::Mode("ZKML_1TO1_A2C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2c.logup", "res.sumcheck", Kernel::InTree("gpu1to1::a2c::hook_logup_ext (H37) (cuda/1to1/a2c_*.cu)"), Gating::Mode("ZKML_1TO1_A2C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a2c.anchor", "commit.cpu.encode", Kernel::InTree("gpu1to1::a2c::hook_anchor_commit (H37b) (cuda/1to1/k5_*.cu)"), Gating::Mode("ZKML_1TO1_A2C or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a4.witness", "arg.requant", Kernel::InTree("gpu1to1::a4::hook_witness (H25) (cuda/1to1/a4_*.cu)"), Gating::Mode("ZKML_1TO1_A4 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a4.lookup", "arg.requant", Kernel::InTree("gpu1to1::a4::hook_lookup_witness (H26) (cuda/1to1/a4_*.cu)"), Gating::Mode("ZKML_1TO1_A4 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a4.zc0", "arg.requant", Kernel::InTree("gpu1to1::a4::hook_zerocheck (H27) (cuda/1to1/a4_*.cu)"), Gating::Mode("ZKML_1TO1_A4 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a4.coleval", "arg.requant", Kernel::InTree("gpu1to1::a4::hook_col_eval (HA4c, one column) (K3 mle_base)"), Gating::Mode("ZKML_1TO1_A4 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a5.batch", "res.sumcheck", Kernel::InTree("gpu1to1::a5::hook_batch_claims (H28) (cuda/1to1/a5_*.cu)"), Gating::Mode("ZKML_1TO1_A5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a5.slots", "res.sumcheck", Kernel::InTree("gpu1to1::a5::hook_batch_slots (H29) (cuda/1to1/a5_*.cu)"), Gating::Mode("ZKML_1TO1_A5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a5.dispatch", "res.sumcheck", Kernel::InTree("gpu1to1::a5::hook_batch_slots_collapsed (H29b) (cuda/1to1/a5_*.cu)"), Gating::Mode("ZKML_1TO1_A5 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a6.matmul", "res.sumcheck", Kernel::InTree("gpu1to1::a6::hook_matmul_reduce_top, hook_matmul_reduce_bt (H30) (cuda/1to1/a6_*.cu)"), Gating::Mode("ZKML_1TO1_A6 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a6.norm", "res.sumcheck", Kernel::InTree("gpu1to1::a6::hook_rowscale (H31p) (cuda/1to1/a6_*.cu)"), Gating::Mode("ZKML_1TO1_A6 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a6.rope", "arg.rope", Kernel::InTree("gpu1to1::a6::hook_gen_rope (H32) (cuda/1to1/a6_*.cu)"), Gating::Mode("ZKML_1TO1_A6 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a7.padcomb", "open.pad", Kernel::InTree("gpu1to1::a7::hook_pad_combine (H13) (cuda/1to1/a7_*.cu)"), Gating::Mode("ZKML_1TO1_A7 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a7.mask", "open.mask", Kernel::InTree("gpu1to1::a7::hook_mask_encode (H14) (cuda/1to1/a7_*.cu)"), Gating::Mode("ZKML_1TO1_A7 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a7.causal", "arg.mask_eval", Kernel::InTree("gpu1to1::a7::hook_causal_mask (H15) (cuda/1to1/a7_*.cu)"), Gating::Mode("ZKML_1TO1_A7 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.wide_exp", "res.wide_exp", Kernel::InTree("gpu1to1::a8::hook_wide_exp (H33) (cuda/1to1/a8_*.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.rope", "res.rope", Kernel::InTree("gpu1to1::a8::hook_rope (H33) (cuda/1to1/a8_*.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.cast", "res.cast", Kernel::InTree("gpu1to1::a8::hook_cast (H33) (cuda/1to1/a8_*.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.tie", "res.restrict", Kernel::InTree("gpu1to1::a8::hook_tie, head.sound.tie (k3::eq, k3::restrict)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.opedge", "res.cast", Kernel::InTree("gpu1to1::a8::hook_opedge, wit.opedge.rowl1 (cuda/1to1/a8_r4.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.gather", "res.upload_ext", Kernel::InTree("gpu1to1::a8::hook_gather, prove.gather.operand (cuda/1to1/a8_r4.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.residual", "hst.residual", Kernel::InTree("gpu1to1::a8::hook_residual (cuda/1to1/a8_r4.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.a8.num_int", "hst.num_int", Kernel::InTree("gpu1to1::a8::hook_num_int (cuda/1to1/a8_r4.cu)"), Gating::Mode("ZKML_1TO1_A8 or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.wf.hedge", "fwd.mlp.hedge", Kernel::InTree("gpu1to1::wf::hook_hedge (cuda/1to1/wf_hedge.cu)"), Gating::Mode("ZKML_1TO1_WF or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.wf.acc", "hst.requant_sum", Kernel::InTree("gpu1to1::wf::hook_acc (cuda/1to1/a8_r4.cu a8_add)"), Gating::Mode("ZKML_1TO1_WF or ZKML_1TO1_ALL"), Policy::Prover),
    s("sub.1to1.wf.attn", "fwd.attn.heads", Kernel::InTree("gpu1to1::wf::hook_attn (cuda/kattn, cuda/1to1/kattn_api.cu)"), Gating::Mode("ZKML_1TO1_WFA or ZKML_1TO1_ALL"), Policy::Prover),
    // Exact cast (spec v1.2.2 1.6); not wired into the proof yet.
    s("sub.s2.a1.code_table", "cast.exact", Kernel::InTree("gpu1to1::s2a1::hook_code_table (cuda/1to1/s2a1_cast.cu)"), Gating::Mode("ZKML_S2_A1"), Policy::Prover),
    s("sub.s2.a1.witness", "cast.exact", Kernel::InTree("gpu1to1::s2a1::hook_witness (cuda/1to1/s2a1_cast.cu)"), Gating::Mode("ZKML_S2_A1"), Policy::Prover),
    // Form-H requant witness twin; not wired into the proof yet.
    s("sub.s2.a2.requant", "arg.requant", Kernel::InTree("gpu1to1::s2a2::hook_requant (cuda/1to1/s2a2_requant.cu)"), Gating::Mode("ZKML_S2_A2"), Policy::Prover),
    // LogUp* wide-exp (spec v1.2.3 1.8); not wired into the proof yet.
    s("sub.s2.a3.exp_witness", "exp.committed", Kernel::InTree("gpu1to1::s2a3::hook_witness (cuda/1to1/s2a3_exp.cu)"), Gating::Mode("ZKML_S2_A3"), Policy::Prover),
    s("sub.s2.a3.exp_split", "exp.committed", Kernel::InTree("gpu1to1::s2a3::hook_split (cuda/1to1/s2a3_exp.cu)"), Gating::Mode("ZKML_S2_A3"), Policy::Prover),
    s("sub.s2.a3.exp_push", "exp.committed", Kernel::InTree("gpu1to1::s2a3::hook_push (cuda/1to1/s2a3_exp.cu)"), Gating::Mode("ZKML_S2_A3"), Policy::Prover),
];

/// Probes whose leaf is no `TRAIN_LEAF_PREFIXES` prefix, each with the reason. The
/// roll-up tests skip them; the leaf is NOT added (a prefix needs a nesting check:
/// `fwd.attn.heads` nests `hst.num_int`, `fwd.mlp.hedge` has children, and
/// `exp.committed` has an unread host arm). Pinned: a stale entry fails.
#[cfg(test)]
pub(crate) const ROLLUP_EXEMPT: [(&str, &str); 5] = [
    ("sub.1to1.wf.hedge", "leaf fwd.mlp.hedge has child regions, not a leaf"),
    ("sub.1to1.wf.attn", "leaf fwd.attn.heads nests hst.num_int, a prefix would double count"),
    ("sub.s2.a3.exp_witness", "leaf exp.committed: host arm not read to the leaf"),
    ("sub.s2.a3.exp_split", "leaf exp.committed: host arm not read to the leaf"),
    ("sub.s2.a3.exp_push", "leaf exp.committed: host arm not read to the leaf"),
];

/// The site whose `key` is `key`, if any.
pub fn site(key: &str) -> Option<&'static Site> {
    SITES.iter().find(|s| s.key == key)
}

// ---------------------------------------------------------------------------
// THE RUNTIME COUNTERS: four states, not two
// ---------------------------------------------------------------------------

/// How one visit to a dispatch site ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    /// A device kernel produced this call's result.
    Device,
    /// A kernel WAS attempted and the wrapper returned null / an error. On a
    /// build that carries kernels this is nearly always an arch mismatch: see
    /// [`arch_line`].
    LaunchFailed,
    /// No kernel was attempted: the operand carried no device handle, or this
    /// op's mode gate is off. A residency/wiring gap, not a device fault.
    NotResident,
    /// This binary carries no kernel for this site (no `cuda_kernels`, or
    /// `build.rs` found no `nvcc`).
    KernelAbsent,
}

/// Per-site tallies of the four [`Outcome`]s.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Counts {
    pub device: u64,
    pub launch_failed: u64,
    pub not_resident: u64,
    pub kernel_absent: u64,
}

impl Counts {
    pub fn visits(&self) -> u64 {
        self.device + self.launch_failed + self.not_resident + self.kernel_absent
    }
    /// Everything that was not the device.
    pub fn host(&self) -> u64 {
        self.visits() - self.device
    }
    fn bump(&mut self, o: Outcome) {
        match o {
            Outcome::Device => self.device += 1,
            Outcome::LaunchFailed => self.launch_failed += 1,
            Outcome::NotResident => self.not_resident += 1,
            Outcome::KernelAbsent => self.kernel_absent += 1,
        }
    }
}

type Registry = BTreeMap<&'static str, Counts>;

fn registry() -> &'static Mutex<Registry> {
    static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[inline]
pub fn record_outcome(site: &'static str, o: Outcome) {
    registry().lock().unwrap().entry(site).or_default().bump(o);
}

/// Back-compatible two-state record: `true` = the device produced the result.
/// `false` maps to the honest default for this BUILD: [`Outcome::KernelAbsent`]
/// where there are no kernels, [`Outcome::NotResident`] where there are.
#[inline]
pub fn record(site: &'static str, fired: bool) {
    record_outcome(site, if fired { Outcome::Device } else { default_host_outcome() });
}

/// What a non-firing visit means on THIS binary, before the site says more.
#[inline]
pub fn default_host_outcome() -> Outcome {
    if kernels_in_binary() {
        Outcome::NotResident
    } else {
        Outcome::KernelAbsent
    }
}

/// Does this binary actually carry compiled kernels? `--features cuda_kernels`
/// and "there are kernels in here" are not the same statement: `build.rs`
/// returns early with a `cargo:warning` when `nvcc` is absent.
#[inline]
pub fn kernels_in_binary() -> bool {
    cfg!(feature = "cuda_kernels") && kernels_compiled()
}

pub struct Probe {
    site: &'static str,
    outcome: Outcome,

    rc: Option<i32>,
}

impl Probe {
    #[inline]
    pub fn new(site: &'static str) -> Self {
        Probe { site, outcome: default_host_outcome(), rc: None }
    }
    /// The device path produced this call's result.
    #[inline]
    pub fn hit(&mut self) {
        self.outcome = Outcome::Device;
    }
    /// A kernel was attempted for this call and the wrapper returned null.
    /// Never downgrades a call that already fired.
    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub fn launch_failed(&mut self) {
        if self.outcome != Outcome::Device {
            self.outcome = Outcome::LaunchFailed;
        }
    }

    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub fn launch_failed_rc(&mut self, rc: i32) {
        self.launch_failed();
        if self.outcome == Outcome::LaunchFailed {
            self.rc = Some(rc);
            warn_launch_failure_once(self.site, rc);
        }
    }
    /// This call reached the site with kernels present but no device operand.
    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub fn not_resident(&mut self) {
        if self.outcome == Outcome::KernelAbsent {
            self.outcome = Outcome::NotResident;
        }
    }

    #[inline]
    pub fn attempt<T>(&mut self, r: Option<T>) -> Option<T> {
        match r {
            Some(v) => {
                self.hit();
                Some(v)
            }
            None => {
                self.launch_failed();
                None
            }
        }
    }

    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub fn attempt_fallback<T>(&mut self, r: Option<T>) -> Option<T> {
        match r {
            Some(v) => {
                if self.outcome != Outcome::LaunchFailed {
                    self.hit();
                }
                Some(v)
            }
            None => {
                self.launch_failed();
                None
            }
        }
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        record_outcome(self.site, self.outcome);
        enforce_require_residency(self.site, self.outcome, self.rc);
    }
}

/// `(site, counts)`, sorted by site: the sites that were VISITED.
pub fn snapshot() -> Vec<(&'static str, Counts)> {
    registry().lock().unwrap().iter().map(|(k, c)| (*k, *c)).collect()
}

/// Every DECLARED site with its counts, visited or not. The zero rows are the
/// fourth state: **site never reached**.
pub fn full_census() -> Vec<(&'static Site, Counts)> {
    let reg = registry().lock().unwrap();
    SITES.iter().map(|s| (s, reg.get(s.key).copied().unwrap_or_default())).collect()
}

pub fn full_census_of(reg: &BTreeMap<&'static str, Counts>) -> Vec<(&'static Site, Counts)> {
    SITES.iter().map(|s| (s, reg.get(s.key).copied().unwrap_or_default())).collect()
}

/// Declared sites that were never visited in this run.
pub fn never_reached() -> Vec<&'static str> {
    full_census().into_iter().filter(|(_, c)| c.visits() == 0).map(|(s, _)| s.key).collect()
}

/// [`never_reached`] against an explicit tally. See [`full_census_of`].
pub fn never_reached_in(reg: &BTreeMap<&'static str, Counts>) -> Vec<&'static str> {
    full_census_of(reg).into_iter().filter(|(_, c)| c.visits() == 0).map(|(s, _)| s.key).collect()
}

/// Forget every count (between A/B arms in one process).
pub fn reset() {
    registry().lock().unwrap().clear();
}

/// Totals over all sites, as the four states.
pub fn totals() -> Counts {
    registry().lock().unwrap().values().fold(Counts::default(), |mut a, c| {
        a.device += c.device;
        a.launch_failed += c.launch_failed;
        a.not_resident += c.not_resident;
        a.kernel_absent += c.kernel_absent;
        a
    })
}

// ---------------------------------------------------------------------------
// ZKML_REQUIRE_RESIDENCY: fatal AT THE SITE
// ---------------------------------------------------------------------------

/// How hard `ZKML_REQUIRE_RESIDENCY` bites.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RequireResidency {
    /// Unset (or `0`): the census records and nothing aborts. The laptop suite
    /// must keep running the very configuration this refuses.
    Off,

    Always,

    All,

    Sites,
}

/// The sites named by a `ZKML_REQUIRE_RESIDENCY=<site>,...` level. Empty for
/// every other level.
fn required_sites() -> &'static BTreeSet<String> {
    static EMPTY: OnceLock<BTreeSet<String>> = OnceLock::new();
    REQUIRED_SITES.get().unwrap_or_else(|| EMPTY.get_or_init(BTreeSet::new))
}

static REQUIRED_SITES: OnceLock<BTreeSet<String>> = OnceLock::new();

fn require_level() -> RequireResidency {
    static LEVEL: OnceLock<RequireResidency> = OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("ZKML_REQUIRE_RESIDENCY").as_deref() {
        Ok("1") => RequireResidency::Always,
        Ok("all") => RequireResidency::All,
        Ok("0") | Err(_) => RequireResidency::Off,
        Ok(other) => {
            let names: Vec<&str> = other.split(',').map(str::trim).filter(|t| !t.is_empty()).collect();
            let unknown: Vec<&str> = names.iter().copied().filter(|n| site(n).is_none()).collect();
            if names.is_empty() || !unknown.is_empty() {
                panic!(
                    "ZKML_REQUIRE_RESIDENCY={other:?} is not a level. Use `1` (hold every \
                     always-on dispatch site), `all` (also hold the mode-gated ones), a \
                     comma-separated list of DECLARED site keys (hold exactly those), or \
                     `0`/unset. Not declared: {unknown:?}. \
                     A typo here silently DISABLES the seatbelt, which is the failure it exists to \
                     prevent."
                );
            }
            REQUIRED_SITES.get_or_init(|| names.iter().map(|s| s.to_string()).collect());
            RequireResidency::Sites
        }
    })
}

/// The level in force, for reporting.
pub fn require_residency() -> RequireResidency {
    require_level()
}

/// Which declared sites this level can and cannot hold, with the reason.
pub fn require_residency_coverage() -> (Vec<&'static str>, Vec<(&'static str, &'static str)>) {
    let lvl = require_level();
    let mut held = Vec::new();
    let mut exempt = Vec::new();
    for s in SITES {
        if held_at(s, lvl) {
            held.push(s.key);
        } else {
            exempt.push((s.key, s.cannot_honour_reason().unwrap_or("no reason recorded")));
        }
    }
    (held, exempt)
}

fn held_at(s: &Site, lvl: RequireResidency) -> bool {
    match lvl {
        RequireResidency::Off => false,
        RequireResidency::Always => s.honours_require_residency(),
        RequireResidency::All => s.eligible_in_principle(),
        // Naming a site IS the intent: hold it whatever its gating says.
        RequireResidency::Sites => required_sites().contains(s.key),
    }
}

fn enforce_require_residency(key: &'static str, o: Outcome, rc: Option<i32>) {
    let lvl = require_level();
    if lvl == RequireResidency::Off || o == Outcome::Device {
        return;
    }
    let Some(s) = site(key) else {
        // An unregistered site cannot be held to a contract it is not in. The
        // ungated gate refuses this statically; here it must not panic during a
        // legitimate run over a site the table has not caught up with.
        return;
    };
    if !held_at(s, lvl) {
        return;
    }
    panic!("{}", require_residency_message(lvl, s, o, rc));
}

/// The abort text, as a PURE function of the four things it reports: so the
/// ungated suite can assert the rc actually reaches the operator without
/// setting a process-global env var that `require_level`'s `OnceLock` would
/// then pin for every other test in the binary.
fn require_residency_message(
    lvl: RequireResidency,
    s: &Site,
    o: Outcome,
    rc: Option<i32>,
) -> String {
    let key = s.key;
    let rc_line = match rc {
        Some(rc) => format!(
            "\n  FFI rc: {rc} (non-zero => the kernel LAUNCH failed; debug this rc, do not \
             re-measure)."
        ),
        None => String::new(),
    };
    format!(
        "ZKML_REQUIRE_RESIDENCY={}: dispatch site `{key}` did NOT run on the device \
         (outcome {o:?}).\n  kernel: {:?}{rc_line}\n  {}\n  {}\n\
         This run's timings are CPU timings at this site; do not record them as resident \
         ones. Set ZKML_REQUIRE_RESIDENCY=0 only if you intend to measure the CPU arm.",
        match lvl {
            RequireResidency::Always => "1".to_string(),
            RequireResidency::All => "all".to_string(),
            RequireResidency::Off => "0".to_string(),
            RequireResidency::Sites =>
                required_sites().iter().cloned().collect::<Vec<_>>().join(","),
        },
        s.kernel,
        provenance_line(),
        arch_line(),
    )
}

/// Print a non-zero FFI return code ONCE per process, even with the guard off.
///
/// Once, not per call: the Ozaki limb GEMM is called thousands of times a step,
/// so a per-call warning would be its own denial of service: but a run that
/// prints nothing is indistinguishable from a run that used the device, which
/// is the failure mode this exists to end.
fn warn_launch_failure_once(site: &'static str, rc: i32) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "!! GPU DISPATCH FELL BACK TO THE CPU: site `{site}`, FFI rc = {rc}.\n\
             !!   {}\n!!   {}\n\
             !! Every timing at this site from here on is a CPU timing. This message is \
             printed ONCE; set ZKML_REQUIRE_RESIDENCY=1 to make it fatal at the site instead.",
            provenance_line(),
            arch_line(),
        );
    });
}

// ---------------------------------------------------------------------------
// BUILD PROVENANCE: half the diagnosis, and free
// ---------------------------------------------------------------------------

/// Were the in-repo CUDA kernels compiled into this binary? Emitted by
/// `build.rs`, so it is the BUILD's answer, not a guess from a `cfg`.
///
/// The distinction is load-bearing: `build.rs` returns early with only a
/// `cargo:warning` when `nvcc` is absent, so `--features cuda_kernels` and
/// "there are CUDA kernels in this binary" are not the same statement.
pub fn kernels_compiled() -> bool {
    env!("ZKML_CUDA_KERNELS_BUILT") == "1"
}

/// The `-arch=` value the kernels were compiled for (`native`, `sm_100`, …), or
/// `"none"` on a GPU-free build. From `ZKML_CUDA_ARCH` at build time.
pub fn built_arch() -> &'static str {
    env!("ZKML_CUDA_ARCH_BUILT")
}

#[cfg(feature = "cuda_kernels")]
pub fn device_capability() -> Option<(i32, i32)> {
    // `cudaDevAttrComputeCapabilityMajor` = 75, `…Minor` = 76: stable since
    // CUDA 5, and cudart is already linked (`build.rs`'s
    // `cargo:rustc-link-lib=dylib=cudart`).
    const MAJOR: i32 = 75;
    const MINOR: i32 = 76;
    unsafe extern "C" {
        fn cudaDeviceGetAttribute(value: *mut i32, attr: i32, device: i32) -> i32;
    }
    let (mut hi, mut lo) = (0i32, 0i32);
    let rc_hi = unsafe { cudaDeviceGetAttribute(&mut hi, MAJOR, 0) };
    let rc_lo = unsafe { cudaDeviceGetAttribute(&mut lo, MINOR, 0) };
    (rc_hi == 0 && rc_lo == 0).then_some((hi, lo))
}

/// GPU-free build: there is no device to ask.
#[cfg(not(feature = "cuda_kernels"))]
pub fn device_capability() -> Option<(i32, i32)> {
    None
}

/// One line of build/device provenance, always printable.
pub fn provenance_line() -> String {
    let dev = match device_capability() {
        Some((hi, lo)) => format!("sm_{hi}{lo}"),
        None => "<no device>".to_string(),
    };
    format!(
        "cuda_kernels feature = {} | kernels compiled = {} | built -arch = {} | device 0 = {}",
        cfg!(feature = "cuda_kernels"),
        kernels_compiled(),
        built_arch(),
        dev,
    )
}

pub fn arch_verdict() -> Option<ArchVerdict> {
    let (hi, lo) = device_capability()?;
    if !kernels_in_binary() {
        return None;
    }
    Some(crate::nvcc_arch::arch_serves_device(built_arch(), (hi * 10 + lo) as u32))
}

/// The [`arch_verdict`] as one printable line, including the two states where
/// there is no verdict to give.
pub fn arch_line() -> String {
    match (device_capability(), kernels_in_binary()) {
        (None, _) => "arch check: no CUDA device visible — nothing to compare the build against"
            .to_string(),
        (Some(_), false) => {
            "arch check: this binary carries NO kernels, so the built arch is not the reason \
             anything fell back"
                .to_string()
        }
        (Some((hi, lo)), true) => {
            let v = crate::nvcc_arch::arch_serves_device(built_arch(), (hi * 10 + lo) as u32);
            format!("arch check: built `{}` vs device sm_{hi}{lo} -> {}", built_arch(), v.as_str())
        }
    }
}

/// Print the census. Safe and meaningful on every build.
pub fn print_report(title: &str) {
    let rows = full_census();
    let t = totals();
    println!("--- RESIDENCY CENSUS: {title} ---");
    println!("  {}", provenance_line());
    println!("  {}", arch_line());
    println!("  ZKML_REQUIRE_RESIDENCY = {:?}", require_residency());
    println!(
        "  {:<28} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "site", "DEVICE", "launchX", "notres", "noKernel", "device%"
    );
    let mut unreached = Vec::new();
    for (s, c) in &rows {
        if c.visits() == 0 {
            unreached.push(*s);
            continue;
        }
        println!(
            "  {:<28} {:>8} {:>8} {:>8} {:>8} {:>7.1}%",
            s.key,
            c.device,
            c.launch_failed,
            c.not_resident,
            c.kernel_absent,
            100.0 * c.device as f64 / c.visits().max(1) as f64
        );
    }
    // Sites the census knows about but the source has moved past, if any: the
    // registry can hold a key that is not in `SITES` (the static gate refuses
    // that at build time, but a run must still print it rather than hide it).
    for (k, c) in snapshot() {
        if site(k).is_none() {
            println!("  {k:<28} {:>8} {:>8} {:>8} {:>8}   <- UNREGISTERED site", c.device, c.launch_failed, c.not_resident, c.kernel_absent);
        }
    }
    println!(
        "  {:<28} {:>8} {:>8} {:>8} {:>8} {:>7.1}%   <- residency engaged iff DEVICE > 0",
        "TOTAL",
        t.device,
        t.launch_failed,
        t.not_resident,
        t.kernel_absent,
        100.0 * t.device as f64 / t.visits().max(1) as f64
    );
    if !unreached.is_empty() {
        println!(
            "  NEVER REACHED ({} of {} declared sites) — this run's shape does not exercise them, \
             which is a DIFFERENT finding from a site that ran on the host:",
            unreached.len(),
            SITES.len()
        );
        for s in &unreached {
            println!("      {:<26} {}", s.key, short_kernel(s));
        }
    }
    if t.visits() == 0 {
        println!("  no dispatch site was visited (this run ran no resident op)");
        println!("--- end residency census ---");
        return;
    }
    if t.device == 0 {
        println!(
            "  VERDICT: NO device dispatch fired. {}",
            if !cfg!(feature = "cuda_kernels") {
                "Expected — this binary has no cuda_kernels feature."
            } else if !kernels_compiled() {
                "The feature is ON but build.rs found no nvcc, so no kernel is in this binary."
            } else if t.launch_failed > 0 {
                "Kernels WERE attempted and every launch nulled out. Read the arch line above: \
                 a no-kernel-image makes every launch fail while cudaMalloc keeps succeeding, \
                 which looks exactly like this."
            } else {
                "The kernels are in this binary and NOT ONE launch was attempted — every site \
                 found its operands host-backed or its mode gate off. That is a residency/wiring \
                 gap, not a device fault."
            }
        );
    }
    println!("--- end residency census ---");
}

fn short_kernel(s: &Site) -> &'static str {
    match s.kernel {
        Kernel::InTree(k) => k,
        Kernel::None(_) => "(no device kernel — deliberately host)",
    }
}

// ---------------------------------------------------------------------------
// COMPONENT-vs-WHOLE APPORTIONMENT: the redesign's CEILING
// ---------------------------------------------------------------------------

/// Profile leaves that are host<->device BOOKKEEPING rather than compute: the
/// uploads, adopts and read-backs. Separated from the eligible-compute bucket
/// because they are the thing a redesign has to REMOVE, not accelerate: and
/// because `dataflow-masked-discards` records levers wrongly shelved when a
/// transfer ate the win.
/// `commit.register` joins them: it is the H2D that makes the committed message
/// resident for later opens: pure transfer, and a redesign REMOVES it (the
/// message is already on the device) rather than accelerating it.
const BUS_LEAVES: &[&str] = &[
    "res.upload",
    "res.upload_ext",
    "res.materialize",
    "res.materialize_ext",
    "res.adopt",
    "res.download_base",
    "res.download_ext",
    "commit.register",
];

fn is_leaf(k: &str) -> bool {
    crate::profile::TRAIN_LEAF_PREFIXES.iter().any(|p| k.starts_with(p))
}

pub const SHAPE_ELIGIBLE_LEAVES: &[&str] = &[
    "commit.cpu.colmajor",
    "hst.unemb_transpose",
    "hst.unembed_field",
    "hst.master_eval",
    "hst.master_shadow",
    "hst.head.logits",
    "hst.head.grad_nf",
    "hst.head.grad_w_unemb",
];

/// Keyed seconds, by key: a snapshot to difference across a phase.
///
/// Carries the `TRAIN_LEAF_PREFIXES` leaves AND every `sub.` key a [`Site`]
/// declares. The sub-keys are the PART-coverage mechanism: `commit.cpu.tree` is
/// a leaf whose column hash has a device kernel and whose Merkle fold does not,
/// so crediting the whole leaf to A would be as wrong as crediting none of it.
pub fn leaf_seconds() -> std::collections::BTreeMap<&'static str, f64> {
    crate::profile::report()
        .into_iter()
        .filter(|(k, _, _)| is_leaf(k) || site(k).is_some())
        .map(|(k, d, _)| (k, d.as_secs_f64()))
        .collect()
}

/// The A/B/C split of a phase, with A in its two honest forms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Apportion {
    /// A device kernel exists in this tree for this work.
    pub a_principle: f64,
    /// …and the party that pays for it is permitted to route to it.
    pub a_policy: f64,
    /// Host<->device bookkeeping.
    pub bus: f64,
    /// **`C′`**: a kernel exists for this SHAPE and the operand never reaches
    /// it. See [`SHAPE_ELIGIBLE_LEAVES`].
    pub cprime: f64,
    /// Keyed work with no device kernel at all.
    pub host: f64,
}

impl Apportion {
    /// Keyed seconds in the in-principle partition.
    pub fn keyed(&self) -> f64 {
        self.a_principle + self.bus + self.cprime + self.host
    }
}

/// `(A eligible, B bus, C host-only)` seconds accrued between two
/// [`leaf_seconds`] snapshots.
///
/// Per-PHASE apportionment is the number the roadmap actually turns on. The
/// whole-step roof mixes in `verify` and `setup.commit`, which no resident
/// prover redesign touches at all; the project's headline is **prove-only**, so
/// "what fraction of PROVE is GPU-eligible" is a different: and larger ,
/// number than "what fraction of the step is", and quoting either for the other
/// is the mistake this split exists to prevent.
pub fn apportion_delta(
    before: &std::collections::BTreeMap<&'static str, f64>,
    after: &std::collections::BTreeMap<&'static str, f64>,
) -> Apportion {
    let d = |k: &str| {
        let a = after.get(k).copied().unwrap_or(0.0);
        let b = before.get(k).copied().unwrap_or(0.0);
        (a - b).max(0.0)
    };
    let mut out = Apportion::default();
    for k in after.keys() {
        if !is_leaf(k) {
            continue; // a `sub.` key: accounted through its leaf, below
        }
        let t = d(k);
        if t <= 0.0 {
            continue;
        }
        if BUS_LEAVES.contains(k) {
            out.bus += t;
            continue;
        }
        let shape = SHAPE_ELIGIBLE_LEAVES.contains(k);
        // Whole-leaf coverage first: a site whose `key == leaf`.
        if let Some(s) = site(k) {
            if s.eligible_in_principle() {
                out.a_principle += t;
                if s.eligible_under_policy() {
                    out.a_policy += t;
                }
            } else if shape {
                out.cprime += t;
            } else {
                out.host += t;
            }
            continue;
        }
        // PART coverage: `sub.` sites that name this leaf as their parent.
        let mut cov_p = 0.0;
        let mut cov_y = 0.0;
        for s in SITES.iter().filter(|s| s.leaf == *k && s.key != *k) {
            if !s.eligible_in_principle() {
                continue;
            }
            let ts = d(s.key);
            cov_p += ts;
            if s.eligible_under_policy() {
                cov_y += ts;
            }
        }
        // A sub-key cannot outrun its parent (a rayon-parallel sub-scope can, in
        // principle, over-accrue against a serial parent). Clamp rather than
        // manufacture eligible seconds.
        let cov_p = cov_p.min(t);
        let cov_y = cov_y.min(cov_p);
        out.a_principle += cov_p;
        out.a_policy += cov_y;
        // THE MERGE RULE: a leaf that is both dispatched-in-part and
        // shape-eligible is credited to A for the covered part and to C' for
        // the REMAINDER: never to both for the same second.
        if shape {
            out.cprime += t - cov_p;
        } else {
            out.host += t - cov_p;
        }
    }
    out
}

/// One line of the per-phase apportionment table.
pub fn print_phase_apportionment_row(phase: &str, wall: std::time::Duration, ap: Apportion) {
    let w = wall.as_secs_f64().max(1e-9);
    let (a, ay, b, cp, c) = (ap.a_principle, ap.a_policy, ap.bus, ap.cprime, ap.host);
    let d = (w - a - b - cp - c).max(0.0);
    let x = |removed: f64| (w / (w - removed).max(1e-9)).min(9999.0);
    println!(
        "  {phase:<13} wall {w:>7.3}s | A_prin {a:>7.3}s {:>5.1}% | A_pol {ay:>7.3}s {:>5.1}% | \
         B {b:>6.3}s {:>4.1}% | C' {cp:>7.3}s {:>5.1}% | C {c:>7.3}s {:>5.1}% | D {d:>6.3}s {:>5.1}% \
         || roofs: A_pol+B {:>5.2}x | A_prin+B {:>5.2}x | +C' {:>6.2}x | +C'+D {:>6.2}x",
        100.0 * a / w,
        100.0 * ay / w,
        100.0 * b / w,
        100.0 * cp / w,
        100.0 * c / w,
        100.0 * d / w,
        x(ay + b),
        x(a + b),
        x(a + b + cp),
        x(a + b + cp + d),
    );
}

pub fn print_apportionment(title: &str, wall: std::time::Duration) {
    let w = wall.as_secs_f64().max(1e-9);
    let rows = crate::profile::report();
    let secs: std::collections::BTreeMap<&'static str, f64> =
        rows.iter().map(|(k, d, _)| (*k, d.as_secs_f64())).collect();
    let calls: std::collections::BTreeMap<&'static str, u64> =
        rows.iter().map(|(k, _, n)| (*k, *n)).collect();
    let get = |k: &str| secs.get(k).copied().unwrap_or(0.0);

    // rows: (label, seconds, calls, policy note)
    let mut a: Vec<(String, f64, u64, &'static str)> = Vec::new();
    let mut b: Vec<(String, f64, u64, &'static str)> = Vec::new();
    let mut c: Vec<(String, f64, u64, &'static str)> = Vec::new();
    let mut cp: Vec<(String, f64, u64, &'static str)> = Vec::new();
    let (mut sa, mut say, mut sb, mut sc, mut scp) = (0.0, 0.0, 0.0, 0.0, 0.0);

    for (k, d, n) in &rows {
        if !is_leaf(k) {
            continue; // a PARENT or a `sub.` key: counting it would double-count
        }
        let t = d.as_secs_f64();
        if BUS_LEAVES.contains(k) {
            sb += t;
            b.push((k.to_string(), t, *n, ""));
            continue;
        }
        let shape = SHAPE_ELIGIBLE_LEAVES.contains(k);
        if let Some(s) = site(k) {
            if s.eligible_in_principle() {
                sa += t;
                let note = if s.eligible_under_policy() {
                    say += t;
                    ""
                } else {
                    policy_tag(s)
                };
                a.push((k.to_string(), t, *n, note));
            } else if shape {
                scp += t;
                cp.push((k.to_string(), t, *n, ""));
            } else {
                sc += t;
                c.push((k.to_string(), t, *n, "no kernel"));
            }
            continue;
        }
        let subs: Vec<&Site> =
            SITES.iter().filter(|s| s.leaf == *k && s.key != *k && s.eligible_in_principle()).collect();
        if subs.is_empty() {
            if shape {
                scp += t;
                cp.push((k.to_string(), t, *n, ""));
            } else {
                sc += t;
                c.push((k.to_string(), t, *n, ""));
            }
            continue;
        }
        let mut cov = 0.0;
        for s in &subs {
            let ts = get(s.key).min(t - cov).max(0.0);
            cov += ts;
            sa += ts;
            let note = if s.eligible_under_policy() {
                say += ts;
                ""
            } else {
                policy_tag(s)
            };
            a.push((format!("{} (of {k})", s.key), ts, calls.get(s.key).copied().unwrap_or(0), note));
        }
        let rest = (t - cov).max(0.0);
        // THE MERGE RULE with the `transcript-keying` branch: the covered part
        // is A, the remainder is C' when a kernel exists for its shape and C
        // otherwise. No second is in two buckets.
        if shape {
            scp += rest;
            cp.push((format!("{k} (rest)"), rest, *n, "shape-eligible remainder"));
        } else {
            sc += rest;
            c.push((format!("{k} (rest)"), rest, *n, "no kernel for the remainder"));
        }
    }
    for v in [&mut a, &mut b, &mut c, &mut cp] {
        v.sort_by(|x, y| y.1.total_cmp(&x.1));
    }
    let sd = (w - sa - sb - scp - sc).max(0.0);

    println!("--- GPU APPORTIONMENT: {title}  (step wall {w:.3} s) ---");
    let block = |name: &str, v: &Vec<(String, f64, u64, &'static str)>, tot: f64| {
        println!("  {name}   {tot:>8.3} s  {:>5.1}%", 100.0 * tot / w);
        for (k, t, n, note) in v.iter().take(14) {
            if *t < 0.005 {
                continue;
            }
            println!("      {k:<34} {t:>8.3} s  {:>5.1}%  {n:>7} calls  {note}", 100.0 * t / w);
        }
    };
    block("A. GPU-ELIGIBLE COMPUTE, IN PRINCIPLE (an in-tree kernel exists)", &a, sa);
    println!(
        "      ...of which ELIGIBLE UNDER POLICY   {say:>8.3} s  {:>5.1}%   (the rest is barred \
         or unwired — tagged above)",
        100.0 * say / w
    );
    block("B. BUS / residency bookkeeping", &b, sb);
    block("C'. SHAPE-ELIGIBLE host leaves (a kernel exists; the operand never reaches it)", &cp, scp);
    block("C. HOST-ONLY leaves (no device kernel at all)", &c, sc);
    println!("  D. UNKEYED RESIDUE                                    {sd:>8.3} s  {:>5.1}%", 100.0 * sd / w);
    let roof = |removed: f64| {
        let rest = (w - removed).max(1e-9);
        (rest, w / rest)
    };
    let (r_yb, x_yb) = roof(say + sb);
    let (r_ab, x_ab) = roof(sa + sb);
    let (r_abc, x_abc) = roof(sa + sb + scp);
    let (_, x_all) = roof(sa + sb + scp + sd);
    println!(
        "  CEILING  A_policy+B -> 0:  {r_yb:.3} s  = {x_yb:.2}x   (every ALREADY-DISPATCHED op \
         the PROVER may use, free, and the bus deleted — reachable without reopening \
         TCB_SPLIT_MAP §7.4)\n  \
         CEILING  A_prin+B   -> 0:  {r_ab:.3} s  = {x_ab:.2}x   (…and the auditor's barred \
         kernels too: a POLICY change, not an engineering one)\n  \
         CEILING  A+B+C'     -> 0:  {r_abc:.3} s  = {x_abc:.2}x   (…and route the host operands \
         through the pipeline — see SHAPE_ELIGIBLE_LEAVES)\n  \
         RANGE    +D         -> 0:  {x_all:.2}x   <- the HONEST UPPER END: every unkeyed second \
         ({:.1}% of the step) assumed eligible too",
        100.0 * sd / w
    );
    println!(
        "  CAVEAT: a few `res.*` scopes can nest a `res.materialize`, so A and B may overlap \
         slightly; A+B is unaffected. D is honest ignorance, not zero cost."
    );
    println!("--- end apportionment ---");
}

fn policy_tag(s: &Site) -> &'static str {
    match s.policy {
        Policy::Prover => "",
        Policy::AuditorBarred(_) => "[POLICY: barred from the auditor TCB, §7.4]",
        Policy::NotWired(_) => "[WIRING: kernel exists, this call site does not route to it]",
    }
}

/// The site table as a printable audit: what has a kernel, what is gated, what
/// is barred. Printed beside the census so the classification is inspectable
/// rather than trusted.
pub fn print_site_table() {
    println!("--- DISPATCH SITE TABLE ({} declared sites) ---", SITES.len());
    println!("  {:<28} {:<24} {:<9} {:<8} {}", "key", "leaf", "kernel?", "REQ-RES", "gating / policy");
    for s in SITES {
        let k = if s.eligible_in_principle() { "yes" } else { "NO" };
        let req = if s.honours_require_residency() { "held@1" } else { "exempt" };
        let g = match s.gating {
            Gating::Always => "always".to_string(),
            Gating::Mode(m) => format!("mode: {m}"),
        };
        let p = match s.policy {
            Policy::Prover => String::new(),
            Policy::AuditorBarred(_) => " | POLICY: auditor-barred (§7.4)".to_string(),
            Policy::NotWired(_) => " | WIRING: not routed at this call site".to_string(),
        };
        println!("  {:<28} {:<24} {k:<9} {req:<8} {g}{p}", s.key, s.leaf);
    }
    // Reported at the `=1` level REGARDLESS of what this run set, because the
    // question the table answers is "which sites CAN be held", and printing
    // "37 exempt" on a laptop run with the flag off answers a different one.
    let held: Vec<&str> = SITES.iter().filter(|s| s.honours_require_residency()).map(|s| s.key).collect();
    let exempt: Vec<(&str, &str)> = SITES
        .iter()
        .filter(|s| !s.honours_require_residency())
        .map(|s| (s.key, s.cannot_honour_reason().unwrap_or("no reason recorded")))
        .collect();
    println!(
        "  AT ZKML_REQUIRE_RESIDENCY=1: {} site(s) HELD (every call must reach the device), \
         {} exempt. `=all` holds {} (the mode-gated too). This run: {:?}.",
        held.len(),
        exempt.len(),
        SITES.iter().filter(|s| s.eligible_in_principle()).count(),
        require_residency(),
    );
    for (k, why) in &exempt {
        println!("      exempt {k:<26} {why}");
    }
    println!("--- end dispatch site table ---");
}

// ---------------------------------------------------------------------------
// THE ASSERTION THAT WOULD HAVE CAUGHT IT: an UNGATED source scan
// ---------------------------------------------------------------------------
