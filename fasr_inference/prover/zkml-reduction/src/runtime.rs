use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuBudget {
    /// Explicit `RAYON_NUM_THREADS`. Never second-guessed.
    EnvOverride(usize),
    /// A cgroup CPU quota (v2 `cpu.max`, or v1 `cpu.cfs_quota_us` /
    /// `cpu.cfs_period_us`), rounded UP to whole threads.
    CgroupQuota(usize),
    /// No quota in force (bare metal, or `cpu.max` == "max"): the host's
    /// parallelism, which in that case is the honest answer.
    HostParallelism(usize),
}

impl CpuBudget {
    /// The thread count to build the pool with.
    pub fn threads(self) -> usize {
        match self {
            CpuBudget::EnvOverride(n) | CpuBudget::CgroupQuota(n) | CpuBudget::HostParallelism(n) => n,
        }
    }

    /// Short provenance tag for the one-line notice.
    pub fn source(self) -> &'static str {
        match self {
            CpuBudget::EnvOverride(_) => "RAYON_NUM_THREADS",
            CpuBudget::CgroupQuota(_) => "cgroup quota",
            CpuBudget::HostParallelism(_) => "host parallelism, no cgroup quota",
        }
    }
}

fn threads_for(quota_us: u128, period_us: u128) -> Option<usize> {
    if period_us == 0 || quota_us == 0 {
        return None;
    }
    let n = quota_us.div_ceil(period_us);
    Some(usize::try_from(n).unwrap_or(usize::MAX).max(1))
}

/// Parse cgroup **v2** `/sys/fs/cgroup/cpu.max`.
///
/// Format is two whitespace-separated fields, `"<quota_us> <period_us>"`, with
/// the literal `"max"` in the quota field meaning *unlimited*. Returns
/// `Some(threads)` only when a finite quota is in force; `None` for `"max"`,
/// for a missing/short line, or for anything unparseable (all of which mean
/// "no quota information here", never "zero CPUs").
pub fn parse_cpu_max(s: &str) -> Option<usize> {
    let mut it = s.split_whitespace();
    let quota = it.next()?;
    let period = it.next()?;
    if quota == "max" {
        return None; // unlimited: this container sees the whole host
    }
    threads_for(quota.parse::<u128>().ok()?, period.parse::<u128>().ok()?)
}

/// Parse cgroup **v1** `cpu.cfs_quota_us` + `cpu.cfs_period_us`.
///
/// v1 signals "unlimited" with a quota of `-1` rather than a keyword, so the
/// quota is parsed as SIGNED and any non-positive value means no quota.
/// Both layouts are live on our boxes, which is why both parsers exist.
pub fn parse_cfs_quota(quota: &str, period: &str) -> Option<usize> {
    let q = quota.trim().parse::<i64>().ok()?;
    let p = period.trim().parse::<i64>().ok()?;
    if q <= 0 || p <= 0 {
        return None; // -1 == unlimited
    }
    threads_for(q as u128, p as u128)
}

/// The host's core count, as the OS reports it. On a container this is the
/// number we are trying NOT to use, kept only as the last-resort fallback.
///
/// **Not a bound on a cgroup quota.** On Linux `available_parallelism` applies
/// the container's own CPU quota and rounds it DOWN (see
/// [`host_cpu_count`] and the comment in [`decide_budget`]).
fn host_parallelism() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Parse a Linux CPU-list, the format of `/sys/devices/system/cpu/online`:
/// comma-separated singletons and inclusive ranges, e.g. `"0-27,32-35"` = 32
/// CPUs. Returns the COUNT, or `None` if the string is empty/unparseable.
///
/// Exists because [`host_cpu_count`] needs the size of the *machine* and every
/// other API in reach reports the size of the *quota*.
pub fn parse_cpu_list(s: &str) -> Option<usize> {
    let mut total = 0usize;
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.split_once('-') {
            None => {
                part.parse::<usize>().ok()?;
                total += 1;
            }
            Some((lo, hi)) => {
                let lo = lo.trim().parse::<usize>().ok()?;
                let hi = hi.trim().parse::<usize>().ok()?;
                if hi < lo {
                    return None;
                }
                total += hi - lo + 1;
            }
        }
    }
    if total == 0 { None } else { Some(total) }
}

/// The number of CPUs the kernel has ONLINE, independent of any cgroup CPU
/// *time* quota: the real "how big is this machine" bound.
///
/// `std::thread::available_parallelism()` is NOT that number on a container: it
/// applies the same `cpu.max` quota we just read and rounds it DOWN. Using it to
/// clamp a rounded-UP quota is a guaranteed re-floor (`min(28, 27) == 27`),
/// which is exactly the defect this function exists to remove. `/sys/devices/
/// system/cpu/online` is quota-blind. Never returns less than
/// `available_parallelism`, so a cpuset-restricted or unreadable-/sys host
/// degrades to the old behaviour rather than to a smaller number.
fn host_cpu_count() -> usize {
    let par = host_parallelism();
    fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .and_then(|s| parse_cpu_list(&s))
        .unwrap_or(par)
        .max(par)
}

fn read_cgroup_quota_at(root: &Path) -> Option<usize> {
    // cgroup v2 (the unified hierarchy): what modern runtimes mount.
    if let Ok(s) = fs::read_to_string(root.join("cpu.max")) {
        if let Some(n) = parse_cpu_max(&s) {
            return Some(n);
        }
        // A readable "max" means "definitely no quota"; don't then go
        // reading a stale v1 file that a hybrid mount may have left behind.
        if s.split_whitespace().next() == Some("max") {
            return None;
        }
    }
    // cgroup v1: the controller may be mounted alone or with cpuacct.
    for dir in ["cpu", "cpu,cpuacct"] {
        let d = root.join(dir);
        let q = fs::read_to_string(d.join("cpu.cfs_quota_us"));
        let p = fs::read_to_string(d.join("cpu.cfs_period_us"));
        if let (Ok(q), Ok(p)) = (q, p) {
            if let Some(n) = parse_cfs_quota(&q, &p) {
                return Some(n);
            }
        }
    }
    None
}

pub fn decide_budget(env_override: Option<usize>, quota: Option<usize>, host_cpus: usize) -> CpuBudget {
    if let Some(n) = env_override {
        if n > 0 {
            return CpuBudget::EnvOverride(n);
        }
    }
    match quota {
        Some(n) => CpuBudget::CgroupQuota(n.min(host_cpus.max(1))),
        None => CpuBudget::HostParallelism(host_cpus.max(1)),
    }
}

/// [`effective_cpu_quota`] against an arbitrary cgroup root. Parameterised for
/// the same reason [`read_cgroup_quota_at`] is: the *composition* is where the
/// round-up defect lived, so the composition has to be testable, not just the
/// parser and the policy either side of it.
fn effective_cpu_quota_at(root: &Path) -> CpuBudget {
    // The operator's explicit choice outranks everything, including us.
    // Set-but-unparseable falls through rather than crashing; rayon would
    // ignore it too.
    let env_override =
        std::env::var("RAYON_NUM_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| *n > 0);
    match read_cgroup_quota_at(root) {
        // A quota we DID read is bounded by the MACHINE, never by
        // `available_parallelism` (which is that same quota, floored).
        Some(n) => decide_budget(env_override, Some(n), host_cpu_count()),
        // With no quota, `available_parallelism` IS the honest answer for how
        // much we can run (it also honours cpuset/affinity).
        None => decide_budget(env_override, None, host_parallelism()),
    }
}

/// The CPU budget this process should actually plan for, with provenance.
/// Thin I/O wrapper over [`decide_budget`], which holds the policy.
pub fn effective_cpu_quota() -> CpuBudget {
    effective_cpu_quota_at(Path::new("/sys/fs/cgroup"))
}

const S_CLASS_VARS: &[&str] = &[
    // GPU-resident layer prover interfaces (GR-1): declared, unwired, default off.
    "ZKML_GPURES",
    "ZKML_GPURES_COMPARE",

    "ZKML_LAYERS",
    "ZKML_SEQ_VARS",
    "ZKML_D_MODEL_VARS",
    "ZKML_DM_VARS",
    "ZKML_D_FF_VARS",
    "ZKML_FF_VARS",
    "ZKML_HEAD_VARS",
    "ZKML_D_HEAD_VARS",
    "ZKML_Q_HEADS",
    "ZKML_KV_HEADS",
    "ZKML_VOCAB_VARS",

    "ZKML_OUT_POS",

    "ZKML_PROMPT_LEN",

    "ZKML_EOS_IDS",

    "ZKML_GENERATE",

    "ZKML_ACCEPT_ONLY",
    // **THE DRAFTED RESPONSE THE ACCEPTOR IS ASKED ABOUT.** Comma-separated ids,
    // read only under `ZKML_ACCEPT_ONLY`, and it must carry exactly
    // `seq - prompt_len` of them: the acceptor is exact about the FINAL
    // prefill-shaped window and a short draft would be padded to a different
    // tensor. Its own variable rather than the tail of `ZKML_TOKEN_IDS` because
    // that one is a real-checkpoint knob the synthetic fixture ignores. `S` for
    // the same reason `ZKML_TOKEN_IDS` is: a different draft is a different
    // window, a different `x0` and a different answer.
    "ZKML_DRAFT_IDS",

    "ZKML_RIW",
    // **WHICH TOKENS THE PROMPT IS.** Comma-separated ids, read by
    // `ToyModel::from_zkll` on both the prover and the auditor's producer;
    // unset, the prompt is the one the `.zkll` export baked in. `S` because a
    // different prompt is a different `x0`, a different `x0_root` and: under
    // `ZKML_GENERATE`: a different response: not a price, a statement.
    "ZKML_TOKEN_IDS",
    // Numerics that change the statement (r_frac=0 makes RMSNorm the identity).
    "ZKML_R_FRAC",
    "ZKML_X0_FRAC",

    "ZKML_RS_GRID",
    "ZKML_SILU_BF16",
    // Which weights.
    "ZKML_LLAMA_ZKLL",

    "ZKML_PRIVACY_PROFILE",

    "ZKML_STMT_VERSION",
    "ZKML_STMT_MANIFEST",
    "ZKML_STMT_ROPE_GRID",
    // The layer design (new-design arguments at the port's plug points); the
    // verifier takes it from the expectation, never from the proof or env.
    "ZKML_STMT_DESIGN",
    "ZKML_AUDIT_DESIGN",
    // Layers per deferred opening group (statement version 4, SB14 row 13).
    "ZKML_STMT_NG",
    // stmt_dev only: zero the masked sumcheck atoms (all sites, or the named sites).
    "ZKML_MSC_ATOMS_FORCE0",
    "ZKML_MSC_ATOMS_ZERO_SITES",
    // stmt_dev only: the host form of the mask words (the Dev-vs-Host proof byte reference).
    "ZKML_MSC_EFFS_HOST",

    "ZKML_HIDE",
    // WHERE THE HIDING PAD'S ENTROPY COMES FROM: a path to a seed file, or
    // nothing. S for a privacy reason rather than an arithmetic one: no byte of
    // the statement, the transcript or the `.zkp` moves with it, but with it set
    // the pad is DERIVABLE, so one commitment is REUSED across proofs and the
    // `k <= K_MAX_OPENINGS` budget becomes a LIFETIME one, counted on disk
    // (`zkml_proto::hide_seed`). That is what a registration publishes and what
    // `ModelExpectation`'s `Registered` pin mode recognises; unset when a
    // registration was intended, every root is fresh and the auditor refuses
    // `hiding.weights`.
    "ZKML_HIDE_SEEDS",
    // A MASK CLASS SWITCHED OFF in a private (mode 7) proof (`src/skel/mask_audit.rs`): it removes
    // derivations, rounds or openings masks from the proof, so a wrong setting changes what is
    // proven. S, not `.`. Refused by name unless DEV_ROW=1 and the proof is private; the run is
    // the mask-audit control and never a row of record.
    "ZKML_MASK_CLASS_OFF",
    // WHERE THE LIFETIME OPENING LEDGER LIVES: an ABSOLUTE directory, or
    // nothing. S for the same privacy reason: it is the shared state that makes
    // `k <= K_MAX_OPENINGS` a budget across PROCESSES, and past `K` openings of
    // one hiding commitment the queried-column accumulation resumes, which is
    // the model-extraction channel the pad exists to close. Unset is a REFUSAL
    // to open a registered commitment and not a default, because charging
    // nowhere is not a weaker budget but the absence of one. It used to be
    // derived: `parent(ZKML_HIDE_SEEDS)/.zkml-opens`: while the pad is keyed
    // by the seed's CONTENT, so two copies of one seed produced identical roots
    // and kept two independent counters.
    "ZKML_HIDE_LEDGER",

    "ZKML_REGISTERED_MR14",
    "ZKML_REG_HW_DIR",
    "ZKML_REG_KEY_FILE",
    "ZKML_REG_LEDGER_DIR",
    // Which argument runs, and in what shape.
    "ZKML_OPERAND_GROUPS",
    "ZKML_ATTN_BATCH",
    "ZKML_LOGUP_CAST",
    // WHETHER THE LOGITS ROWS ARE COMMITTED
    // (`zkml_reduction::committed_logit_row`). S and not C: the `R` plaintext
    // rows leave the wire, a commitment + a range lookup + one opening replace
    // them, the transcript absorbs a root where a tensor was, and what an
    // accepting verifier establishes moves: the index tie stops being a
    // plaintext comparison and becomes a committed lookup.
    "ZKML_COMMITTED_LOGIT_ROW",
    // WHETHER THE ROW SCALES ARE COMMITTED (`zkml_reduction::committed_rowscale`).
    // S and not C: the `(2L+1)·S` plaintext vectors leave the wire and a
    // commitment + one opening replace them, so the proof SHAPE, the transcript
    // (root-for-vector at `2L+1` absorbs) and the wire bytes all move: and so
    // does what an accepting verifier establishes, since the positivity /
    // dyadicity screen does not survive commitment.
    "ZKML_COMMITTED_ROWSCALE",
    "ZKML_REQUANT_ITERS",

    "ZKML_REQUANT_HEAD_DOMAIN",
    "ZKML_OZAKI",
    "ZKML_OZAKI_GRAD",
    "ZKML_OZAKI_GPU",
    "ZKML_INFERENCE_FOLD_HEAD",
    "ZKML_BATCH",
    "ZKML_BATCH_REVEAL",
    // The one that must never be honoured on a sound path: it stubs every
    // O(2^n) mirror with ZEROS.
    "ZKML_TIMING_ONLY",
    // PROTOCOL VERSION selectors. Both are read by prover and verifier, absorbed
    // into no transcript, and change the proof SHAPE; a run at version 0 and a
    // run at version 1 are proving different protocols, and the artefact does
    // not say which. (`cast::committed_cast_version`,
    // `rowscale_certify::rowscale_cert_version`.)
    "ZKML_COMMITTED_CAST",
    "ZKML_ROWSCALE_CERT",

    "ZKML_COMMITTED_WIDE_EXP",

    "ZKML_COMMITTED_REQUANT",

    "ZKML_REQUANT_FTREE",

    "ZKML_CAST_FTREE",

    "ZKML_WEXP_FTREE",
    // ONE α: and therefore ONE fraction-tree TABLE SIDE: for every causal
    // block of every head in a layer, instead of one per block. `B = 4 × 32 =
    // 128` at reference, so the table side is paid 16× per proof instead of
    // 2 048×. S-class for the same reason as the flag above and one more: it
    // changes what an accepting verifier ESTABLISHES, from a per-block statement
    // at `(N_b + |table|)/p²` to a UNION statement over the layer at
    // `(Σ_b N_b + |table|)/p²`. Needs `ZKML_WEXP_FTREE=1` (the LogUp arm has no
    // table side to share) and is inert without `ZKML_COMMITTED_WIDE_EXP=1`. On
    // the wire since `wire::VERSION` 24.
    // (`committed_wide_exp::wexp_shared_alpha_on`.)
    "ZKML_WEXP_SHARED_ALPHA",

    "ZKML_WEXP_FUSED",
    // The MLP's SiLU gather. A protocol VERSION, 0/1/2, not a boolean: 1 swaps
    // the witness gather table (whose `inputs` ARE the pre-activations) for the
    // 255-row derived one plus a cast on `gate`; 2 additionally replaces the
    // `perm` reveal with a committed LogUp anchored on a Ligero commitment of
    // `silu`. Same contract as the three above: read by prover and verifier, in
    // no transcript, and it changes the proof SHAPE (`MlpHalfProof::gate_cast`
    // and `::gate_logup`). It also moves what the STATEMENT reveals: the
    // `mlp_table_inputs`/`_outputs` arrays go from `2·s·d_ff` field elements to
    // 255 rows, and `perm` narrows to one byte and then disappears. Never quote
    // a proof size across it.
    // (`resident::mlp::sound::committed_mlp_lookup_version`.)
    "ZKML_COMMITTED_MLP_LOOKUP",
    // The MLP operand edge. Off, `cast_reduce_blocked` publishes every element of
    // the SwiGLU product and `out = h_op·Wdown` recovers `Wdown` from it. On, one
    // Design L instance at the tensor frac over a pre-shifted buffer, between two
    // public per-block `rowscale` calls. Same contract as the four above: read by
    // prover and verifier, in no transcript, and it changes the proof SHAPE
    // (`MlpHalfProof::h_committed`). Never quote a proof size across it.
    // (`resident::mlp::sound::committed_mlp_h_on`.)
    "ZKML_COMMITTED_MLP_H",

    "ZKML_COMMITTED_BF16",
    // **THE PROMPT LEAVES THE STATEMENT** (`wire::VERSION` 19). On,
    // `SoundInferenceStatement::token_ids` is `None`, the head absorbs no ids and
    // the embedding GATHER becomes the strictly weaker MEMBERSHIP argument
    // ("every row of `x0` is SOME row of the table"). It is the clearest S-class
    // knob in this list: a run with it on and a run with it off PROVE DIFFERENT
    // STATEMENTS about the same execution. Unlike the family flags above it is
    // the PROVER'S ALONE: the auditor derives the arm from the statement's own
    // `Option`, never from its shell: and it requires `ZKML_HIDE` to include
    // `x0` (the prover asserts, `shape_ok` refuses).
    // (`zkml_proto::resident::embed_scatter_sound::private_prompt`.)
    "ZKML_PRIVATE_PROMPT",
    // The auditor's soundness FLOOR, written into the expectation file that
    // `zkml_verify_file` then checks a proof against. Lowering either lowers
    // what is demanded, which is a change to the statement the auditor accepts.
    "ZKML_MIN_PCS_QUERIES",
    "ZKML_MIN_SOUNDNESS_EPOCH",
    // The TRAINING step being proven: the optimiser hyperparameters and the
    // fixed-point grids the update is carried out on.
    "ZKML_LR",
    "ZKML_STEPS",
    "ZKML_MASTER_FRAC",
    "ZKML_SOFTMAX_FRAC",
    "ZKML_W_EXP",

    "ZKML_FIXTURE_UNSIGNED",
    "ZKML_FIXTURE_W_EXP",

    "ZKML_BENCH_TAMPER_WPRIME",
    "ZKML_BENCH_JOINS",
    // Retired name of `ZKML_STMT_DESIGN`: a set value exits 2.
    "ZKML_SKEL",
];

const C_CLASS_VARS: &[&str] = &[
    // The `ZKML_RIW` invariant check: re-run the whole `R`-step greedy loop in a
    // FRESH pipeline, the old way, and assert the fed window and the response are
    // identical. It is what says that sharing the prover's `GpuPipeline`: which
    // is what run-is-witness does: changed nothing about the forward. Costs `R`
    // extra forwards and changes no output; a debug knob, not a product path.
    "ZKML_RIW_CHECK",
    // C2' opening rounds with the weight and fold out of the cell loop (k_vround_bf,
    // k_f3_round_l on sm_90): the same field values, only kernel time moves.
    "ZKML_C2P_VBF",

    "ZKML_KV_GEN",

    "ZKML_GEN_ONLY",

    "ZKML_QDRAFT_CACHE",

    "ZKML_LAZY_MIRROR",

    "ZKML_POISON_ABSENT",

    "ZKML_CKPT",

    "ZKML_SPILL_LAYERS",
    // The profiler. Not free at real dims, and it is the reason a leaf table
    // exists at all: a run with it and a run without it are different runs.
    "ZKML_PROFILE",

    "ZKML_RSS_MS",
    // The fs_trace build's transcript event log (path). Not in a shipping build; moves no byte.
    "ZKML_FS_TRACE",

    "ZKML_NVTX",
    // ---- witness GEMM engine: arms pinned bit-identical, prices differ ----
    // Forces the field engine over the integer scan. Both arms are pinned equal
    // by `witness_gemm_integer_arm_is_bit_identical`; only the price differs.
    "ZKML_WITNESS_FIELD_GEMM",
    // `0` -> the naive WMMA kernel, anything else -> `cublasGemmEx(int8)`. Read
    // by `cuda/ozaki_int8_gemm.cu`, i.e. only under `--features cuda_kernels`.
    "ZKML_OZAKI_CUBLAS",
    "ZKML_OZAKI_CHUNK",
    // A PERFORMANCE HINT, in `ozaki_grad`'s own words: the recombine unscales
    // exactly either way and both arms carry the same `fs_prover`. It changes
    // the limb count, i.e. the launch count, i.e. `res.witness_gemm`.
    "ZKML_OZAKI_SCALES",

    "ZKML_OZAKI_STATS",

    "ZKML_OZAKI_HEAD",
    "ZKML_WEXP_SKIP_DEAD_FOLD",
    "ZKML_CCL_WVALS_PAR",
    "ZKML_FWD_MAP_PAR",
    "ZKML_FWD_LAZY_EXP",
    // Picks the constant-flow wide-exp kernel: the same bytes, another price.
    "ZKML_1TO1_A8_WEXP_CF",
    "ZKML_FWD5_REQ",
    "ZKML_FWD5_LEAN",
    "ZKML_FWD5_MARGINS",
    "ZKML_WF_ACC_PRIV",
    // Constant-flow GPU forward helpers (hedge, outbits, pre_edge, tail, attn requant).
    "ZKML_FWD_HEDGE_CF",
    "ZKML_OZAKI_POOL_MIB",
    "ZKML_OZAKI_POOL_MAX_BLOCK_MIB",
    "ZKML_OZAKI_POOL_MIN_FREE_MIB",
    // ---- device dispatch ----
    "ZKML_GPU_RESIDENT",
    "ZKML_GPU_XFER_PINNED",
    "ZKML_GPU_BATCH_SUMCHECK",
    "ZKML_GPU_OPERAND_BUILD",
    "ZKML_GPU_RESTRICT_BATCH",
    "ZKML_GPU_REVEAL",
    "ZKML_GPU_PAR_FLAT",
    "ZKML_GPU_MIN_SCALARS",
    "ZKML_FTREE_GPU",
    "ZKML_FTREE_GPU_MIN",
    "ZKML_FTREE_ZEROCOPY",
    "ZKML_WEXP_COMMIT_GPU",
    "ZKML_CAST_COMMIT_GPU",
    "ZKML_REQUANT_COMMIT_GPU",
    "ZKML_GPU_ZC_TAIL",
    "ZKML_GPU_ZC_TAIL_MIN",
    "ZKML_OZAKI_FIXED",
    "ZKML_KERNEL_GEOM",
    "ZKML_NTT16",
    "ZKML_1TO1_K2",
    "ZKML_1TO1_K3",
    "ZKML_1TO1_K4",
    "ZKML_1TO1_K5",
    "ZKML_1TO1_A1A",
    "ZKML_1TO1_A1B",
    "ZKML_1TO1_A1C",
    "ZKML_1TO1_A2A",
    "ZKML_1TO1_A2B",
    "ZKML_1TO1_A2C",
    "ZKML_1TO1_A3",
    "ZKML_1TO1_A4",
    "ZKML_1TO1_A5",
    "ZKML_1TO1_A6",
    "ZKML_1TO1_A7",
    "ZKML_1TO1_A8",
    "ZKML_1TO1_WF",
    "ZKML_1TO1_WFA",
    "ZKML_FWDMOD",
    "ZKML_FWDMOD_COMPARE",
    "ZKML_1TO1_ALL",
    "ZKML_1TO1_GATE",
    "ZKML_1TO1_SLAB",
    "ZKML_1TO1_SLAB_BYTES",
    "ZKML_S2_A1",
    "ZKML_S2_A2",
    "ZKML_S2_A3",
    "ZKML_ARENA_MAX_BYTES",
    // Whether a host fallback is a FAILURE. Does not change a result; decides
    // whether the run that produced it was allowed to be a host run.
    "ZKML_REQUIRE_RESIDENCY",
    // BUILD-time (see [`BUILD_TIME_FLAGS`]): which `-arch` `nvcc` compiled for.
    // `all-major` cannot compile the WMMA kernel at all, so the binary this was
    // unset for is a different binary, not a different run.
    "ZKML_CUDA_ARCH",
    // ---- host tiling / parallel thresholds ----
    "ZKML_GEMM_BLOCK",
    "ZKML_HOST_PAR_CONV",
    "ZKML_PAR_MIN",
    "ZKML_SC_PAR_MIN",
    "ZKML_WEXP_WITNESS_PAR",
    "ZKML_CREQ_WITNESS_PAR",
    // Transcript `update` granularity. Pinned image-neutral by
    // `the_block_size_does_not_move_the_image`; it moves only the staging cost.
    "ZKML_ABSORB_BLOCK",
    "ZKML_COMMIT_BATCH_MB",

    "ZKML_MEM_BUDGET_GIB",
    "ZKML_SKIP_PREFLIGHT",

    "ZKML_NATIVE_MS",
    "ZKML_NATIVE_BF16_MS",
    "ZKML_FIELD_OPS_PER_SEC",
    // Skel full path: new arguments on the AK3 device prover (same bytes).
    "ZKML_C3_DEV",
    // Skel full path: P2 exp witness built on the device (same bytes).
    "ZKML_WIT_DEV",
    // AK3 FT batches: per-tree leaves and in-place folds from this many bytes.
    "ZKML_C3_FT_LAZY_MIN",
    // Skel full path, version 4: B1 and MLP-half site staging without dead host work.
    "ZKML_V4STAGE",
    // Skel full path, open profile: the requant witness built and kept on the device (same bytes).
    "ZKML_REQDEV",
    // Skel full path: cast limbs and atoms of the AK3 prover come from the device witness twin.
    "ZKML_P2GPU",
    // Cast witness {w, code} of the sites made on the device.
    "ZKML_WITDEV",
    // Device allocation cache and proof arena (`cuda/1to1/s2pool.cu`); bytes unchanged.
    "ZKML_DEVPOOL",
    "ZKML_DEVPOOL_ARENA",
    "ZKML_DEVPOOL_ARENA_MIN_MIB",
    "ZKML_DEVPOOL_BT4",
    "ZKML_DEVPOOL_FENCE",
    "ZKML_DEVPOOL_KEEP_SEGS",
    "ZKML_DEVPOOL_MAX_MIB",
    "ZKML_DEVPOOL_POISON",
    "ZKML_DEVPOOL_RESERVE_MIB",
    "ZKML_DEVPOOL_SCRUB_FREE",
    "ZKML_DEVPOOL_SEG_MIB",
    "ZKML_DEVPOOL_TRACE",
    // Test poison of the AK3 pooled and fresh blocks; bytes unchanged.
    "ZKML_AK3_POISON",
    // Test poison of the Ozaki operand-plane GEMM output; bytes unchanged.
    "ZKML_OZAKI_POISON",
    // The host B1 build is skipped on the layers P2GPU takes the device B1 columns for.
    "ZKML_WITDEV_B1SKIP",
    // The host witness of a non-B1 cast site is not made when P2GPU's twin takes the device one.
    "ZKML_WITDEV_HOLD",
    // Early free of forward witness buffers before p_finish (device memory only; bytes unchanged).
    "ZKML_MEMP_FREE",
    // The smax column of a held exp witness stays on the device (no host copy); bytes unchanged.
    "ZKML_SMAXDEV",
    // Constant-flow GPU form-B1 mlp.h staging on P2GPU device layers; bytes unchanged.
    "ZKML_B1_DEV",
    // Constant-flow GPU C2' Y commits and device Montgomery-to-canonical cells; bytes unchanged.
    "ZKML_P2C_DEV",
    // Pool size of `zkml_verify_file` only (default 1, the verify of record); same checks, same verdict.
    "ZKML_VERIFY_THREADS",
];

pub fn flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
}

/// [`flag`] with the OPPOSITE resting state: unset is ON, and a set value is
/// read exactly as [`flag`] reads it (`=0` and `=` are OFF). For the few knobs
/// whose default is the new behaviour and whose `=0` is the A/B arm
/// (`ZKML_RIW`). Not a presence test: `=0` turns it OFF: which is why it is
/// spelled here once rather than as `var_os(..).is_none() || flag(..)` at a
/// call site, where the presence-only gate cannot tell the two apart.
pub fn flag_default_on(name: &str) -> bool {
    match std::env::var_os(name) {
        None => true,
        Some(_) => flag(name),
    }
}

/// `ZKML_WIT_DEV`: unset or `0` is 0 (off), `1` is the device build from the
/// port's scores, `2` is K-ATTN's FFI (1 call for all heads); anything else is
/// refused by name (never a silent off).
pub fn wit_dev_mode() -> u8 {
    match std::env::var("ZKML_WIT_DEV") {
        Err(std::env::VarError::NotPresent) => 0,
        Ok(v) if v == "0" => 0,
        Ok(v) if v == "1" => 1,
        Ok(v) if v == "2" => 2,
        v => panic!("ZKML_WIT_DEV accepts only unset, 0, 1 or 2; got {v:?}"),
    }
}

/// The startup screen of `ZKML_FWD_LAZY_EXP`: it needs `ZKML_WIT_DEV=2`.
pub fn fwd_lazy_exp_refusal(flag: bool, wit_dev: u8) -> Option<&'static str> {
    (flag && wit_dev != 2).then_some(
        "ZKML_FWD_LAZY_EXP=1 needs ZKML_WIT_DEV=2: the host exp witness reads the exp mirror",
    )
}

/// `ZKML_WIT_DEV` is on (1 or 2).
pub fn wit_dev_flag() -> bool {
    wit_dev_mode() != 0
}

const PRESENCE_ONLY_FLAGS: &[&str] = &[
    // `"0"` IS A LEGITIMATE VALUE, so this one cannot join `flag`. The value is
    // a block spec `"i,j"` parsed at `src/backend.rs:95`, where a bare `"0"`
    // parses to `jb = 0` and is clamped to 1: a real, if silly, tiling. The two
    // reads at `src/matmul.rs:1960,2004` are `is_err()` PRECONDITIONS of gates
    // whose subject is the DEFAULT spec ("this probe describes the DEFAULT block
    // spec"); any setting at all, `0` included, means the default is not in
    // force, so presence is exactly the right question there.
    "ZKML_GEMM_BLOCK",
    // A RETIRED name: any value, `0` included, is refused by name (`ak3_mem.rs`).
    "ZKML_AK3_POOL_GIB",
    // Presence says a statement manifest is in force (weights.rs digest thread).
    "ZKML_STMT_MANIFEST",
    // stmt_dev control: any value, `0` included, zeroes every masked-sc atom.
    "ZKML_MSC_ATOMS_FORCE0",
    // stmt_dev control: any value, `0` included, takes the host form of the mask words.
    "ZKML_MSC_EFFS_HOST",
    // Any value, `0` included, is a known seed source: refused at 0xF6 (`skel/attempt.rs`).
    "ZKML_TEST_SEED_HEX",

    "ZKML_REGISTERED_MR14",
];

const POLARITY_FLIPPED_2026_09_03: &[&str] = &[
    "ZKML_BATCH_PROFILE",
    "ZKML_BATCH_REVEAL_PROBE",
    "ZKML_CAST_HIST",
    "ZKML_CKPT",
    "ZKML_DM_VARS",
    "ZKML_EXP_TRACE",
    "ZKML_FAITHFUL_TRACE",
    "ZKML_FC_FOLDONLY",
    "ZKML_FC_QUICK",
    "ZKML_FIXTURE_UNSIGNED",
    "ZKML_FRAC_PROBE",
    "ZKML_FRAC_TRACE",
    "ZKML_HEAD_SCALE_DEBUG",
    "ZKML_INFERENCE_FOLD_HEAD",
    "ZKML_LAZY_MIRROR",
    "ZKML_MEASURE_CALIB",
    "ZKML_MEASURE_COMMIT",
    "ZKML_NATIVE_MS",
    "ZKML_OPERAND_GROUPS",
    "ZKML_OZAKI",
    "ZKML_OZAKI_GRAD",
    "ZKML_OZAKI_SCALES",
    "ZKML_OZAKI_STATS",
    "ZKML_PROBE_BIG",
    "ZKML_PROFILE",
    "ZKML_RSQRT_TRACE",
    "ZKML_RUN_WALL_IS_EXPECTED",
    "ZKML_SILU_BF16",
    "ZKML_SKIP_PREFLIGHT",
    "ZKML_SPINE_BIG",
    "ZKML_TIMING_ONLY",
    "ZKML_WEXP_DELTA_CENSUS",
];

/// Read by `build.rs`, i.e. when the BINARY was compiled. The value in the
/// running process's environment is inert, so printing it plain would be a
/// second way to mislead; the block says so instead.
const BUILD_TIME_FLAGS: &[&str] = &["ZKML_CUDA_ARCH"];

#[cfg(test)]
const DOC_ONLY_ENV_VARS: &[(&str, &str)] = &[
    (
        "ZKML_GPURES_TXC",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_REGISTERED",
        "wildcard prefix `ZKML_REGISTERED_*` in `tests/f2_registered_oend_live_tests.rs` doc \
         comment referring to `ZKML_REGISTERED_MR14` (D-30E).",
    ),
    (
        "ZKML_GPURES_C2PD",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_CLOG",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_END",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_HEAD",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_P2",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_P4",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_PORT",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_SEAL",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_GPURES_T",
        "declared by the GR-1 interfaces (src/gpu1to1/gpures/mod.rs) as a step name of the \
         GPU-resident layer prover; no code reads it yet, the wiring lands with GR-11.",
    ),
    (
        "ZKML_PCS_HIDE",
        "Retired. The hiding policy is now in the statement.",
    ),
    (
        "ZKML_GKR_MLP",
        "Retired with the old MLP spine.",
    ),
    (
        "ZKML_REQUANT_ONLY",
        "Retired with the legacy matrix prover.",
    ),
    (
        "ZKML_X",
        "not a knob: the METAVARIABLE this module's own doc comments use when they describe the \
         scan (\"a quoted `\\\"ZKML_X\\\"` literal\"). Ditto `ZKML_Y`. The read-scan skips `///` \
         and `//!` lines precisely so prose cannot vouch for itself, which is what surfaced \
         these two — they were previously counted as READS of themselves.",
    ),
    ("ZKML_Y", "see `ZKML_X`: the second metavariable of the same sentence."),
    (
        "ZKML_PAD_FFN",
        "Reserved, not an active flag.",
    ),
];

/// `(run target, the spelling it READS, the spelling it does NOT)` for the three
/// doubly-spelled shape knobs. Only the MINORITY side is listed: every target
/// absent from this table reads `ZKML_D_FF_VARS` / `ZKML_D_MODEL_VARS` /
/// `ZKML_HEAD_VARS`, so a stanza pairing one of those with the other spelling is
/// setting a variable nothing reads and the shape falls back to a DEFAULT.
///
/// It is not a family split: `toy_model::dims_from_env` reads the SHORT
/// `ZKML_FF_VARS` but the LONG `ZKML_D_MODEL_VARS`, which is precisely why
/// "it's the toy binary, use the short names" is the wrong mental model and a
/// table is the right one. Each row was read off the target's own
/// `dims_from_env` / `env_usize` calls.
///
/// Guarded by `a_runbook_stanza_spells_the_shape_knobs_its_own_binary_reads`.
#[cfg(test)]
const SHAPE_SPELLING: &[(&str, &str, &str)] = &[
    ("zkml_prove_to_file", "ZKML_FF_VARS", "ZKML_D_FF_VARS"),
    ("zkml_expect_from_model", "ZKML_FF_VARS", "ZKML_D_FF_VARS"),
    ("zkml_verify_file", "ZKML_FF_VARS", "ZKML_D_FF_VARS"),
    ("zkml_train_run_prove", "ZKML_FF_VARS", "ZKML_D_FF_VARS"),
    ("stark_train_model_bench", "ZKML_FF_VARS", "ZKML_D_FF_VARS"),
    ("stark_train_model_bench", "ZKML_DM_VARS", "ZKML_D_MODEL_VARS"),
    ("resident_faithful_model_bench", "ZKML_D_HEAD_VARS", "ZKML_HEAD_VARS"),
];

/// The trailing warning a flag's line carries, or `""`. `v` is the value as the
/// process sees it, or `None` when unset.
fn env_note(k: &str, v: Option<&str>) -> &'static str {
    if BUILD_TIME_FLAGS.contains(&k) {
        "   [build-time: read by build.rs when this BINARY was compiled; the value in \
         THIS run's environment is inert]"
    } else if PRESENCE_ONLY_FLAGS.contains(&k) {
        "   [presence-only: at least one read tests only whether it is SET, so 0 and the \
         empty string mean ON]"
    } else if k == "ZKML_KV_GEN" && v.is_some_and(|v| !v.is_empty() && v != "0") {

        "   [!! ZKML_KV_GEN=1 is heuristic. A token mismatch can cause refusal. Default is OFF.]"
    } else if v == Some("0") && POLARITY_FLIPPED_2026_09_03.contains(&k) {
        // The loud half of the transition. See `POLARITY_FLIPPED_2026_09_03`.
        "   [!! Explicit 0 disables this option.]"
    } else {
        ""
    }
}

/// One line of the block. `!` marks a flag that does not mean what its value
/// looks like: see [`env_note`].
fn print_env_line(class: char, k: &str) {
    let set = std::env::var(k).ok();
    let note = env_note(k, set.as_deref());
    let bang = if note.is_empty() { ' ' } else { '!' };

    let v = set
        .or_else(|| profile_supplied(shell_profile()?, k))
        .unwrap_or_else(|| "<unset>".into());
    println!("  {class}{bang} {k}={v}{note}");
}

/// The profile this SHELL names, or `None`: see [`print_env_line`] for why it
/// is parsed here rather than resolved.
fn shell_profile() -> Option<zkml_verifier::profile::Profile> {
    let v = std::env::var(crate::privacy_profile::PROFILE_VAR).ok()?;
    zkml_verifier::profile::Profile::from_name(&v)
}

/// What `p`'s bundle supplies for `k`, rendered so a reader can tell it from a
/// value someone typed. `None` when the profile leaves `k` alone.
fn profile_supplied(p: zkml_verifier::profile::Profile, k: &str) -> Option<String> {
    let d = p.default_for(k);
    (!d.is_empty()).then(|| format!("{d}  (from {}={})", crate::privacy_profile::PROFILE_VAR, p.name()))
}

pub fn print_zkml_env() {
    println!(
        "---- ZKML ENV (S = a wrong setting changes WHAT IS PROVEN; C = changes COST ONLY, \
         so this run is NOT comparable to one with a different C; ! = read the bracket) ----"
    );
    for k in S_CLASS_VARS {
        print_env_line('S', k);
    }
    for k in C_CLASS_VARS {
        print_env_line('C', k);
    }
    let mut rest: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .filter(|k| {
            k.starts_with("ZKML_")
                && !S_CLASS_VARS.contains(&k.as_str())
                && !C_CLASS_VARS.contains(&k.as_str())
        })
        .collect();
    rest.sort();
    for k in rest {
        print_env_line('.', &k);
    }

    println!("  .  RAYON_NUM_THREADS={}", std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "<unset>".into()));
    println!("---- end ZKML ENV ----");
}

/// Name of the one-shot marker of the huge-page re-exec of `zkml_verify_file` (not a `ZKML_` knob: it is set by the
/// binary on itself, never by a caller, and it changes nothing but whether the binary execs a 2nd time).
pub const THP_REEXEC_MARK: &str = "FASR_VERIFY_THP_REEXEC_DONE";

/// The `GLIBC_TUNABLES` value for the huge-page re-exec, or `None` when the process must NOT re-exec: the one-shot
/// marker is set (a loader that strips `GLIBC_TUNABLES`, as for a setuid or file-capability binary, would otherwise
/// exec forever), or the caller already set any `glibc.malloc.hugetlb` value (`=0` turns the hint off and is
/// respected). Pure: memory placement only, no check, transcript or value depends on it.
pub fn thp_reexec_tunables(current: &str, marker_set: bool) -> Option<String> {
    const HINT: &str = "glibc.malloc.hugetlb=1";
    if marker_set || current.contains("glibc.malloc.hugetlb") {
        return None;
    }
    Some(if current.is_empty() { HINT.to_string() } else { format!("{current}:{HINT}") })
}

pub const WORKER_STACK_BYTES: usize = 32 * 1024 * 1024;

/// **Entry points only.** Build the global rayon pool sized to
/// [`effective_cpu_quota`], with the large worker stacks the nested-parallel
/// MSM requires, and print a one-line provenance notice:
///
/// ```text
/// rayon pool = 16 (cgroup quota)
/// ```
///
/// Idempotent and best-effort: if some other code already built the global
/// pool, that pool is kept and the notice reports what actually exists, not
/// what we wanted. Call this as the FIRST statement of `fn main`, before any
/// other rayon use: even `rayon::current_num_threads()` instantiates the
/// default pool and locks in the host-sized thread count.
///
/// Also records the run's `ZKML_*` environment ([`print_zkml_env`]).
///
/// Returns the budget it computed, for callers that want to log it further.
pub fn init_rayon_pool() -> CpuBudget {
    print_zkml_env();
    let budget = effective_cpu_quota();
    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(budget.threads())
        .stack_size(WORKER_STACK_BYTES)
        .build_global()
        .is_ok();
    if built {
        println!("rayon pool = {} ({})", budget.threads(), budget.source());
    } else {
        // Someone got there first. Report the truth, and say so.
        println!(
            "rayon pool = {} (pre-existing pool; {} would have asked for {})",
            rayon::current_num_threads(),
            budget.source(),
            budget.threads()
        );
    }
    budget
}
