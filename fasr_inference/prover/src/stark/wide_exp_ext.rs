use crate::goldilocks::{challenge_goldilocks2, Goldilocks, Ext};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::wide::{self, pow2};
use crate::wide_exp::{score_deltas, WideExpConfig, WideExpTables};
use rayon::prelude::*;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub use zkml_reduction::stark::wide_exp_ext::*;

fn smax_panic(cfg: &WideExpConfig) -> String {
    format!(
        "witness s_max must be an exact dyadic at cfg.frac_bits={} of magnitude < 2^{MAX_SMAX_BITS}; \
         a ~2^63 magnitude means the scores are not dyadics at the declared frac (see `witness_deltas`)",
        cfg.frac_bits
    )
}

/// The public (masked) scaled scores reconstructed from the revealed deltas:
/// `scaled_i = s_max - delta_i·2^-frac` (exact, = the real scaled).
/// Panics on an out-of-budget delta (the prover's own witness must be in budget).
pub fn scaled_public(s_max: B, rho: &[i64], cfg: &WideExpConfig) -> Vec<B> {
    check_witness_deltas(rho, rho.len(), None, cfg);
    scaled_from_deltas(s_max, rho, cfg.frac_bits)
}

fn check_witness_deltas(rho: &[i64], cols: usize, mask: Option<usize>, cfg: &WideExpConfig) {
    assert!(
        rhos_in_budget(rho, cols, mask, cfg),
        "witness deltas exceed the budget (must be < 2^{}): either the scores are not exact \
         dyadics at the declared cfg.frac_bits={} (size the WideExpConfig from the data's own \
         fractional scale, as `resident::model::faithful` does with `field_finest_frac`), or the \
         score span genuinely exceeds the budget",
        delta_budget_bits(cfg), cfg.frac_bits
    );
}

/// Prover: reduce a claim on the unnormalized exp vector to a claim on the
/// (masked) scaled scores. `scaled` is the witness masked-scaled vector (exact
/// dyadic at `tables.cfg.frac_bits`).
pub fn prove_wide_exp_chained_ext(
    scaled: &[B],
    n_vars: usize,
    tables: &WideExpTables<B>,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, WideExpChainedProofExt) {
    assert_eq!(scaled.len(), 1usize << n_vars);
    assert_eq!(exp_claim.point.len(), n_vars, "exp claim arity");
    let cfg = tables.cfg;
    let (s_max, deltas) = score_deltas(scaled, &cfg);
    // Single row, no causal mask: the residual IS the delta.
    let rho: Vec<i64> = deltas.iter().map(|&d| d as i64).collect();
    assert!(smax_ok(s_max, &cfg), "{}", smax_panic(&cfg));
    let sc_pub = scaled_public(s_max, &rho, &cfg); // also enforces the delta budget
    absorb(transcript, tables, s_max, &rho);
    let point = post_reveal_point(transcript, n_vars);

    let e_pub = exp_public(&rho, tables).expect("the prover's own wide-exp tables are well-formed");
    debug_assert_eq!(
        eval_base_at_ext(&e_pub, &exp_claim.point),
        exp_claim.value,
        "witness exp must match the incoming exp claim"
    );
    let scaled_claim = EvalClaim { value: eval_base_at_ext(&sc_pub, &point), point };
    (scaled_claim, WideExpChainedProofExt { s_max, rho })
}

/// Prover: reduce a claim on the unnormalized exp MATRIX (`2^n_row_vars` query
/// rows × `2^n_col_vars` keys) to a claim on the (masked) scaled scores.
pub fn prove_wide_exp_matrix_ext(
    scaled: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    tables: &WideExpTables<B>,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, WideExpMatrixProofExt) {
    assert_eq!(
        exp_claim.point.len(),
        n_row_vars + n_col_vars,
        "exp claim arity"
    );
    // `None`: the matrix door serves the sites with NO causal mask (the LM
    // head / CE softmax, the decode row, the training backward). The resident
    // attention cover calls `prove_wide_exp_block_ext` directly with its block's
    // `row_lo`.
    let (claim, proof) =
        prove_wide_exp_block_ext(scaled, n_row_vars, n_col_vars, None, tables, transcript);

    #[cfg(debug_assertions)]
    {
        let e_pub = exp_public(&proof.rho, tables)
            .expect("the prover's own wide-exp tables are well-formed");
        debug_assert_eq!(
            eval_base_at_ext(&e_pub, &exp_claim.point),
            exp_claim.value,
            "exp matches claim"
        );
    }
    (claim, proof)
}

pub fn block_witness(
    scaled: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    mask: Option<usize>,
    cfg: &WideExpConfig,
) -> (Vec<B>, Vec<i64>) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    assert_eq!(scaled.len(), rows * cols);
    if let Some(r) = crate::gpu1to1_hook!(
        A1b,
        "H36:a1b.deltas",
        crate::gpu1to1::a1b_deltas::hook_block_witness(scaled, n_row_vars, n_col_vars, mask, cfg)
    ) {
        return r;
    }
    let mask_term = (1i64 << crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2) << cfg.frac_bits;
    let (s_max, rho) = crate::profile::timed("sub.wexp.deltas", || {
        let per_row: Vec<(B, Vec<i64>)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let (m, d) = score_deltas(&scaled[r * cols..(r + 1) * cols], cfg);
                let row: Vec<i64> = d
                    .iter()
                    .enumerate()
                    .map(|(c, &v)| v as i64 - if is_masked(mask, r, c) { mask_term } else { 0 })
                    .collect();
                (m, row)
            })
            .collect();
        let mut s_max = Vec::with_capacity(rows);
        let mut rho: Vec<i64> = Vec::with_capacity(rows * cols);
        for (m, d) in per_row {
            s_max.push(m);
            rho.extend(d);
        }
        (s_max, rho)
    });
    crate::profile::timed("sub.wexp.budget", || {
        assert!(s_max.iter().all(|&m| smax_ok(m, cfg)), "{}", smax_panic(cfg));
        check_witness_deltas(&rho, cols, mask, cfg);
    });
    (s_max, rho)
}

pub fn prove_wide_exp_block_ext(
    scaled: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    mask: Option<usize>,
    tables: &WideExpTables<B>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, WideExpMatrixProofExt) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    // M0-A budget bucket: "non-linearities" (the softmax exp digit argument).
    let _bkt = crate::profile::scope_cpu("bkt.nonlin.wideexp");
    crate::profile::hist("bkt.nonlin.wideexp.elems", (n_row_vars + n_col_vars) as u64, (rows * cols) as u128);
    assert_eq!(scaled.len(), rows * cols);
    let cfg = tables.cfg;
    // SUB-LEAVES. `arg.wide_exp` (the caller's key, `resident/attn/sound.rs`) is
    // already `arg.`-prefixed, i.e. a summable LEAF. Sub-keys therefore use the
    // NON-leaf `sub.` prefix: the convention `sub.commit.cpu.leafhash` and
    // `sub.vfy.tie.*` already follow: so they are reported but never added to
    // `LEAF Σ` beside their own parent. Free unless `ZKML_PROFILE=1`.
    //
    // The witness build: the parallel row loop and the mask factorisation: is
    // [`block_witness`], shared with the committed arm. Read its doc.
    let (s_max, rho) = block_witness(scaled, n_row_vars, n_col_vars, mask, &cfg);
    crate::profile::timed("sub.wexp.absorb", || {
        absorb_matrix(transcript, tables, &s_max, &rho);
    });
    let point = crate::profile::timed("sub.wexp.rho", || {
        post_reveal_point(transcript, n_row_vars + n_col_vars)
    });

    // The MASKED scaled score, mask term re-added from the index: the verifier's
    // `sc_pub` line, mirrored. Everything downstream (`causal_mask_mle`, the
    // Q·Kᵀ reduction) sees exactly the matrix it saw before the factorisation.
    let inv = pow2::<B>(-(cfg.frac_bits as i32));
    let off = mask_offset();
    let sc_pub: Vec<B> = crate::profile::timed("sub.wexp.sc_pub", || {
        (0..rows * cols)
            .into_par_iter()
            .map(|i| {
                let (r, c) = (i / cols, i % cols);
                let v = s_max[r] - signed_field(rho[i]) * inv;
                if is_masked(mask, r, c) { v - off } else { v }
            })
            .collect()
    });

    let key = if cfg!(any(feature = "cuda", feature = "cuda_kernels"))
        && point.len() >= crate::sumcheck_ext::GPU_MIN_VARS
    {
        "sub.wexp.eval.gpu"
    } else {
        "sub.wexp.eval"
    };
    let value = crate::profile::timed(key, || {
        crate::sumcheck_ext::eval_base_at_ext_multi(&sc_pub, std::slice::from_ref(&point))[0]
    });
    let scaled_claim = EvalClaim { value, point };
    (scaled_claim, WideExpMatrixProofExt { s_max, rho })
}
