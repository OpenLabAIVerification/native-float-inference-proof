use std::cell::RefCell;

use ark_ff::{One, Zero};

use super::{cv, Refused, V4Site, V4Verifier, ORACLE_BOUNDARY};
use crate::committed_logit_row::{lt_mle, LOGIT_LIMBS, LOGIT_LIMB_BITS};
use crate::fasr_next::field::ChallengeField;
use crate::goldilocks::Ext as E;
use zkml_verifier::fasr_next::is_v6zk;
use zkml_verifier::registration_v4::v6zk;

/// Tag-3 wire arm is required at exact `0xF6` private and refused at every other statement byte.
pub const NAME_ARGMAX_LC_ARM_WIRE: &str =
    "head argmax: exact 0xF6 private needs the tag-3 arm; tag 3 is exact 0xF6 only";
/// Tag-3 arm supports exactly 1 claimed response row (`R = 1`).
pub const NAME_ARGMAX_LC_R: &str = "head argmax: the tag-3 arm needs exactly 1 response row";
/// Tag-3 arm requires `t_0 < vocab <= 2^17 - 1` so at least 1 pad cell exists for `LC-z`.
pub const NAME_ARGMAX_LC_PAD: &str = "head argmax: the tag-3 arm needs t_0 < vocab <= 2^17 - 1";
/// A pad cell `v in [vocab, 2^17)` carried a nonzero logit mantissa (CC-66).
pub const NAME_ARGMAX_LC_NONZERO_PAD: &str =
    "head argmax: committed logit pad cell must be zero";
/// Tag-3 logit-row batch carries exactly 1 claim (`LC-z`).
pub const NAME_ARGMAX_LC_BATCH: &str =
    "head argmax: the tag-3 logit-row batch holds exactly 1 claim (LC-z)";
/// `LC-r` must be stashed by the head verifier exactly once before `O_end`.
pub const NAME_ARGMAX_LC_STASH: &str =
    "head argmax: LC-r was not raised exactly once before O_end";

/// Vocabulary variables of the tag-3 arm: the oracle-6 logit columns hold `2^17` cells.
pub const LC_N_VOCAB_VARS: usize = 17;
/// The pad cell `v* = 2^17 - 1`, where an honest `M` is 0 because `vocab = 128,256 <= v*`.
pub const V_STAR: usize = (1usize << LC_N_VOCAB_VARS) - 1;
/// `LC-r` has 6 terms: `M~(xi_v)`, 4 limb evaluations, and the cell `M[t_0]`.
pub const LC_R_TERMS: usize = 6;

pub fn argmax_lc_required(stmt: u8, hiding: bool) -> bool {
    is_v6zk(stmt) && hiding
}

/// `R = 1`, else [`NAME_ARGMAX_LC_R`].
pub fn r_gate(r: usize) -> Result<(), &'static str> {
    if r == 1 {
        Ok(())
    } else {
        Err(NAME_ARGMAX_LC_R)
    }
}

/// `t_0 < vocab <= 2^n_vocab_vars - 1` with `n_vocab_vars = 17`, else [`NAME_ARGMAX_LC_PAD`].
/// `vocab` is the registered tokenizer vocabulary (`128,256` at exact `0xF6`).
pub fn pad_gate(t0: usize, n_vocab_vars: usize, vocab: u64) -> Result<(), &'static str> {
    if n_vocab_vars != LC_N_VOCAB_VARS {
        return Err(NAME_ARGMAX_LC_PAD);
    }
    let cells = 1u64 << n_vocab_vars;
    if vocab == 0 || vocab > cells - 1 || (t0 as u64) >= vocab {
        return Err(NAME_ARGMAX_LC_PAD);
    }
    Ok(())
}

/// [`pad_gate`] at the argmax range of record (`ARGMAX_VOCAB_V6`, N-B7).
pub fn pad_gate_of_record(t0: usize, n_vocab_vars: usize) -> Result<(), &'static str> {
    pad_gate(t0, n_vocab_vars, v6zk::ARGMAX_VOCAB_V6)
}

/// Every pad cell `v in [vocab, 2^n_vocab_vars)` must hold 0 in the committed logit row
/// (CC-66), else [`NAME_ARGMAX_LC_NONZERO_PAD`]. Returns [`NAME_ARGMAX_LC_PAD`] on shape mismatch.
pub fn pad_cells_zero_gate(
    row: &[crate::goldilocks::Goldilocks],
    n_vocab_vars: usize,
) -> Result<(), &'static str> {
    if n_vocab_vars != LC_N_VOCAB_VARS {
        return Err(NAME_ARGMAX_LC_PAD);
    }
    let cells = 1usize << n_vocab_vars;
    let vocab = v6zk::ARGMAX_VOCAB_V6 as usize;
    if row.len() != cells || vocab == 0 || vocab >= cells {
        return Err(NAME_ARGMAX_LC_PAD);
    }
    if row[vocab..cells].iter().any(|x| !x.is_zero()) {
        return Err(NAME_ARGMAX_LC_NONZERO_PAD);
    }
    Ok(())
}

fn st(why: impl Into<String>) -> Refused {
    Refused { site: V4Site::Statement, why: why.into() }
}

fn to_gf(x: E) -> Result<cv::gf::E, Refused> {
    let mut b = vec![0u8; 8 * E::DEGREE];
    x.write_le(&mut b);
    cv::gf::E::from_bytes(&b).ok_or_else(|| st("head argmax: version 4 requires GF(p^3)"))
}

/// The public value of `LC-r`: `- lt~_{t_0}(xi_v)`. The verifier recomputes it from `(xi_v, t_0)`.
pub fn lc_r_value(xi_v: &[E], t0: usize) -> E {
    -lt_mle(xi_v, t0)
}

/// Coefficient of the `M[t_0]` cell term in `LC-r` (CC-66): `- lt~_{vocab}(xi_v)` where
/// `vocab = ARGMAX_VOCAB_V6 = 128,256`. Restricts the argmax inequality to real vocabulary
/// columns `[0, vocab)` and imposes `M[v] + D[v] = 0` on zero pad cells `[vocab, 2^17)`.
pub fn lc_r_t0_coef(xi_v: &[E]) -> E {
    if legacy_unclamped_coef() {
        return -E::one();
    }
    -crate::committed_logit_row::vocab_indicator_mle(xi_v, v6zk::ARGMAX_VOCAB_V6 as usize)
}

/// The 6 terms of `LC-r` on oracle 6, with the given `value`. `slots` is the boundary slot table of
/// the statement layout (`cv::v4::boundary_slot_table`). Each term lies in exactly 1 named slot.
pub fn lc_r_claim(
    slots: &[cv::v4::BoundarySlot],
    xi_v: &[E],
    t0: usize,
    value: E,
) -> Result<cv::LinClaim, Refused> {
    if xi_v.len() != LC_N_VOCAB_VARS {
        return Err(st(format!("{NAME_ARGMAX_LC_PAD}: xi_v has {} coordinates", xi_v.len())));
    }
    pad_gate_of_record(t0, xi_v.len()).map_err(st)?;
    let slot = |name: String| {
        slots
            .iter()
            .find(|s| s.name == name)
            .filter(|s| s.log_size as usize == LC_N_VOCAB_VARS)
            .ok_or_else(|| st(format!("{NAME_ARGMAX_LC_STASH}: no 17-variable slot {name}")))
    };
    let pt: Vec<cv::gf::E> = xi_v.iter().copied().map(to_gf).collect::<Result<_, _>>()?;
    let col0 = slot("logit_col_0".to_string())?;
    let mut terms = Vec::with_capacity(LC_R_TERMS);
    terms.push(cv::LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: col0.offset,
        log_size: col0.log_size,
        point: pt.clone(),
        coef: cv::gf::E::ONE,
    });
    for j in 0..LOGIT_LIMBS {
        let s = slot(format!("logit_col_{}", 1 + j))?;
        let w = cv::gf::F::reduce(1u64 << (LOGIT_LIMB_BITS as usize * j));
        terms.push(cv::LinTerm {
            oracle: ORACLE_BOUNDARY,
            offset: s.offset,
            log_size: s.log_size,
            point: pt.clone(),
            coef: cv::gf::E::from_base(w),
        });
    }
    // The cell `M[t_0]`: a log-size-0 term at `col0.offset + t_0`, coefficient
    // `- lt~_{vocab}(xi_v)` (CC-66), restricting argmax to `[0, vocab)` and clamping pads to 0.
    terms.push(cv::LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: col0.offset + t0 as u64,
        log_size: 0,
        point: Vec::new(),
        coef: to_gf(lc_r_t0_coef(xi_v))?,
    });
    Ok(cv::LinClaim { terms, value: to_gf(value)? })
}

/// What the head verifier hands to the `O_end` binder: the point `xi_v`, the response token `t_0`,
/// and the oracle-6 root of the proof that raised it (a stash of another proof never binds).
#[derive(Clone, Debug)]
pub struct LcStash {
    pub xi_v: Vec<E>,
    pub t0: usize,
    root6: Option<[u8; 32]>,
}

thread_local! {
    static STASH: RefCell<Vec<LcStash>> = const { RefCell::new(Vec::new()) };
}

/// Drop every stashed `LC-r` of this thread. The head verifier calls it at the start of every head.
pub fn reset() {
    STASH.with(|s| s.borrow_mut().clear());
}

/// Number of stashed `LC-r` claims on this thread.
pub fn stash_len() -> usize {
    STASH.with(|s| s.borrow().len())
}

/// Stash `LC-r` for [`bind_oend`], with the oracle-6 root of the installed verifier. Refuses (by
/// the stash name) when no verifier is installed: the claim could never be bound.
pub fn stash(xi_v: Vec<E>, t0: usize) -> Result<(), &'static str> {
    let root6 = crate::skel::v4drv::with(|v| Ok(v.msc_root6())).ok_or(NAME_ARGMAX_LC_STASH)?;
    STASH.with(|s| s.borrow_mut().push(LcStash { xi_v, t0, root6 }));
    Ok(())
}

/// Test-only guard-off switches: a negative test needs the control that ACCEPTS the forgery.
#[cfg(any(test, feature = "test-support"))]
pub mod test_guards {
    use std::cell::Cell;
    thread_local! {
        pub(super) static SKIP_LC_R: Cell<bool> = const { Cell::new(false) };
        pub(super) static LEGACY_UNCLAMPED_COEF: Cell<bool> = const { Cell::new(false) };
    }
    /// While alive, [`super::bind_oend`] raises no `LC-r` and reports 0 added claims.
    pub struct Guard {
        prev: bool,
    }
    impl Guard {
        pub fn skip_lc_r(on: bool) -> Self {
            Guard { prev: SKIP_LC_R.with(|c| c.replace(on)) }
        }
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            SKIP_LC_R.with(|c| c.set(self.prev));
        }
    }
    /// Failing-control mutant for CC-66: while alive, [`super::lc_r_t0_coef`] returns the legacy
    /// unclamped `-1` instead of `-lt~_{vocab}(xi_v)`, breaking honest all-negative logit rows.
    pub struct CoefGuard {
        prev: bool,
    }
    impl CoefGuard {
        pub fn legacy_unclamped(on: bool) -> Self {
            CoefGuard { prev: LEGACY_UNCLAMPED_COEF.with(|c| c.replace(on)) }
        }
    }
    impl Drop for CoefGuard {
        fn drop(&mut self) {
            LEGACY_UNCLAMPED_COEF.with(|c| c.set(self.prev));
        }
    }
}

fn skip_lc_r() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        return test_guards::SKIP_LC_R.with(|c| c.get());
    }
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

fn legacy_unclamped_coef() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        return test_guards::LEGACY_UNCLAMPED_COEF.with(|c| c.get());
    }
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

/// `O_end` binder hook for the tag-3 head argmax-LC arm (`LC-r`). Raises `LC-r` through
/// `v.lin_claim` (oracle 6, data only, not `msc_claim`) and returns the count (1) that enters
/// `n_c1b`. Exact `0xF6` private needs exactly 1 stashed claim; every other byte needs 0.
pub fn bind_oend(v: &mut V4Verifier) -> Result<usize, Refused> {
    let stmt = v.st.sb14().get(8).copied().unwrap_or(0);
    let stash = STASH.with(|s| std::mem::take(&mut *s.borrow_mut()));
    if !argmax_lc_required(stmt, v.st.hiding.weights()) {
        if stash.is_empty() {
            return Ok(0);
        }
        return Err(st(NAME_ARGMAX_LC_ARM_WIRE));
    }
    if skip_lc_r() {
        return Ok(0);
    }
    let [one] = <[LcStash; 1]>::try_from(stash).map_err(|_| st(NAME_ARGMAX_LC_STASH))?;
    if one.root6.is_none() || one.root6 != v.msc_root6() {
        return Err(st(NAME_ARGMAX_LC_STASH));
    }
    let (_, seq, layers) = v.st.shape;
    let table = cv::v4::boundary_slot_table_at(seq, layers, stmt)
        .ok_or_else(|| st(format!("{NAME_ARGMAX_LC_STASH}: no boundary slot table")))?;
    let value = lc_r_value(&one.xi_v, one.t0);
    let claim = lc_r_claim(&table, &one.xi_v, one.t0, value)?;
    debug_assert_eq!(claim.terms.len(), LC_R_TERMS);
    v.lin_claim(claim)?;
    Ok(1)
}

/// `LC-z`: the single claim of the tag-3 `logit_row_batch`, `M[0][v*] = 0` at the boolean point
/// of the entry `(0, v*)`. The value is the constant 0, never read from the wire.
pub fn lc_z_value() -> E {
    E::zero()
}

/// The point of `LC-z` for the committed message of `dims` (`point_entry(0, v*)`).
pub fn lc_z_point(dims: crate::committed_logit_row::LogitRowDims) -> Vec<E> {
    dims.point_entry(0, V_STAR)
}

/// Evaluate the left side of `LC-r` on the committed message `msg` (`R = 1`):
/// `M~(xi_v) + sum_{j<4} 2^(15 j) * d_j~(xi_v) + lc_r_t0_coef(xi_v) * M[t_0]`.
#[cfg(any(test, feature = "test-support"))]
pub fn lc_r_eval_msg(
    msg: &[crate::goldilocks::Goldilocks],
    d: crate::committed_logit_row::LogitRowDims,
    xi_v: &[E],
    t0: usize,
) -> E {
    let n = d.slot_len();
    let cells = 1usize << d.n_vocab_vars;
    let ev = |from: usize| crate::sumcheck_ext::eval_base_at_ext(&msg[from..from + cells], xi_v);
    let mut at = ev(crate::committed_logit_row::SLOT_MANTISSA * n);
    for j in 0..LOGIT_LIMBS {
        let w = crate::goldilocks::lift(crate::goldilocks::Goldilocks::from(
            1u64 << (LOGIT_LIMB_BITS as usize * j),
        ));
        at += w * ev((crate::committed_logit_row::SLOT_LIMB0 + j) * n);
    }
    at + lc_r_t0_coef(xi_v) * crate::goldilocks::lift(msg[t0])
}
