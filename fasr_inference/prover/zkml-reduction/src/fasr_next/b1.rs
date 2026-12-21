use super::field::{ChallengeField, eq_eval, interp_at};
use super::fs::{FsChain, absorb_ext};
use super::site::{self, Site, check, reject};
use super::tags::{CAST_HB1, SC_CH, SC_FINALS, SC_ROUND};
use ark_ff::{Field, One, Zero};

/// `F` and `F_lo` live in `[10, 53]` (spec 10.18 (c2)).
pub const FRAC_MIN: u32 = 10;
pub const FRAC_MAX: u32 = 53;
/// Goldilocks modulus `p`.
pub const P_GOLDILOCKS: u128 = 0xFFFF_FFFF_0000_0001;
/// Exact E-26 clip line `CLIP = 2^62 - 1` (largest cast or requant output magnitude).
pub const CLIP_E26: u128 = (1u128 << 62) - 1;
/// The exact wrap line `p - (2^62 - 1)` of the `mlp.out` field sum.
pub const WRAP_LINE: u128 = P_GOLDILOCKS - CLIP_E26;
/// Public statement constant of form B1 at frac 9 (M-FS4): the registered
/// bound on `A_down = max_j sum_k |W_down[j,k]|`, in the statement digest.
pub const A_CAP_B1: u64 = 1 << 27;
/// Public statement constant of form B1 at frac 10 (version 6 / O1): the
/// registered bound on `A_down = max_j sum_k |W_down[j,k]|`.
pub const A_CAP_B1_V6: u64 = 1 << 28;
/// Refusal text of the `mlp.out` spread screen (E-26 (1)(d)/(e), E-22 row 35).
pub const NAME_MLPH_SPREAD: &str = "mlp.out sum bound reaches the field wrap";
/// Refusal text of the `W_down` column 1-norm registration check (E-26 (1)(c)(i), M-FS4).
pub const NAME_WDOWN_NORM_CAP: &str = "W_down column norm above its cap";
/// Refusal text of the X3 lift-0 screen at statement version 4 (E-26 r5 X3-4, CC-30).
pub const NAME_X3_FRACS_DIFFER: &str = "X3 operand fracs differ at statement version 4";

/// M-FS3: true when `448 * 2^(9 + delta) * a_cap < p - (2^62 - 1)`; an
/// overflow of the product reads as not below.
pub fn mlp_out_sum_below_wrap(delta: u32, a_cap: u64) -> bool {
    let t = 9u32.checked_add(delta).and_then(|s| 1u128.checked_shl(s)).and_then(|x| x.checked_mul(448)).and_then(|x| x.checked_mul(a_cap as u128));
    t.is_some_and(below_wrap_line)
}

/// The strict compare: a product equal to the line is refused.
pub fn below_wrap_line(v: u128) -> bool {
    v < WRAP_LINE
}

/// M-FS4 registration check (E-26 (1)(c)(i)): true iff the layer's `W_down`
/// column 1-norm `a_f = max_j sum_k |W_down[j, k]|` stays within `a_cap` (`a_cap > 0`).
pub fn screen_wdown_column_norm(a_f: u64, a_cap: u64) -> Result<(), &'static str> {
    if a_cap == 0 || a_f > a_cap {
        return Err(NAME_WDOWN_NORM_CAP);
    }
    Ok(())
}

/// Prover mirror of the `mlp.out` spread screen (E-26 (1)(e), T-E26-5): runs
/// before the first absorb on the transcript and writes 0 proof bytes.
/// Under policy `0x07` (`private_profile == true`), the refusal output is the
/// exact name only (no layer index, no spread `Delta`, no frac values).
pub fn prover_mirror_mlph_spread(
    f_lo: u32,
    f: u32,
    a_cap: u64,
    private_profile: bool,
) -> Result<(), String> {
    let ok = f.checked_sub(f_lo).is_some_and(|d| mlp_out_sum_below_wrap(d, a_cap));
    if ok {
        return Ok(());
    }
    if private_profile {
        Err(NAME_MLPH_SPREAD.to_string())
    } else {
        Err(format!("{NAME_MLPH_SPREAD}: f_lo={f_lo} f={f} a_cap={a_cap}"))
    }
}

/// E-26 r5 X3-1: true iff the X3 residual operands share the same bf16 alphabet
/// frac (`xc == out_c`, lift `d = 0`), keeping `|x3| <= 2 * CLIP < WRAP`.
pub const fn x3_lift_zero_holds(xc: u32, out_c: u32) -> bool {
    xc == out_c
}

/// E-26 r5 X3-4 screen (CC-30): active strictly at statement version 4
/// (`sv == STMT_V4`); refuses when `xc != out_c` with [`NAME_X3_FRACS_DIFFER`].
/// Untouched at `STMT_V2`, `STMT_V3`, and version 6 (`0xF6`/`0xF7`).
pub const fn screen_x3_lift_zero_at(sv: u8, xc: u32, out_c: u32) -> Result<(), &'static str> {
    if sv == zkml_verifier::fasr_next::STMT_V4 && !x3_lift_zero_holds(xc, out_c) {
        return Err(NAME_X3_FRACS_DIFFER);
    }
    Ok(())
}

/// Verifier site wrapper of [`screen_x3_lift_zero_at`]: records `Site::Statement`
/// on refusal with 0 transcript events.
pub fn screen_x3_lift_zero_v4(sv: u8, xc: u32, out_c: u32) -> Option<()> {
    check(Site::Statement, screen_x3_lift_zero_at(sv, xc, out_c).is_ok())
}

/// Statement-level X3 lift-0 screen (E-26 r5 X3-4, CC-30) over a [`super::cast_exact::LayerStmt`]:
/// active strictly at `st.stmt_version() == STMT_V4` when both `X2` and `MLP_OUT`
/// cast instances are present. Derives `xc = bf16_alphabet_frac(X2.q.f)` and
/// `out_c = bf16_alphabet_frac(MLP_OUT.q.f)` from statement values only (0 transcript
/// events) and records `Site::Statement` on refusal.
pub fn screen_x3_lift_zero_stmt(st: &super::cast_exact::LayerStmt) -> Result<(), &'static str> {
    let sv = st.stmt_version();
    if sv != zkml_verifier::fasr_next::STMT_V4 {
        return Ok(());
    }
    let x2 = st.casts.iter().find(|c| c.p.kind == zkml_verifier::fasr_next::cast_kind::X2);
    let out = st.casts.iter().find(|c| c.p.kind == zkml_verifier::fasr_next::cast_kind::MLP_OUT);
    let (Some(x2), Some(out)) = (x2, out) else {
        return Ok(());
    };
    let xc = crate::committed_cast_lean::bf16_alphabet_frac(x2.p.q.f);
    let out_c = crate::committed_cast_lean::bf16_alphabet_frac(out.p.q.f);
    if check(Site::Statement, screen_x3_lift_zero_at(sv, xc, out_c).is_ok()).is_none() {
        return Err(NAME_X3_FRACS_DIFFER);
    }
    Ok(())
}
/// The B1 terms of 11.3 (e5): `lambda_1 .. lambda_11`.
pub const N_TERMS: usize = 11;
/// Values per round message in form (b) at degree 3: `s(0), s(2), s(3)`.
pub const B1_MSG: usize = 3;
/// Atoms at the final: `OH`, `w`, then `sig, v, t, l0, l1, l2, P_hi, P_lo`.
pub const N_ATOMS: usize = 10;

/// P1 ledger screens of form B1 (11.3 (e1)), after P1 and before the first
/// P2 event, each by its name.
pub fn screen_hfrac_range(f_lo: u32, f: u32) -> Option<()> {
    screen_hfrac_range_cap(f_lo, f, site::a_cap_b1())
}

/// [`screen_hfrac_range`] with the registered `A_cap` named by the caller.
pub fn screen_hfrac_range_cap(f_lo: u32, f: u32, a_cap: u64) -> Option<()> {
    check(Site::MlpHBlockFrac, f_lo >= FRAC_MIN)?;
    check(Site::MlpHFracF, (FRAC_MIN..=FRAC_MAX).contains(&f))?;
    check(Site::MlpHFracOrder, f_lo <= f)?;
    // inverted range: no spread, refused here when MlpHFracOrder is off
    check(Site::MlpHSpread, f.checked_sub(f_lo).is_some_and(|d| mlp_out_sum_below_wrap(d, a_cap)))
}

/// The statement of the DS: public values only.
pub struct B1Stmt<C> {
    /// Cell variables (block size `2^n_c`).
    pub n_c: usize,
    /// `zeta_R(n_h)`, `n_h = n_c + n_b` coordinates.
    pub zeta: Vec<C>,
    pub f: u32,
    pub f_lo: u32,
}

/// What the proof sends: rounds (`n_h` messages of [`B1_MSG`] values) and
/// the finals in the order of [`N_ATOMS`].
#[derive(Clone, Debug)]
pub struct B1DsProof<C> {
    pub rounds: Vec<Vec<C>>,
    pub finals: Vec<C>,
}

pub fn pow2<C: ChallengeField>(n: u32) -> C {
    (0..n).fold(C::one(), |a, _| a + a)
}

/// The 11 squeezes of `cast/hb1`, each its own squeeze. A term-level mutant
/// (tests) takes 1 of them as 0 after the squeeze, so the transcript stays.
pub fn squeeze_lambdas<C: ChallengeField, F: FsChain>(ch: &mut F) -> [C; N_TERMS] {
    let mut l = [C::zero(); N_TERMS];
    for x in l.iter_mut() {
        *x = C::challenge(ch, CAST_HB1);
    }
    let off = site::b1_term_off() as usize;
    if (1..=N_TERMS).contains(&off) {
        l[off - 1] = C::zero();
    }
    l
}

/// The claimed sum: `lambda_8 + lambda_9 2^F + lambda_10 + lambda_11 2^F_lo`.
pub fn claim_of<C: ChallengeField>(l: &[C; N_TERMS], f: u32, f_lo: u32) -> C {
    l[7] + l[8] * pow2::<C>(f) + l[9] + l[10] * pow2::<C>(f_lo)
}

/// The summand `G` at 1 point from `e1 = eq(zeta, x)`, `e2 = eq(zeta_hi,
/// x_hi)` and the atom values `a` (`c = 2^-n_c`).
pub fn summand<C: ChallengeField>(l: &[C; N_TERMS], c: C, e1: C, e2: C, a: &[C]) -> C {
    let (oh, w, sig, v, t) = (a[0], a[1], a[2], a[3], a[4]);
    let (l0, l1, l2, ph, pl) = (a[5], a[6], a[7], a[8], a[9]);
    let one = C::one();
    let two = one + one;
    let (k24, k48) = (pow2::<C>(24), pow2::<C>(48));
    let k224 = C::from_base(super::field::B::from(224u64));
    let z5 = (one - two * sig) * v - k224 * t - one - l0 - k24 * l1 - k48 * l2;
    e1 * l[0] * oh * (oh - one)
        + e2 * (l[1] * (oh - c)
            + l[2] * (oh * w - c * v)
            + c * (l[3] * sig * (sig - one) + l[4] * z5 + l[5] * ph * (ph - one) + l[6] * pl * (pl - one)))
        + c * (l[7] * ph + l[8] * ph * t + l[9] * pl + l[10] * pl * t)
}

/// The gate value `T0 = 2^F_lo*` of the floor form (CC-70): the gate term is off at `t = T0`.
pub const FLOOR_T0_LOG: u32 = 27;

/// The claimed sum of the floor form at exact `0xF6` (CC-70): 0 (no pointer sums).
pub fn claim_floor<C: ChallengeField>(_l: &[C; N_TERMS]) -> C {
    C::zero()
}

/// The claim of the form `floor` names: [`claim_floor`] or [`claim_of`].
pub fn claim_form<C: ChallengeField>(l: &[C; N_TERMS], f: u32, f_lo: u32, floor: bool) -> C {
    if floor { claim_floor(l) } else { claim_of(l, f, f_lo) }
}

pub fn summand_floor<C: ChallengeField>(l: &[C; N_TERMS], c: C, e1: C, e2: C, a: &[C]) -> C {
    let (oh, w, sig, v, t) = (a[0], a[1], a[2], a[3], a[4]);
    let (l0, l1, l2, u, z0) = (a[5], a[6], a[7], a[8], a[9]);
    let one = C::one();
    let two = one + one;
    let (k24, k48) = (pow2::<C>(24), pow2::<C>(48));
    let k224 = C::from_base(super::field::B::from(224u64));
    let z5 = u - k224 * t - one - l0 - k24 * l1 - k48 * l2;
    e1 * l[0] * oh * (oh - one)
        + e2 * (l[1] * (oh - c)
            + l[2] * (oh * w - c * v)
            + c * (l[3] * sig * (sig - one)
                + l[4] * (t - pow2::<C>(FLOOR_T0_LOG)) * z5
                + l[5] * ((one - two * sig) * v - u)
                + l[6] * z0))
}

/// The summand of the form `floor` names: [`summand_floor`] or [`summand`].
pub fn summand_form<C: ChallengeField>(l: &[C; N_TERMS], c: C, e1: C, e2: C, a: &[C], floor: bool) -> C {
    if floor { summand_floor(l, c, e1, e2, a) } else { summand(l, c, e1, e2, a) }
}

/// `2^-n_c`.
pub fn c_of<C: ChallengeField>(n_c: usize) -> Option<C> {
    match super::field::inv_pow2_base(n_c as u64) {
        Some(b) => Some(C::from_base(b)),
        None => pow2::<C>(n_c as u32).inverse(),
    }
}

/// `n` rounds of degree 3 in form (b): each message is `s(0), s(2), s(3)`,
/// `s(1)` comes from the running claim, so there is no round-sum check.
pub fn verify_rounds_b<C: ChallengeField, F: FsChain>(
    claim: C,
    n: usize,
    rounds: &[Vec<C>],
    ch: &mut F,
) -> Option<(Vec<C>, C)> {
    if rounds.len() != n || rounds.iter().any(|r| r.len() != B1_MSG) {
        return reject(Site::ProofShape);
    }
    let mut expected = claim;
    let mut rho = Vec::with_capacity(n);
    for rp in rounds {
        absorb_ext(ch, SC_ROUND, rp);
        let evals = [rp[0], expected - rp[0], rp[1], rp[2]];
        let r = C::challenge(ch, SC_CH);
        expected = interp_at(&evals, r)?;
        rho.push(r);
    }
    Some((rho, expected))
}

/// `POW~(z) = 2^F_lo prod_{k<8} (1 - z_(8+k) + z_(8+k) 2^(2^k))` over the 16
/// table variables (spec 11.3 (e2)); `None` on another arity.
pub fn pow_mle<C: ChallengeField>(f_lo: u32, z: &[C]) -> Option<C> {
    if z.len() != 16 {
        return None;
    }
    let mut acc = pow2::<C>(f_lo);
    for k in 0..8 {
        let zk = z[8 + k];
        acc *= C::one() - zk + zk * pow2::<C>(1 << k);
    }
    Some(acc)
}

/// The 3 limb widths of `l0, l1, l2` (spec 11.3 (e4) RG).
pub const LIMB_W: [u32; 3] = [24, 24, 14];

/// The DS of the 11 B1 terms in form (b), up to and including the final
/// check. The finals are the openings the caller binds elsewhere.
pub fn verify_b1_ds<C: ChallengeField, F: FsChain>(
    st: &B1Stmt<C>,
    pr: &B1DsProof<C>,
    ch: &mut F,
) -> Option<()> {
    let n_h = st.zeta.len();
    if st.n_c > n_h
        || pr.rounds.len() != n_h
        || pr.rounds.iter().any(|r| r.len() != B1_MSG)
        || pr.finals.len() != N_ATOMS
    {
        return reject(Site::ProofShape);
    }
    screen_hfrac_range(st.f_lo, st.f)?;
    let lam = squeeze_lambdas::<C, F>(ch);
    let (rho, expected) = verify_rounds_b(claim_of(&lam, st.f, st.f_lo), n_h, &pr.rounds, ch)?;
    absorb_ext(ch, SC_FINALS, &pr.finals);
    let c = c_of::<C>(st.n_c)?;
    let e1 = eq_eval(&st.zeta, &rho)?;
    let e2 = eq_eval(&st.zeta[st.n_c..], &rho[st.n_c..])?;
    check(Site::CastFinal, summand(&lam, c, e1, e2, &pr.finals) == expected)
}
