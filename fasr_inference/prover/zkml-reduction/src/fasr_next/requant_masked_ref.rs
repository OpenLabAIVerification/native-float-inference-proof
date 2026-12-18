use super::field::{embed, interp_at, table_mle, ChallengeField, B};
use super::fs::{absorb_ext, challenges, ext_bytes, FsChain};
use super::harness::ReqWitness;
use super::requant::{self, pow2, req_legs, ReqInst};
use super::tags::{MSC_EPS, MSC_MU_T, REQ_BATCH, REQ_CLAIM, REQ_PARAMS, SC_CH, SC_FINALS, SC_ROUND, SC_SLOT_POINT, SC_ZC_POINT};

/// `k_P` of the `wo` unit (requant head, 18 variables) and of the `down` unit (X7 DS of the `mlp.h` family).
pub const WO_K_P: usize = 18;
pub const DOWN_K_P: usize = 16;
/// Round degree `d'` of the masked FULL rounds (no raised atom at L6a).
pub const WO_DPRIME: usize = 3;
pub const DOWN_DPRIME: usize = 2;
/// Unit slots after the 256 port units: `256 + h` for `wo` head `h`, `288` for `down`.
pub const WO_UNIT0: usize = 256;
pub const DOWN_UNIT: usize = 288;
/// `O_l` home scalar groups.
pub const WO_HOME0: u32 = 420;
pub const DOWN_HOME: u32 = 417;

/// `kappa(y) = y (1 - y)`.
pub fn kappa<C: ChallengeField>(y: C) -> C {
    y * (C::one() - y)
}

/// Offset of a `wo` unit: `eps_RB 2^out_frac kappa m`. `out_frac` is the requant's OUTPUT fraction
/// (K4: `num_frac` here is the forgery of FG-12).
pub fn req_offset<C: ChallengeField>(eps_rb: C, out_frac: u32, kappa: C, m: C) -> C {
    eps_rb * pow2::<C>(i64::from(out_frac)) * kappa * m
}

pub fn down_offset<C: ChallengeField>(eps_i: C, e4: C, f: u32, kappa: C, m: C) -> C {
    eps_i * e4 * pow2::<C>(i64::from(f)) * kappa * m
}

/// The mask polynomial of a unit: `s_j` of degree `d'` per round (`d' + 1` coefficients), `S(x) = sum_j s_j(x_j)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitMask<C> {
    pub coefs: Vec<Vec<C>>,
}

/// SplitMix64 step: the KAT generator (no `rand` dependency, same stream on every platform).
fn smix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A deterministic field element of `C` (every coordinate drawn, reduced into the field).
pub fn det<C: ChallengeField>(state: &mut u64) -> C {
    let coords: Vec<B> = (0..C::DEGREE).map(|_| B::from(smix(state) % super::field::P)).collect();
    C::from_coords(&coords).expect("DEGREE coordinates")
}

fn horner<C: ChallengeField>(c: &[C], x: C) -> C {
    c.iter().rev().fold(C::zero(), |a, ci| a * x + *ci)
}

impl<C: ChallengeField> UnitMask<C> {
    /// `k` rounds of degree `dprime`, drawn from `seed`.
    pub fn det(seed: u64, k: usize, dprime: usize) -> Self {
        let mut st = seed;
        Self { coefs: (0..k).map(|_| (0..=dprime).map(|_| det::<C>(&mut st)).collect()).collect() }
    }
    pub fn k(&self) -> usize {
        self.coefs.len()
    }
    /// `s_j(t)`.
    pub fn eval(&self, j: usize, t: C) -> C {
        horner(&self.coefs[j], t)
    }
    /// `mu_t = sum_x S(x) = sum_j 2^(k-1) (s_j(0) + s_j(1))`.
    pub fn mu_t(&self) -> C {
        let half = pow2::<C>(self.k() as i64 - 1);
        (0..self.k()).fold(C::zero(), |a, j| a + half * (self.eval(j, C::zero()) + self.eval(j, C::one())))
    }
    /// `tail_j = sum_{i > j} (s_i(0) + s_i(1))`.
    pub fn tail(&self, j: usize) -> C {
        (j + 1..self.k()).fold(C::zero(), |a, i| a + self.eval(i, C::zero()) + self.eval(i, C::one()))
    }
    /// `S(p) = sum_j s_j(p_j)`.
    pub fn s_at(&self, p: &[C]) -> C {
        p.iter().enumerate().fold(C::zero(), |a, (j, x)| a + self.eval(j, *x))
    }
}

/// **K-ASM of the design (F-A)**, 1 round: from the plain round values `g(0..=b)` (`b + 1` of them) it makes
/// `g' = g + off 2^-(j+1)`, extends `g'` to degree `d' >= b`, and writes all `d' + 1` values
/// `h(t) = eps g'(t) + 2^(k-j-1) (sprev + s_j(t)) + 2^(k-j-2) tail_j`. `sj` are the coefficients of `s_j`.
#[allow(clippy::too_many_arguments)]
pub fn kasm_h<C: ChallengeField>(g: &[C], dprime: usize, off: C, eps: C, j: usize, k: usize, sprev: C, sj: &[C], tail: C) -> Vec<C> {
    assert!(!g.is_empty() && g.len() <= dprime + 1 && j < k, "K-ASM: b <= d', j < k");
    let shift = off * pow2::<C>(-(j as i64) - 1);
    let gp: Vec<C> = g.iter().map(|x| *x + shift).collect();
    let (w_s, w_t) = (pow2::<C>(k as i64 - j as i64 - 1), pow2::<C>(k as i64 - j as i64 - 2));
    (0..=dprime)
        .map(|t| {
            let tt = embed::<C>(t as i128);
            let gt = if t < gp.len() { gp[t] } else { interp_at(&gp, tt).expect("<= 32 nodes") };
            eps * gt + w_s * (sprev + horner(sj, tt)) + w_t * tail
        })
        .collect()
}

/// What the host prover of 1 masked FULL unit sends and keeps.
#[derive(Clone, Debug)]
pub struct FullRun<C> {
    pub mu_t: C,
    pub eps: C,
    /// `k` rounds of `d' + 1` values.
    pub rounds: Vec<Vec<C>>,
    pub point: Vec<C>,
    /// The final of every plain table (the caller's atoms), in table order.
    pub fin: Vec<C>,
    /// `h_(k-1)(r_(k-1))`.
    pub v: C,
}

/// Multilinear table folds as `harness::prove_rounds`: variable 0 is bit 0 of the index, round `j` binds it.
fn fold_tabs<C: ChallengeField>(tabs: &mut [Vec<C>], r: C) {
    for tab in tabs.iter_mut() {
        let h = tab.len() / 2;
        for y in 0..h {
            let (a, b) = (tab[2 * y], tab[2 * y + 1]);
            tab[y] = a + r * (b - a);
        }
        tab.truncate(h);
    }
}

/// The host prover of 1 masked FULL unit over multilinear tables `tabs` and the summand `f` of plain degree
/// `b` (brute force). `off` is the unit offset `o` (the claim minus the plain sum). The transcript is
/// `MSC_MU_T`, `MSC_EPS`, then per round `SC_ROUND` and `SC_CH`; the caller absorbs the finals.
pub fn prove_full<C: ChallengeField, F: FsChain>(
    ch: &mut F,
    tabs: Vec<Vec<C>>,
    b: usize,
    dprime: usize,
    f: &dyn Fn(&[C]) -> C,
    mask: &UnitMask<C>,
    off: C,
) -> FullRun<C> {
    prove_full_with(ch, tabs, b, dprime, f, mask, off, false)
}

/// [`prove_full`] with the order fault of FG-11: `mu_after_eps` absorbs `mu_t` AFTER `eps` is drawn.
#[allow(clippy::too_many_arguments)]
pub fn prove_full_with<C: ChallengeField, F: FsChain>(
    ch: &mut F,
    mut tabs: Vec<Vec<C>>,
    b: usize,
    dprime: usize,
    f: &dyn Fn(&[C]) -> C,
    mask: &UnitMask<C>,
    off: C,
    mu_after_eps: bool,
) -> FullRun<C> {
    let k = tabs[0].len().trailing_zeros() as usize;
    assert!(tabs[0].len() == 1 << k && k >= 1 && mask.k() == k && mask.coefs.iter().all(|c| c.len() == dprime + 1) && b <= dprime);
    let mu_t = mask.mu_t();
    let eps = if mu_after_eps {
        let e = C::challenge(ch, MSC_EPS);
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        e
    } else {
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        C::challenge(ch, MSC_EPS)
    };
    let (mut sprev, mut rounds, mut point) = (C::zero(), Vec::with_capacity(k), Vec::with_capacity(k));
    let mut buf = vec![C::zero(); tabs.len()];
    let mut v = C::zero();
    for j in 0..k {
        let half = tabs[0].len() / 2;
        let mut g = vec![C::zero(); b + 1];
        for y in 0..half {
            for (t, gt) in g.iter_mut().enumerate() {
                let tt = embed::<C>(t as i128);
                for (i, tab) in tabs.iter().enumerate() {
                    buf[i] = tab[2 * y] + tt * (tab[2 * y + 1] - tab[2 * y]);
                }
                *gt += f(&buf);
            }
        }
        let h = kasm_h(&g, dprime, off, eps, j, k, sprev, &mask.coefs[j], mask.tail(j));
        absorb_ext(ch, SC_ROUND, &h);
        let r = C::challenge(ch, SC_CH);
        v = interp_at(&h, r).expect("<= 32 nodes");
        sprev += mask.eval(j, r);
        fold_tabs(&mut tabs, r);
        rounds.push(h);
        point.push(r);
    }
    FullRun { mu_t, eps, rounds, point, fin: tabs.iter().map(|t| t[0]).collect(), v }
}

/// `sigma = v - eps phi`, the residual the caller claims on the mask cells.
pub fn sigma_of<C: ChallengeField>(run: &FullRun<C>, phi: C) -> C {
    run.v - run.eps * phi
}

/// The value `sigma` must have: `S(g) + (eps / 2^k) o` (K3).
pub fn sigma_expected<C: ChallengeField>(run: &FullRun<C>, mask: &UnitMask<C>, off: C) -> C {
    mask.s_at(&run.point) + run.eps * pow2::<C>(-(run.point.len() as i64)) * off
}

// ---- the `wo` unit over the real requant summand (requant.rs read only) ----

/// `eq(z, x)` over all `x` (variable 0 = bit 0).
pub fn eq_table<C: ChallengeField>(z: &[C]) -> Vec<C> {
    let mut v = vec![C::one()];
    for zi in z {
        let hi: Vec<C> = v.iter().map(|t| *t * *zi).collect();
        v.iter_mut().zip(&hi).for_each(|(t, h)| *t -= *h);
        v.extend(hi);
    }
    v
}

/// The 6 form-H legs per element as base columns, in leg order.
pub fn leg_columns(ri: &ReqInst, rt: u32, rw: &ReqWitness) -> [Vec<B>; requant::N_LEGS] {
    let n = 1usize << ri.n();
    let cv = ri.col_vars();
    let mut cols: [Vec<B>; requant::N_LEGS] = std::array::from_fn(|_| Vec::with_capacity(n));
    for x in 0..n {
        let c = |i: usize| rw.cols[i][x];
        let dx = rw.d[x >> cv];
        let legs = req_legs(rt, c(0), c(1), c(2), c(3), c(4), c(5), B::from(dx), B::from(dx / 2));
        for (col, l) in cols.iter_mut().zip(legs) {
            col.push(l);
        }
    }
    cols
}

/// What an honest incoming claim of a requant head is: the leg values `lambda_t = MLE(leg_t)(zeta)` and the
/// output `y` with `2^out_frac y = MLE(q)(r_out)`, `q = (1 - 2 sigma)(m_lo + 2^rt m_hi)` per element.
pub fn honest_claim<C: ChallengeField>(ri: &ReqInst, rt: u32, rw: &ReqWitness, r_out: &[C], zeta: &[C]) -> (Vec<C>, C) {
    let legs = leg_columns(ri, rt, rw);
    let lambda: Vec<C> = legs.iter().map(|c| table_mle::<C>(c, zeta).expect("table size")).collect();
    let eq = eq_table(r_out);
    let two_s = pow2::<C>(i64::from(rt));
    let q = (0..1usize << ri.n()).fold(C::zero(), |a, x| {
        let sg = C::from_base(rw.cols[0][x]);
        let m = C::from_base(rw.cols[1][x]) + two_s * C::from_base(rw.cols[2][x]);
        a + eq[x] * (C::one() - sg - sg) * m
    });
    (lambda, q * pow2::<C>(-i64::from(ri.p.out_frac)))
}

/// The requant summand over `[eq(zeta), eq(tau), eq(r_out), sg, mlo, mhi, alo, blo, z, D, Dh]`, the same
/// function as `verify_req_body` (`f`) and `harness::prove_req_body`.
pub fn req_summand<C: ChallengeField>(rt: u32, bt: Vec<C>) -> impl Fn(&[C]) -> C {
    let two_s = pow2::<C>(i64::from(rt));
    move |v: &[C]| {
        let g = req_legs(rt, v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10]);
        let lin = (0..requant::N_LEGS).fold(C::zero(), |a, t| a + bt[t] * g[t]);
        let sg = v[3];
        let m = v[4] + two_s * v[5];
        v[0] * lin + bt[6] * v[1] * sg * (sg - C::one()) + bt[7] * v[2] * (C::one() - sg - sg) * m
    }
}

/// Inputs of [`prove_req_full`].
pub struct ReqIn<'a, C> {
    pub ri: &'a ReqInst,
    pub rt: u32,
    /// What the prover absorbs under `req/params`.
    pub params: &'a [u8],
    pub rw: &'a ReqWitness,
    pub r_out: &'a [C],
    /// The incoming (masked) claim value `A = y + kappa m`.
    pub y: C,
    pub zeta: &'a [C],
    pub mask: &'a UnitMask<C>,
    /// `kappa m` of the wo home (0: no offset, the clear unit).
    pub km: C,
    /// Fault: use `2^num_frac` instead of `2^out_frac` in the offset (FG-12).
    pub num_frac_beta: bool,
    /// Fault: leave the offset out (FG-3).
    pub drop_offset: bool,
}

/// What [`prove_req_full`] returns: the proof pieces and what the verifier must reproduce.
#[derive(Clone, Debug)]
pub struct ReqOut<C> {
    pub run: FullRun<C>,
    /// `finals = [sg, mlo, mhi, alo, blo, z]`.
    pub finals: Vec<C>,
    pub eps_rb: C,
    pub off: C,
    /// `eps_RB 2^out_frac`, the weight of the receiver term.
    pub beta: C,
}

/// The `wo` unit, host reference: `prove_req_body` with the FULL masked rounds (`b = d' = 3`, `k = n_vars`).
/// Absorbs `req/params`, `req/claim`, draws `tau` and `bt`, runs [`prove_full`], absorbs the finals and draws
/// the 3 slot coordinates as `harness::prove_req_body` does.
pub fn prove_req_full<C: ChallengeField, F: FsChain>(inp: &ReqIn<'_, C>, ch: &mut F) -> ReqOut<C> {
    let (ri, rw) = (inp.ri, inp.rw);
    let n = ri.n();
    ch.absorb(REQ_PARAMS, inp.params);
    let mut cb = ext_bytes(inp.r_out);
    cb.extend_from_slice(&ext_bytes(&[inp.y]));
    ch.absorb(REQ_CLAIM, &cb);
    let tau: Vec<C> = challenges(ch, SC_ZC_POINT, n);
    let bt: Vec<C> = challenges(ch, REQ_BATCH, requant::N_LEGS + 2);
    let row = |x: usize| rw.d[x >> ri.col_vars()];
    let lift = |c: &[B]| -> Vec<C> { c.iter().map(|b| C::from_base(*b)).collect() };
    let mut tabs = vec![eq_table(inp.zeta), eq_table(&tau), eq_table(inp.r_out)];
    tabs.extend(rw.cols.iter().map(|c| lift(c)));
    tabs.push((0..1usize << n).map(|x| C::from_base(B::from(row(x)))).collect());
    tabs.push((0..1usize << n).map(|x| C::from_base(B::from(row(x) / 2))).collect());
    let frac = if inp.num_frac_beta { ri.p.num_frac } else { ri.p.out_frac };
    let eps_rb = bt[7];
    let off = if inp.drop_offset { C::zero() } else { req_offset(eps_rb, frac, C::one(), inp.km) };
    let f = req_summand(inp.rt, bt);
    let run = prove_full(ch, tabs, 3, WO_DPRIME, &f, inp.mask, off);
    let finals = run.fin[3..3 + requant::N_ATOMS].to_vec();
    absorb_ext(ch, SC_FINALS, &finals);
    let _: Vec<C> = challenges(ch, SC_SLOT_POINT, 3);
    ReqOut { run, finals, eps_rb, off, beta: eps_rb * pow2::<C>(i64::from(ri.p.out_frac)) }
}

// ---- KATs (K1..K4 of the design, MREQF M-7) ----

/// One named KAT vector as bytes (`ext_bytes`, canonical little endian) for the GPU twin to compare.
pub struct Kat {
    pub name: &'static str,
    pub bytes: Vec<u8>,
}

/// The 4 KAT families. Each vector depends on the build's `C` only through `C::DEGREE`.
/// * K1 `kasm_h` on fixed plain round values `g` (degree 3 and degree 2) against the formula;
/// * K2 the offset spread: the constant `eps o 2^-(j+1)` at `j = 0, 1, n - 1` (`g = 0`, `s = 0`);
/// * K3 a whole unit over a toy summand: `mu_t`, every round, `sigma` and `S(g) + (eps / 2^k) o`;
/// * K4 the offsets: `eps_RB 2^out_frac kappa m` and `eps_i e4 2^F kappa m` at fixed inputs.
pub fn kat_vectors<C: ChallengeField>() -> Vec<Kat> {
    let mut st = 0x4C36_4B41_5453_u64; // "L6KATS"
    let mut out = Vec::new();
    let mut put = |name: &'static str, xs: &[C]| out.push(Kat { name, bytes: ext_bytes(xs) });
    // K1
    for (name, b, d) in [("k1_d3", 3usize, 3usize), ("k1_d2", 2, 2), ("k1_ext", 2, 3)] {
        let g: Vec<C> = (0..=b).map(|_| det(&mut st)).collect();
        let sj: Vec<C> = (0..=d).map(|_| det(&mut st)).collect();
        let (off, eps, sprev, tail) = (det::<C>(&mut st), det::<C>(&mut st), det::<C>(&mut st), det::<C>(&mut st));
        let mut v = g.clone();
        v.extend_from_slice(&sj);
        v.extend_from_slice(&[off, eps, sprev, tail]);
        put(name, &v);
        put(name, &kasm_h(&g, d, off, eps, 2, 5, sprev, &sj, tail));
    }
    // K2: with g = 0, s = 0, tail = 0 the round value is eps o 2^-(j+1) at every t
    let (off, eps) = (det::<C>(&mut st), det::<C>(&mut st));
    let n = 6usize;
    for j in [0usize, 1, n - 1] {
        let z = vec![C::zero(); 4];
        put("k2_spread", &kasm_h(&z, 3, off, eps, j, n, C::zero(), &z, C::zero()));
    }
    // K3: a toy unit, f = A B, tables of 2^4 entries, d' = 2, k = 4
    {
        let k = 4usize;
        let tab = |st: &mut u64| -> Vec<C> { (0..1usize << k).map(|_| det::<C>(st)).collect() };
        let (a, b) = (tab(&mut st), tab(&mut st));
        let mask = UnitMask::<C>::det(0x3333, k, 2);
        let off = det::<C>(&mut st);
        let mut ch = super::fs::Blake3Chain::new(b"l6-kat-k3", 0, 3, &[7u8; 32]);
        let run = prove_full(&mut ch, vec![a, b], 2, 2, &|v: &[C]| v[0] * v[1], &mask, off);
        let phi = run.fin[0] * run.fin[1];
        let sigma = sigma_of(&run, phi);
        let mut v = vec![run.mu_t, run.eps, sigma, sigma_expected(&run, &mask, off)];
        v.extend(run.rounds.iter().flatten().copied());
        v.extend_from_slice(&run.point);
        put("k3_unit", &v);
    }
    // K4
    {
        let (eps_rb, km, eps_i, e4) = (det::<C>(&mut st), det::<C>(&mut st), det::<C>(&mut st), det::<C>(&mut st));
        let (ka, m) = (kappa(det::<C>(&mut st)), det::<C>(&mut st));
        put("k4_offsets", &[req_offset(eps_rb, 20, ka, m), req_offset(eps_rb, 24, ka, m), down_offset(eps_i, e4, 12, ka, m), km]);
    }
    out
}

/// BLAKE3 over every KAT (name, length, bytes): the 32-byte pin of the whole set.
pub fn kat_digest<C: ChallengeField>() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for k in kat_vectors::<C>() {
        h.update(k.name.as_bytes());
        h.update(&(k.bytes.len() as u64).to_le_bytes());
        h.update(&k.bytes);
    }
    *h.finalize().as_bytes()
}
