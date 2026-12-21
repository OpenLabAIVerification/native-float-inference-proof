use super::field::{embed, ChallengeField, B, P};
use super::fs::{absorb_ext, ext_bytes, FsChain};
use super::msc::{block_terms, eval_term, CellSource, LinClaim, LinTerm};
use super::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use crate::skel::mask_slot::{R_B_CELLS, R_B_START, ROUND_FRAME};
use ark_ff::{Field, One, Zero};

/// The code type of a unit; `k_P` is its depth in rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    Fp8,
    Bf16,
}

pub const K_P_FP8: usize = 8;
pub const K_P_BF16: usize = 16;
/// Frames the X7 DS appends to the R-B list of 1 layer: `8 + 16`.
pub const X7_FRAMES_PER_LAYER: u64 = (K_P_FP8 + K_P_BF16) as u64;
/// Round frames the R-B region holds: `393,216 / 32`.
pub const R_B_ROUND_CAP: u64 = R_B_CELLS / ROUND_FRAME;

impl Ty {
    pub fn k_p(self) -> usize {
        match self {
            Ty::Fp8 => K_P_FP8,
            Ty::Bf16 => K_P_BF16,
        }
    }
}

impl From<crate::class_a_v6::CodeTy> for Ty {
    fn from(t: crate::class_a_v6::CodeTy) -> Self {
        match t {
            crate::class_a_v6::CodeTy::Fp8 => Ty::Fp8,
            crate::class_a_v6::CodeTy::Bf16 => Ty::Bf16,
        }
    }
}

/// The wire form of a round message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// `h(0), h(2)`: `h(1)` is the running claim less `h(0)`.
    B,
    /// `h(0), h(1), h(2)`.
    Full,
}

impl Form {
    pub fn width(self) -> usize {
        match self {
            Form::B => 2,
            Form::Full => 3,
        }
    }
}

/// Refusal names of the reference reader and prover.
pub const NAME_X7_EPS_ZERO: &str = "x7 ds: eps_P is 0";
pub const NAME_X7_ROUND_SUM: &str = "x7 ds: round sum differs from the running claim";
pub const NAME_X7_SHAPE: &str = "x7 ds: round count or round width off the unit";
pub const NAME_X7_GF3: &str = "x7 ds: the block form needs GF(p^3)";
pub const NAME_X7_BETA_ZERO: &str = "x7 ds: beta_i or kappa_i is 0";
pub const NAME_CENSUS_INST: &str = "x7 census: (space, inst) used twice";
pub const NAME_CENSUS_FRAME: &str = "x7 census: round frames overlap";
pub const NAME_CENSUS_CAP: &str = "x7 census: frames past the R-B region";
pub const NAME_CENSUS_LABEL: &str = "x7 census: mask label used twice";
pub const NAME_CENSUS_SHAPE: &str = "x7 census: the X7 units are not the 2 appended units of 8 and 16 rounds";

// ---- field helpers (no code shared with the verifier) ----

fn two<C: ChallengeField>() -> C {
    C::from_base(B::from(2u64))
}

/// `2^e` for `e >= 0` and `2^-e` for `e < 0`.
pub fn pow2<C: ChallengeField>(e: i64) -> C {
    let (b, mut r) = (if e >= 0 { two::<C>() } else { two::<C>().inverse().expect("2 is a unit") }, C::one());
    for _ in 0..e.unsigned_abs() {
        r *= b;
    }
    r
}

/// `kappa(y) = y (1 - y)`.
pub fn kappa<C: ChallengeField>(y: C) -> C {
    y * (C::one() - y)
}

/// The weight of member `i` in the unit claim: `eps_i e4 2^f`, or `eps_i e4` for the SiLU gate (version 4 drops `2^f`).
pub fn beta_of<C: ChallengeField>(eps_i: C, e4: C, f: u32, silu_gate: bool) -> C {
    if silu_gate {
        eps_i * e4
    } else {
        eps_i * e4 * pow2::<C>(i64::from(f))
    }
}

/// `m = w0 + w1 X + w2 X^2` from its 3 base words.
pub fn m_of_words<C: ChallengeField>(w: &[u64; 3]) -> C {
    let x = C::basis(1);
    let mut xp = C::one();
    let mut s = C::zero();
    for wt in w {
        s += C::from_base(B::from(*wt)) * xp;
        xp *= x;
    }
    s
}

/// 1 member of a unit: the public `beta_i`, `kappa_i` and the secret home scalar `m_i`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member<C> {
    pub beta: C,
    pub kappa: C,
    pub m: C,
}

/// CX-4 unified offset: `off = sum_i beta_i kappa_i m_i`.
pub fn offset<C: ChallengeField>(members: &[Member<C>]) -> C {
    members.iter().fold(C::zero(), |a, m| a + m.beta * m.kappa * m.m)
}

/// The mask of the `k` rounds of a unit as the device writes it: 9 base words per round, `[3 e + t]`,
/// `e_e = sum_t w[3 e + t] X^t`, `s_j(t) = e_0 + e_1 t + e_2 t^2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitMask {
    pub words: Vec<[u64; 9]>,
}

impl UnitMask {
    pub fn k(&self) -> usize {
        self.words.len()
    }
    /// The 3 effective coefficients of round `j`.
    pub fn effs<C: ChallengeField>(&self, j: usize) -> [C; 3] {
        let w = &self.words[j];
        std::array::from_fn(|e| m_of_words::<C>(&[w[3 * e], w[3 * e + 1], w[3 * e + 2]]))
    }
    /// `s_j(t)`.
    pub fn s<C: ChallengeField>(&self, j: usize, t: C) -> C {
        let e = self.effs::<C>(j);
        e[0] + t * (e[1] + t * e[2])
    }
    /// `u_j = s_j(0) + s_j(1)`.
    pub fn u<C: ChallengeField>(&self, j: usize) -> C {
        self.s::<C>(j, C::zero()) + self.s::<C>(j, C::one())
    }
    /// `mu_t = 2^(k-1) sum_j u_j`.
    pub fn mu_t<C: ChallengeField>(&self) -> C {
        let h = pow2::<C>(self.k() as i64 - 1);
        (0..self.k()).fold(C::zero(), |a, j| a + h * self.u::<C>(j))
    }
    /// `tail_j = sum_{i > j} u_i`.
    pub fn tail<C: ChallengeField>(&self, j: usize) -> C {
        (j + 1..self.k()).fold(C::zero(), |a, i| a + self.u::<C>(i))
    }
    /// `S(p) = sum_j s_j(p_j)`.
    pub fn s_at<C: ChallengeField>(&self, p: &[C]) -> C {
        p.iter().enumerate().fold(C::zero(), |a, (j, x)| a + self.s::<C>(j, *x))
    }
}

// ---- deterministic vectors (SplitMix64, no `rand`) ----

fn smix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A deterministic element of `C` (every coordinate drawn).
pub fn det<C: ChallengeField>(state: &mut u64) -> C {
    let coords: Vec<B> = (0..C::DEGREE).map(|_| B::from(smix(state) % P)).collect();
    C::from_coords(&coords).expect("DEGREE coordinates")
}

/// A deterministic nonzero element (a `beta_i` or a `kappa_i`).
pub fn det_nz<C: ChallengeField>(state: &mut u64) -> C {
    loop {
        let x = det::<C>(state);
        if !x.is_zero() {
            return x;
        }
    }
}

impl UnitMask {
    /// `k` rounds of mask words drawn from `seed`.
    pub fn det(seed: u64, k: usize) -> Self {
        let mut st = seed;
        Self { words: (0..k).map(|_| std::array::from_fn(|_| smix(&mut st) % P)).collect() }
    }
}

/// The home words of `n` members drawn from `seed`.
pub fn det_m_words(seed: u64, n: usize) -> Vec<[u64; 3]> {
    let mut st = seed;
    (0..n).map(|_| std::array::from_fn(|_| smix(&mut st) % P)).collect()
}

/// The members of a unit from the words of their home scalars: `beta_i` and `kappa_i` are drawn nonzero.
pub fn det_members<C: ChallengeField>(seed: u64, mw: &[[u64; 3]]) -> Vec<Member<C>> {
    let mut st = seed;
    mw.iter()
        .map(|w| Member { beta: det_nz::<C>(&mut st), kappa: kappa(det_nz::<C>(&mut st)), m: m_of_words::<C>(w) })
        .collect()
}

// ---- the unit ----

/// The inputs of 1 unit: the 2 multilinear operands of the DS (the plain sum is `sum_x f(x) g(x)`), the members
/// and the mask. Variable 0 is bit 0 of the index; round `j` binds it.
#[derive(Clone, Debug)]
pub struct UnitIn<C> {
    pub f: Vec<C>,
    pub g: Vec<C>,
    pub members: Vec<Member<C>>,
    pub mask: UnitMask,
    pub form: Form,
}

/// What the host prover of 1 unit sends and keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run<C> {
    pub mu_t: C,
    pub eps: C,
    /// The start claim of the unit: the plain sum plus the offset.
    pub claim_pub: C,
    pub off: C,
    /// The wire rounds (`form.width()` values each).
    pub wire: Vec<Vec<C>>,
    /// All 3 values of each round (the form (b) reader derives `h(1)`).
    pub full: Vec<[C; 3]>,
    pub point: Vec<C>,
    /// `f(r)` and `g(r)`.
    pub fin: [C; 2],
    /// `h_(k-1)(r_(k-1))`.
    pub v: C,
}

fn lagrange3<C: ChallengeField>(h: &[C; 3], r: C) -> C {
    let inv2 = two::<C>().inverse().expect("2 is a unit");
    let one = C::one();
    h[0] * (r - one) * (r - two::<C>()) * inv2 - h[1] * r * (r - two::<C>()) + h[2] * r * (r - one) * inv2
}

fn fold_tab<C: ChallengeField>(t: &mut Vec<C>, r: C) {
    let h = t.len() / 2;
    for y in 0..h {
        let (a, b) = (t[2 * y], t[2 * y + 1]);
        t[y] = a + r * (b - a);
    }
    t.truncate(h);
}

/// The plain sum `sum_x f(x) g(x)` of a unit.
pub fn plain_sum<C: ChallengeField>(f: &[C], g: &[C]) -> C {
    f.iter().zip(g).fold(C::zero(), |a, (x, y)| a + *x * *y)
}

/// The host prover of 1 unit. Refuses by name an operand shape off `2^k` with `k` of the mask, a member with a
/// zero `beta` or `kappa`, and `eps_P == 0`.
pub fn prove<C: ChallengeField, F: FsChain>(ch: &mut F, inp: &UnitIn<C>) -> Result<Run<C>, &'static str> {
    let k = inp.mask.k();
    if k == 0 || inp.f.len() != 1usize << k || inp.g.len() != 1usize << k {
        return Err(NAME_X7_SHAPE);
    }
    if inp.members.iter().any(|m| m.beta.is_zero() || m.kappa.is_zero()) {
        return Err(NAME_X7_BETA_ZERO);
    }
    let off = offset(&inp.members);
    let claim_pub = plain_sum(&inp.f, &inp.g) + off;
    let mu_t = inp.mask.mu_t::<C>();
    absorb_ext(ch, MSC_MU_T, &[mu_t]);
    let eps = C::challenge(ch, MSC_EPS);
    if eps.is_zero() {
        return Err(NAME_X7_EPS_ZERO);
    }
    let (mut f, mut g) = (inp.f.clone(), inp.g.clone());
    let (mut sprev, mut wire, mut full, mut point) = (C::zero(), Vec::with_capacity(k), Vec::with_capacity(k), Vec::with_capacity(k));
    let mut v = C::zero();
    for j in 0..k {
        let half = f.len() / 2;
        let mut gj = [C::zero(); 3];
        for (t, gt) in gj.iter_mut().enumerate() {
            let tt = embed::<C>(t as i128);
            for p in 0..half {
                *gt += (f[2 * p] + tt * (f[2 * p + 1] - f[2 * p])) * (g[2 * p] + tt * (g[2 * p + 1] - g[2 * p]));
            }
        }
        let shift = off * pow2::<C>(-(j as i64) - 1);
        let (w_s, w_t) = (pow2::<C>(k as i64 - j as i64 - 1), if k - j >= 2 { pow2::<C>(k as i64 - j as i64 - 2) } else { C::zero() });
        let tail = inp.mask.tail::<C>(j);
        let h: [C; 3] = std::array::from_fn(|t| {
            let tt = embed::<C>(t as i128);
            eps * (gj[t] + shift) + w_s * (sprev + inp.mask.s::<C>(j, tt)) + w_t * tail
        });
        let w: Vec<C> = match inp.form {
            Form::B => vec![h[0], h[2]],
            Form::Full => h.to_vec(),
        };
        absorb_ext(ch, SC_ROUND, &w);
        let r = C::challenge(ch, SC_CH);
        v = lagrange3(&h, r);
        sprev += inp.mask.s::<C>(j, r);
        fold_tab(&mut f, r);
        fold_tab(&mut g, r);
        wire.push(w);
        full.push(h);
        point.push(r);
    }
    let fin = [f[0], g[0]];
    absorb_ext(ch, SC_FINALS, &fin);
    Ok(Run { mu_t, eps, claim_pub, off, wire, full, point, fin, v })
}

/// What the reader derives from the wire of 1 unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read<C> {
    pub eps: C,
    pub point: Vec<C>,
    pub v: C,
}

/// The host reader of 1 unit (the verifier side of the transcript, written from the design): refuses a round count
/// or width off `(k_p, form)` before any event, then absorbs `mu_t`, squeezes `eps_P` (refused when 0), and per round
/// reads `h(0), h(2)` (form (b); `h(1)` is the running claim less `h(0)`) or all 3 values (FULL; `h(0) + h(1)` must
/// equal the running claim). `sum_check` false is a control: the FULL sum is not checked.
pub fn read_unit<C: ChallengeField, F: FsChain>(
    ch: &mut F,
    claim_pub: C,
    mu_t: C,
    wire: &[Vec<C>],
    k_p: usize,
    form: Form,
    sum_check: bool,
    finals: &[C; 2],
) -> Result<Read<C>, &'static str> {
    if wire.len() != k_p || wire.iter().any(|w| w.len() != form.width()) {
        return Err(NAME_X7_SHAPE);
    }
    absorb_ext(ch, MSC_MU_T, &[mu_t]);
    let eps = C::challenge(ch, MSC_EPS);
    if eps.is_zero() {
        return Err(NAME_X7_EPS_ZERO);
    }
    let mut claim = eps * claim_pub + mu_t;
    let mut point = Vec::with_capacity(k_p);
    for w in wire {
        let h: [C; 3] = match form {
            Form::B => [w[0], claim - w[0], w[1]],
            Form::Full => {
                if sum_check && w[0] + w[1] != claim {
                    return Err(NAME_X7_ROUND_SUM);
                }
                [w[0], w[1], w[2]]
            }
        };
        absorb_ext(ch, SC_ROUND, w);
        let r = C::challenge(ch, SC_CH);
        claim = lagrange3(&h, r);
        point.push(r);
    }
    absorb_ext(ch, SC_FINALS, finals);
    Ok(Read { eps, point, v: claim })
}

// ---- the closing ----

/// The 4-cell scalar group term `coef m` (point `X/(1+X), X^2/(1+X^2)`, coefficient `coef (1+X)(1+X^2)`).
fn group_term<C: ChallengeField>(oracle: u32, cell: u64, coef: C) -> Option<LinTerm<C>> {
    if C::DEGREE != 3 {
        return None;
    }
    let (x, one) = (C::basis(1), C::one());
    let (a, b) = (one + x, one + x * x);
    Some(LinTerm { oracle, offset: cell, log_size: 2, point: vec![x * a.inverse()?, x * x * b.inverse()?], coef: coef * a * b })
}

/// Where the closing sits: the oracle of the blocks and of the homes (the layer main oracle, `1`), the first cell of
/// the layer mask slot, the first round of the unit in the layer's D7 list and the home group cell of each member.
#[derive(Clone, Debug)]
pub struct Place {
    pub oracle: u32,
    pub slot_base: u64,
    pub first_round: u64,
    pub homes: Vec<u64>,
}

/// The first cell of the frame of round `j` of a unit: `B + 32 (R_i + j)`.
pub fn frame_cell(pl: &Place, j: usize) -> u64 {
    pl.slot_base + R_B_START + ROUND_FRAME * (pl.first_round + j as u64)
}

/// The closing claim of a unit from PUBLIC values only (the verifier's view): `eps`, the point, `v`, the finals'
/// product `want`, the members' public `beta_i kappa_i` (the secret `m_i` never enters) and their homes. Block terms on
/// the oracle of `pl` at the frames of the unit, offset terms `(eps 2^-k) beta_i kappa_i` on the homes, value
/// `v - eps want`. Refused by name: a field other than GF(p^3), a home count off the members.
pub fn closing<C: ChallengeField>(rd: &Read<C>, want: C, bk: &[C], pl: &Place) -> Result<LinClaim<C>, &'static str> {
    if C::DEGREE != 3 {
        return Err(NAME_X7_GF3);
    }
    if bk.len() != pl.homes.len() {
        return Err(NAME_X7_SHAPE);
    }
    let mut terms = Vec::new();
    for (j, gj) in rd.point.iter().enumerate() {
        for mut t in block_terms(*gj, frame_cell(pl, j)).ok_or(NAME_X7_GF3)? {
            t.oracle = pl.oracle;
            terms.push(t);
        }
    }
    let scale = rd.eps * pow2::<C>(-(rd.point.len() as i64));
    for (b, cell) in bk.iter().zip(&pl.homes) {
        terms.push(group_term(pl.oracle, *cell, scale * *b).ok_or(NAME_X7_GF3)?);
    }
    Ok(LinClaim { terms, value: rd.v - rd.eps * want }.canonical())
}

/// `beta_i kappa_i` of every member.
pub fn bk_of<C: ChallengeField>(members: &[Member<C>]) -> Vec<C> {
    members.iter().map(|m| m.beta * m.kappa).collect()
}

/// The residual the closing carries: `S(g) + (eps / 2^k) off` (the mask polynomial at the point plus the shift).
pub fn sigma_expected<C: ChallengeField>(run: &Run<C>, mask: &UnitMask) -> C {
    mask.s_at(&run.point) + run.eps * pow2::<C>(-(run.point.len() as i64)) * run.off
}

pub struct UnitCells<'a> {
    pub pl: &'a Place,
    pub mask: &'a UnitMask,
    pub m_words: &'a [[u64; 3]],
}

impl CellSource for UnitCells<'_> {
    fn cell(&self, oracle: u32, idx: u64) -> B {
        if oracle != self.pl.oracle {
            return B::zero();
        }
        for (j, w) in self.mask.words.iter().enumerate() {
            let fb = frame_cell(self.pl, j);
            if idx >= fb && idx < fb + 16 {
                let (pos, t) = ((idx - fb) % 4, ((idx - fb) / 4) as usize);
                let e = match pos {
                    0 => 0,
                    1 => 1,
                    3 => 2,
                    _ => return B::zero(),
                };
                return if t < 3 { B::from(w[3 * e + t]) } else { B::zero() };
            }
        }
        for (cell, mw) in self.pl.homes.iter().zip(self.m_words) {
            if idx >= *cell && idx < *cell + 4 {
                let t = (idx - *cell) as usize;
                return if t < 3 { B::from(mw[t]) } else { B::zero() };
            }
        }
        B::zero()
    }
}

/// `sum` of every term of `cl` on `src`; the closing holds when it equals `cl.value`.
pub fn eval_claim<C: ChallengeField, S: CellSource + ?Sized>(src: &S, cl: &LinClaim<C>) -> Option<C> {
    cl.terms.iter().try_fold(C::zero(), |a, t| eval_term(src, t).map(|x| a + x))
}

// ---- census (3.6) ----

/// 1 masked instance of a layer: its mask space and instance number (the label of its words), its first round in the
/// layer's D7 list and its round count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst {
    pub space: u32,
    pub inst: u32,
    pub first_round: u64,
    pub k: u64,
}

/// The 2 X7 instances appended to a layer whose existing instances end at round `r_l` and whose highest `inst` is
/// `max_inst`: `Fp8` at `(max_inst + 1, r_l, 8)`, `Bf16` at `(max_inst + 2, r_l + 8, 16)`. `space` is the layer's
/// port space (it is the space of the members: `x_batch.(l+1)` is homed in `port_space(l)`).
pub fn x7_insts(space: u32, max_inst: u32, r_l: u64) -> [Inst; 2] {
    [
        Inst { space, inst: max_inst + 1, first_round: r_l, k: K_P_FP8 as u64 },
        Inst { space, inst: max_inst + 2, first_round: r_l + K_P_FP8 as u64, k: K_P_BF16 as u64 },
    ]
}

/// The label of 1 mask word (`"fasr.sc.mask.v1\0" || u32 space || u32 inst || u64 c`), written here from the spec text.
pub fn label(space: u32, inst: u32, c: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(b"fasr.sc.mask.v1\0");
    l[16..20].copy_from_slice(&space.to_le_bytes());
    l[20..24].copy_from_slice(&inst.to_le_bytes());
    l[24..].copy_from_slice(&c.to_le_bytes());
    l
}

/// The census over every masked instance of 1 layer (ports, weight DS, head, class C, X7 DS): `(space, inst)` unique,
/// round frames disjoint inside a space, every frame inside R-B, and the mask labels (9 words per round) distinct.
/// Refused by name, in this order.
pub fn census(list: &[Inst]) -> Result<(), &'static str> {
    census_with(list, &label)
}

/// [`census`] with the label function injected (a planted collision in tests; production is [`label`]).
pub fn census_with(list: &[Inst], lab: &dyn Fn(u32, u32, u64) -> [u8; 32]) -> Result<(), &'static str> {
    let mut keys: Vec<(u32, u32)> = list.iter().map(|i| (i.space, i.inst)).collect();
    keys.sort_unstable();
    if keys.windows(2).any(|w| w[0] == w[1]) {
        return Err(NAME_CENSUS_INST);
    }
    if list.iter().any(|i| i.first_round.checked_add(i.k).is_none_or(|e| e > R_B_ROUND_CAP)) {
        return Err(NAME_CENSUS_CAP);
    }
    let mut spans: Vec<(u32, u64, u64)> = list.iter().map(|i| (i.space, i.first_round, i.first_round + i.k)).collect();
    spans.sort_unstable();
    if spans.windows(2).any(|w| w[0].0 == w[1].0 && w[1].1 < w[0].2) {
        return Err(NAME_CENSUS_FRAME);
    }
    let mut seen = std::collections::HashSet::new();
    for i in list {
        for c in 0..9 * i.k {
            if !seen.insert(lab(i.space, i.inst, c)) {
                return Err(NAME_CENSUS_LABEL);
            }
        }
    }
    Ok(())
}

/// The census of 1 layer after the append: `before` is the D7 list (every instance of the layer but the X7 units),
/// `after` the list with the X7 units. The units are exactly the 2 appended ones (24 frames) at the end of the D7 round
/// list, the instance numbers are the next 2 free ones, and [`census`] holds on `after`.
pub fn layer_census(before: &[Inst], after: &[Inst], space: u32) -> Result<(), &'static str> {
    let r_l = before.iter().filter(|i| i.space == space).map(|i| i.first_round + i.k).max().unwrap_or(0);
    let max_inst = before.iter().filter(|i| i.space == space).map(|i| i.inst).max().unwrap_or(0);
    let want = x7_insts(space, max_inst, r_l);
    if after.len() != before.len() + 2 || after[..before.len()] != *before || after[before.len()..] != want {
        return Err(NAME_CENSUS_SHAPE);
    }
    if want.iter().map(|i| i.k).sum::<u64>() != X7_FRAMES_PER_LAYER {
        return Err(NAME_CENSUS_SHAPE);
    }
    census(after)
}

// ---- KATs for the GPU twin ----

/// One named KAT vector as bytes (`ext_bytes`, canonical little endian).
pub struct Kat {
    pub name: &'static str,
    pub bytes: Vec<u8>,
}

/// The inputs of the KAT unit of `(ty, form)`: operands, members and mask drawn from fixed seeds (member counts 5 for
/// `Fp8`, 2 for `Bf16`; the operands have `2^k_P` entries).
pub fn kat_unit<C: ChallengeField>(ty: Ty, form: Form) -> (UnitIn<C>, Vec<[u64; 3]>) {
    let (k, n, seed) = (ty.k_p(), if ty == Ty::Fp8 { 5 } else { 2 }, if ty == Ty::Fp8 { 0x58_37_46 } else { 0x58_37_42 });
    let mut st = seed ^ if form == Form::B { 1 } else { 2 };
    let tab = |st: &mut u64| -> Vec<C> { (0..1usize << k).map(|_| det::<C>(st)).collect() };
    let (f, g) = (tab(&mut st), tab(&mut st));
    let mw = det_m_words(seed + 11, n);
    let members = det_members::<C>(seed + 13, &mw);
    (UnitIn { f, g, members, mask: UnitMask::det(seed + 17, k), form }, mw)
}

/// A fixed chain for the KATs (init label `x7ds-kat`).
pub fn kat_chain() -> super::fs::Blake3Chain {
    super::fs::Blake3Chain::new(b"x7ds-kat", 0, 3, &[0x37u8; 32])
}

/// The KAT families (each vector depends on the build only through `C::DEGREE`):
/// * K1 `off` of both code types (members, offset) and `beta` of a normal and a SiLU gate member;
/// * K2 whole units, `Fp8` (8 rounds) and `Bf16` (16 rounds) in both wire forms: `mu_t`, `eps`, claim, wire rounds,
///   point, finals, `v`, `sigma = v - eps want` and its expected value `S(g) + (eps / 2^k) off`;
/// * K3 the closing terms and value of the 2 form (b) units (GF(p^3) only);
/// * K4 the census of 1 layer: the 2 appended instances and their frames (field independent).
pub fn kat_vectors<C: ChallengeField>() -> Vec<Kat> {
    let mut out: Vec<Kat> = Vec::new();
    let mut put = |name: &'static str, xs: &[C]| out.push(Kat { name, bytes: ext_bytes(xs) });
    // K1
    for (name, ty) in [("k1_off_fp8", Ty::Fp8), ("k1_off_bf16", Ty::Bf16)] {
        let (inp, _) = kat_unit::<C>(ty, Form::B);
        let mut v: Vec<C> = Vec::new();
        for m in inp.members.iter() {
            v.extend_from_slice(&[m.beta, m.kappa, m.m]);
        }
        v.push(offset(&inp.members));
        put(name, &v);
    }
    {
        let mut st = 0x58_37_4B_31u64;
        let (e, e4) = (det_nz::<C>(&mut st), det_nz::<C>(&mut st));
        put("k1_beta", &[beta_of(e, e4, 12, false), beta_of(e, e4, 12, true), beta_of(e, e4, 0, false)]);
    }
    // K2 and K3
    let mut closings: Vec<Vec<u8>> = Vec::new();
    for (name, ty, form) in [
        ("k2_fp8_b", Ty::Fp8, Form::B),
        ("k2_fp8_full", Ty::Fp8, Form::Full),
        ("k2_bf16_b", Ty::Bf16, Form::B),
        ("k2_bf16_full", Ty::Bf16, Form::Full),
    ] {
        let (inp, _) = kat_unit::<C>(ty, form);
        let run = prove(&mut kat_chain(), &inp).expect("KAT unit");
        let want = run.fin[0] * run.fin[1];
        let mut v = vec![run.mu_t, run.eps, run.claim_pub, run.off];
        v.extend(run.wire.iter().flatten().copied());
        v.extend_from_slice(&run.point);
        v.extend_from_slice(&run.fin);
        v.extend_from_slice(&[run.v, run.v - run.eps * want, sigma_expected(&run, &inp.mask)]);
        put(name, &v);
        if form == Form::B && C::DEGREE == 3 {
            let (pl, bk) = (kat_place(ty, inp.members.len()), bk_of(&inp.members));
            let rd = Read { eps: run.eps, point: run.point.clone(), v: run.v };
            let cl = closing(&rd, want, &bk, &pl).expect("KAT closing");
            closings.push(cl.encode());
        }
    }
    for (name, b) in ["k3_closing_fp8", "k3_closing_bf16"].into_iter().zip(closings) {
        out.push(Kat { name, bytes: b });
    }
    // K4
    {
        let (space, max_inst, r_l) = (3u32, 41u32, 10_875u64);
        let mut b = Vec::new();
        for i in x7_insts(space, max_inst, r_l) {
            b.extend_from_slice(&i.space.to_le_bytes());
            b.extend_from_slice(&i.inst.to_le_bytes());
            b.extend_from_slice(&i.first_round.to_le_bytes());
            b.extend_from_slice(&i.k.to_le_bytes());
        }
        out.push(Kat { name: "k4_census", bytes: b });
    }
    out
}

/// The place of the KAT unit: layer main oracle `1`, layer mask slot at `2^25 - 2^20`, the unit after 10,875 rounds
/// (`Bf16` after the 8 of `Fp8`), homes `n` groups from scalar group 17.
pub fn kat_place(ty: Ty, n: usize) -> Place {
    let slot_base = (1u64 << 25) - (1u64 << 21);
    let first_round = if ty == Ty::Fp8 { 10_875 } else { 10_875 + K_P_FP8 as u64 };
    Place { oracle: 1, slot_base, first_round, homes: (0..n as u64).map(|i| slot_base + crate::skel::mask_slot::R_S_START + 4 * (17 + i)).collect() }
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
