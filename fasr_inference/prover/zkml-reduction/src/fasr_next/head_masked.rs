use super::field::{B, ChallengeField, interp_at};
use super::fs::{FsChain, absorb_ext, ext_bytes};
use super::n3_slot0::{N3_BIND, N3Col, N3Name, N3Out, N3Params, N3Stmt, verify_n3_slot0};
pub use super::n3_slot0::N3Slot0Cert;
use super::tags::{GLOBAL_STATEMENT, MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use crate::goldilocks::Goldilocks3;
use ark_ff::{Field, One, Zero};
use std::collections::BTreeMap;
use zkml_verifier::fasr_next::is_v6zk;

/// The challenge field of this module.
pub type E = Goldilocks3;

/// The only statement byte on which this module acts.
pub const BYTE_V6ZK: u8 = zkml_verifier::fasr_next::STMT_DEV_V6ZK;

// ---------------------------------------------------------------- refusals

/// The 8 clear head entries of the C3 census (pt26_r2 section 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ClearField {
    RowscaleOut,
    Max,
    RhoAt,
    XiAt,
    LogitsFinal,
    MAt,
    FtRoot,
    FtTop,
}

/// The census in gate order.
pub const C3_ORDER: [ClearField; 8] = [
    ClearField::RowscaleOut,
    ClearField::Max,
    ClearField::RhoAt,
    ClearField::XiAt,
    ClearField::LogitsFinal,
    ClearField::MAt,
    ClearField::FtRoot,
    ClearField::FtTop,
];

impl ClearField {
    pub fn name(self) -> &'static str {
        match self {
            ClearField::RowscaleOut => "head rowscale_out in clear at version 6",
            ClearField::Max => "head max in clear at version 6",
            ClearField::RhoAt => "head rho_at in clear at version 6",
            ClearField::XiAt => "head xi_at in clear at version 6",
            ClearField::LogitsFinal => "head logits_final in clear at version 6",
            ClearField::MAt => "head multiplicity value in clear at version 6",
            ClearField::FtRoot => "head FT root in clear at version 6",
            ClearField::FtTop => "head FT top child in clear at version 6",
        }
    }
}

/// A refusal, by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    Hn1,
    Hn2,
    Hn3,
    Hn4,
    Hn5,
    Hn6,
    C3(ClearField),
    C3Link,
    /// Existing name, reused for the closing relations of the units.
    UnitFinalRelation,
    /// Existing name, reused for the scalar claims (ULINK, XCLOSE, handed).
    FinalScalarMismatch,
    /// Existing name.
    FinalsCount,
    /// Existing name.
    NoMuT,
    RoundCount,
    RoundLen,
    SharedT,
    BooleanT,
    StmtShape,
    /// HN7: a head norm statement not derived from a verified head tie (C2-3).
    Hn7,
    /// A flat table-only `UnitProof` at 0xF6 (C2-2): not a proof of the multiplicities (no FT root, no top
    /// child). The tree form is the masked head FT of `rtie_c1b::head_ft` ([`verify_table_via_head_ft`]).
    FlatTableForm,
    /// The tree form at 0xF6 has no verified masked head FT record behind it (`S4-05`).
    HeadFtMissing,
    /// A refusal of the real N3 certificate of slot 0 (C2-4).
    N3(N3Name),
    /// The input the head norm consumes is not the activation matrix the N3
    /// certificate reads (Z7 Residual 2).
    XmTie,
}

/// The new names of this module (each must be free in the tree).
pub const NEW_NAMES: [&str; 18] = [
    "head norm clear finals at version 6",
    "head norm incoming claim offset not bound",
    "head norm raised coordinates",
    "head norm u link degenerate point",
    "head norm row scale slot not the head slot",
    "head scale certificate missing at version 6",
    "head rowscale_out in clear at version 6",
    "head max in clear at version 6",
    "head rho_at in clear at version 6",
    "head xi_at in clear at version 6",
    "head logits_final in clear at version 6",
    "head multiplicity value in clear at version 6",
    "head FT root in clear at version 6",
    "head FT top child in clear at version 6",
    "head logits link not bound",
    "head masked unit round count",
    "head masked unit round message length",
    "head norm statement not derived from the verified head tie",
];

/// Names of this module that are not in the lemma tables (descriptive).
pub const NEW_NAMES_EXTRA: [&str; 7] = [
    "head masked unit raised coordinate shared",
    "head masked unit kappa zero at raised coordinate",
    "head masked statement shape",
    "head masked claim opening missing",
    "head table flat form refused at version 6, the tree form is the head FT",
    "head norm input not the certified activation matrix",
    "head table tree form has no verified head FT record at version 6",
];

/// Names that exist in the tree already and are reused.
pub const REUSED_NAMES: [&str; 4] = [
    "masked unit final relation",
    "masked final scalar claim mismatch",
    "masked unit finals count",
    "masked instance without mu_t",
];

impl Refusal {
    pub fn name(self) -> &'static str {
        match self {
            Refusal::Hn1 => NEW_NAMES[0],
            Refusal::Hn2 => NEW_NAMES[1],
            Refusal::Hn3 => NEW_NAMES[2],
            Refusal::Hn4 => NEW_NAMES[3],
            Refusal::Hn5 => NEW_NAMES[4],
            Refusal::Hn6 => NEW_NAMES[5],
            Refusal::C3(f) => f.name(),
            Refusal::C3Link => NEW_NAMES[14],
            Refusal::UnitFinalRelation => REUSED_NAMES[0],
            Refusal::FinalScalarMismatch => REUSED_NAMES[1],
            Refusal::FinalsCount => REUSED_NAMES[2],
            Refusal::NoMuT => REUSED_NAMES[3],
            Refusal::RoundCount => NEW_NAMES[15],
            Refusal::RoundLen => NEW_NAMES[16],
            Refusal::SharedT => NEW_NAMES_EXTRA[0],
            Refusal::BooleanT => NEW_NAMES_EXTRA[1],
            Refusal::StmtShape => NEW_NAMES_EXTRA[2],
            Refusal::Hn7 => NEW_NAMES[17],
            Refusal::FlatTableForm => NEW_NAMES_EXTRA[4],
            Refusal::HeadFtMissing => NEW_NAMES_EXTRA[6],
            Refusal::N3(n) => n.name(),
            Refusal::XmTie => NEW_NAMES_EXTRA[5],
        }
    }
}

// ---------------------------------------------------------------- options

/// Gate keys. Production has 1 key: the exact byte 0xF6.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyMode {
    Exact,
    /// PLANTED: keys on `base_version`, so it also fires at 0x04, 0xF4, 0xF5.
    #[cfg(any(test, feature = "test-support"))]
    BaseVersion,
}

fn applies(key: KeyMode, byte: u8) -> bool {
    match key {
        KeyMode::Exact => is_v6zk(byte),
        #[cfg(any(test, feature = "test-support"))]
        KeyMode::BaseVersion => zkml_verifier::fasr_next::base_version(byte) == 4 || is_v6zk(byte),
    }
}

/// The checks that a control can switch off (test builds only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    SigmaN,
    Ulink,
    Handed,
    Hn4,
    Hn6,
    Link,
    SigmaDs,
    SigmaM,
    UlinkRf,
    XcloseM,
    SigmaT,
    XcloseT,
    N3Sigma,
    N3Link,
    N3Rel,
    /// Z7 Residual 2: the handed claim is on the certified matrix `Xm`. Off (a
    /// control): the legacy form, a claim on a separate cell family `X`.
    XmTie,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Checks {
    disabled: u32,
}

impl Checks {
    pub fn all() -> Self {
        Checks { disabled: 0 }
    }
    pub fn enabled(&self, c: Check) -> bool {
        self.disabled & (1u32 << c as u32) == 0
    }
    /// Switch 1 check off (a control).
    #[cfg(any(test, feature = "test-support"))]
    pub fn off(mut self, c: Check) -> Self {
        self.disabled |= 1u32 << c as u32;
        self
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Opts {
    pub checks: Checks,
    pub key: KeyMode,
    /// The public N3 parameters of the head scale (toy sizes in test builds).
    pub n3: N3Params,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { checks: Checks::all(), key: KeyMode::Exact, n3: N3Params::for_build() }
    }
}

// ---------------------------------------------------------------- field helpers

pub fn e_u(v: u64) -> E {
    E::from_base(B::from(v))
}

pub fn pow2_inv(k: usize) -> E {
    e_u(2).pow([k as u64]).inverse().expect("2^k is nonzero")
}

/// `kappa(y) = y (1 - y)`, zero on {0,1}.
pub fn kappa(y: E) -> E {
    y * (E::one() - y)
}

/// MLE of a table at `y`; coordinate 0 is the most significant index bit.
pub fn mle(tab: &[E], y: &[E]) -> E {
    assert_eq!(tab.len(), 1usize << y.len(), "table length is 2^len(y)");
    let mut t = tab.to_vec();
    for &c in y {
        let half = t.len() / 2;
        for i in 0..half {
            t[i] = t[i] * (E::one() - c) + t[i + half] * c;
        }
        t.truncate(half);
    }
    t[0]
}

/// `eq(a, s)` for every `s` in `{0,1}^n`.
pub fn eq_tab(a: &[E]) -> Vec<E> {
    let n = a.len();
    (0..1usize << n)
        .map(|s| {
            let mut v = E::one();
            for (j, &aj) in a.iter().enumerate() {
                v *= if (s >> (n - 1 - j)) & 1 == 1 { aj } else { E::one() - aj };
            }
            v
        })
        .collect()
}

#[cfg(any(test, feature = "test-support"))]
fn bits(b: usize, n: usize) -> Vec<E> {
    (0..n).map(|i| if (b >> (n - 1 - i)) & 1 == 1 { E::one() } else { E::zero() }).collect()
}

/// `fuse_eq_points(a, b)` of E-33 2.3: `sum_s eq(a,s) eq(b,s) f(s) = C f~(z)`.
/// `None` when some `e_j = 0` (refusal HN4).
pub fn fuse_eq_points(a: &[E], b: &[E], refuse: bool) -> Option<(E, Vec<E>)> {
    if a.len() != b.len() {
        return None;
    }
    let mut c_all = E::one();
    let mut zs = Vec::with_capacity(a.len());
    for (&x, &y) in a.iter().zip(b) {
        let c = x * y;
        let e = c + (E::one() - x) * (E::one() - y);
        if e.is_zero() && refuse {
            return None;
        }
        c_all *= e;
        zs.push(c * e.inverse().unwrap_or_else(E::zero));
    }
    Some((c_all, zs))
}

// ---------------------------------------------------------------- cells, forms, claims

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum UnitId {
    Rn,
    Rf,
    Ds,
    Mh,
    Tb(u8),
    /// The 3 units of the N3 certificate: SS, LO, HI.
    N3(u8),
}

/// The mask scalars (each is read by exactly 1 claim).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MaskId {
    Mx,
    Mu,
    Mn,
    /// The RF scale scalar (named apart from `Mu`, review P3-R2-P1).
    MuRf,
    Mm,
    Mp(u8),
    Mw(u8),
    /// The 11 mask scalars of the N3 certificate.
    N3(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Cell {
    H(UnitId, u8, u8),
    Mask(MaskId),
    X(u32),
    Rs(u32),
    Mv(u32),
    W(u32),
    Mcol(u32),
    /// The full activation matrix cell of the N3 certificate (row-major).
    Xm(u32),
    /// A committed column of the N3 certificate.
    N3(N3Col, u32),
}

/// A linear form on committed cells.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinForm(pub BTreeMap<Cell, E>);

impl LinForm {
    pub fn new() -> Self {
        LinForm(BTreeMap::new())
    }
    pub fn add(&mut self, c: Cell, coef: E) {
        let v = self.0.entry(c).or_insert_with(E::zero);
        *v += coef;
    }
    pub fn add_scaled(&mut self, k: E, o: &LinForm) {
        for (&c, &v) in &o.0 {
            self.add(c, k * v);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimKind {
    SigmaN,
    Ulink,
    Handed,
    Link,
    SigmaDs,
    SigmaM,
    UlinkRf,
    XcloseM,
    SigmaT(u8),
    XcloseT(u8),
    N3Sigma(u8),
    N3Link(u8),
    N3Rel,
    /// A claim a plant adds to a claim list (never produced by a verifier).
    Planted,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub kind: ClaimKind,
    pub form: LinForm,
    pub value: E,
}

/// The committed cells, as an opening oracle for the tests (test builds only:
/// it holds committed secrets in plain).
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Debug, Default)]
pub struct Oracle(pub BTreeMap<Cell, E>);

#[cfg(any(test, feature = "test-support"))]
impl Oracle {
    pub fn eval(&self, f: &LinForm) -> Option<E> {
        let mut s = E::zero();
        for (c, &k) in &f.0 {
            s += k * *self.0.get(c)?;
        }
        Some(s)
    }
}

#[cfg(any(test, feature = "test-support"))]
fn check_for(kind: ClaimKind) -> Check {
    match kind {
        ClaimKind::SigmaN => Check::SigmaN,
        ClaimKind::Ulink => Check::Ulink,
        ClaimKind::Handed => Check::Handed,
        ClaimKind::Link => Check::Link,
        ClaimKind::SigmaDs => Check::SigmaDs,
        ClaimKind::SigmaM => Check::SigmaM,
        ClaimKind::UlinkRf => Check::UlinkRf,
        ClaimKind::XcloseM => Check::XcloseM,
        ClaimKind::SigmaT(_) => Check::SigmaT,
        ClaimKind::XcloseT(_) => Check::XcloseT,
        ClaimKind::N3Sigma(_) => Check::N3Sigma,
        ClaimKind::N3Link(_) => Check::N3Link,
        ClaimKind::N3Rel => Check::N3Rel,
        ClaimKind::Planted => Check::SigmaN,
    }
}

#[cfg(any(test, feature = "test-support"))]
fn refusal_for(kind: ClaimKind) -> Refusal {
    match kind {
        ClaimKind::SigmaN => Refusal::Hn2,
        ClaimKind::Link => Refusal::C3Link,
        ClaimKind::SigmaDs | ClaimKind::SigmaM | ClaimKind::SigmaT(_) => Refusal::UnitFinalRelation,
        ClaimKind::N3Sigma(0) => Refusal::N3(N3Name::SumSq),
        ClaimKind::N3Sigma(_) => Refusal::N3(N3Name::Bracket),
        ClaimKind::N3Link(_) => Refusal::N3(N3Name::Link),
        ClaimKind::N3Rel => Refusal::N3(N3Name::Rel),
        ClaimKind::Handed => Refusal::XmTie,
        _ => Refusal::FinalScalarMismatch,
    }
}

/// The O_end side (test model): each claim holds on the committed cells, or it is refused
/// by the name of its kind. A claim whose check is off is skipped (control).
#[cfg(any(test, feature = "test-support"))]
pub fn check_claims(claims: &[Claim], o: &Oracle, checks: &Checks) -> Result<(), Refusal> {
    for c in claims {
        if !checks.enabled(check_for(c.kind)) {
            continue;
        }
        match o.eval(&c.form) {
            None => return Err(Refusal::StmtShape),
            Some(v) if v == c.value => {}
            Some(_) => return Err(refusal_for(c.kind)),
        }
    }
    Ok(())
}

/// How many claims read each cell selected by `pick` (MC-8 read counts).
pub fn read_counts(claims: &[Claim], pick: fn(&Cell) -> bool) -> BTreeMap<Cell, usize> {
    let mut m = BTreeMap::new();
    for c in claims {
        for k in c.form.0.keys().filter(|k| pick(k)) {
            *m.entry(*k).or_insert(0) += 1;
        }
    }
    m
}

pub fn is_h_cell(c: &Cell) -> bool {
    matches!(c, Cell::H(..))
}

pub fn is_mask_cell(c: &Cell) -> bool {
    matches!(c, Cell::Mask(_))
}

pub fn form_h_at(u: UnitId, degs: &[usize], r: &[E]) -> LinForm {
    let mut f = LinForm::new();
    for (i, &d) in degs.iter().enumerate() {
        let mut p = E::one();
        for k in 0..=d {
            f.add(Cell::H(u, i as u8, k as u8), p);
            p *= r[i];
        }
    }
    f
}

/// `sum over the cube of H` as a form on the H cells of unit `u`.
fn form_sum_h(u: UnitId, n: usize, degs: &[usize]) -> LinForm {
    let half = e_u(2).pow([(n - 1) as u64]);
    let mut f = LinForm::new();
    for (i, &d) in degs.iter().enumerate() {
        for k in 0..=d {
            f.add(Cell::H(u, i as u8, k as u8), if k == 0 { half + half } else { half });
        }
    }
    f
}

// ---------------------------------------------------------------- the masked unit

/// The statement-side shape of a unit: what a verifier knows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub n: usize,
    pub base_deg: usize,
    /// Raised coordinate of each atom; `None` for a virtual or public atom.
    pub t: Vec<Option<usize>>,
}

impl Shape {
    pub fn deg(&self, j: usize) -> usize {
        self.base_deg + self.t.iter().filter(|x| **x == Some(j)).count()
    }
    pub fn degs(&self) -> Vec<usize> {
        (0..self.n).map(|j| self.deg(j)).collect()
    }
    pub fn masked(&self) -> usize {
        self.t.iter().flatten().count()
    }
}

/// A summand function of a prover unit (test builds only).
#[cfg(any(test, feature = "test-support"))]
pub type Phi = std::sync::Arc<dyn Fn(&[E]) -> E + Send + Sync>;

/// Prover data of 1 unit (CPU reference). Test builds only (review P2-1, C2-1):
/// it holds the masks and the secret tables in plain `Vec<E>`.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone)]
pub struct Unit {
    pub id: UnitId,
    pub shape: Shape,
    pub atoms: Vec<Vec<E>>,
    pub m: Vec<E>,

    pub h: Vec<Vec<E>>,
    pub phi: Phi,
}

#[cfg(any(test, feature = "test-support"))]
impl Unit {
    fn patom(&self, a: usize, y: &[E]) -> E {
        let v = mle(&self.atoms[a], y);
        match self.shape.t[a] {
            Some(t) => v + self.m[a] * kappa(y[t]),
            None => v,
        }
    }
    fn big_phi(&self, y: &[E]) -> E {
        let v: Vec<E> = (0..self.atoms.len()).map(|a| self.patom(a, y)).collect();
        (self.phi)(&v)
    }
    fn h_at(&self, y: &[E]) -> E {
        let mut s = E::zero();
        for (i, hi) in self.h.iter().enumerate() {
            let mut p = E::one();
            for &c in hi {
                s += c * p;
                p *= y[i];
            }
        }
        s
    }
    /// Sum over the cube of H.
    pub fn sum_h(&self) -> E {
        let n = self.shape.n;
        let half = e_u(2).pow([(n - 1) as u64]);
        let mut s = E::zero();
        for hi in &self.h {
            for (k, &c) in hi.iter().enumerate() {
                s += c * if k == 0 { half + half } else { half };
            }
        }
        s
    }
    /// Sum over the cube of the masked summand.
    pub fn truth(&self) -> E {
        let n = self.shape.n;
        (0..1usize << n).fold(E::zero(), |a, b| a + self.big_phi(&bits(b, n)))
    }
    /// The H cells of this unit for an oracle.
    pub fn h_cells(&self) -> Vec<(Cell, E)> {
        let mut o = Vec::new();
        for (i, hi) in self.h.iter().enumerate() {
            for (k, &c) in hi.iter().enumerate() {
                o.push((Cell::H(self.id, i as u8, k as u8), c));
            }
        }
        o
    }
}

/// Transcript order of the unit (test builds only).
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// `mu_t = sumH` absorbed, THEN `eps` squeezed (D23).
    Ordered,
    /// Form Z0 (NX-1): `eps = 1`, nothing squeezed, `mu_t = sumH + value`.
    Z0,
    /// PLANTED, the r1 form: `eps` squeezed first, `mu_t` holds an eps term.
    #[cfg(any(test, feature = "test-support"))]
    EpsInMu,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitProof {
    /// `None` is a masked instance without `mu_t`.
    pub mu_t: Option<E>,
    /// Round messages in form (b): `s(0), s(2), ..., s(d)`.
    pub msgs: Vec<Vec<E>>,
    pub finals: Vec<E>,
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Debug)]
pub struct ProverAux {
    pub eps: E,
    pub r: Vec<E>,
    pub truth: E,
    pub sum_h: E,
}

/// Prove 1 unit (test builds only). `claim_run` is the running claim the verifier holds,
/// `off_val` the target offset (it reaches the closing claim only).
/// `fixed = Some((eps, r))` holds the challenges (rank tests): no transcript.
#[cfg(any(test, feature = "test-support"))]
pub fn prove_unit<F: FsChain>(
    u: &Unit,
    claim_run: E,
    off_val: E,
    tr: &mut F,
    order: Order,
    fixed: Option<(E, &[E])>,
) -> (UnitProof, ProverAux) {
    let n = u.shape.n;
    let sum_h = u.sum_h();
    let truth = u.truth();
    let use_tr = fixed.is_none();
    let (eps, mu) = match order {
        Order::Ordered => {
            if use_tr {
                absorb_ext(tr, MSC_MU_T, &[sum_h]);
            }
            (fixed.map(|f| f.0).unwrap_or_else(|| E::challenge(tr, MSC_EPS)), sum_h)
        }
        Order::Z0 => {
            let mu = sum_h + truth;
            if use_tr {
                absorb_ext(tr, MSC_MU_T, &[mu]);
            }
            (E::one(), mu)
        }
        #[cfg(any(test, feature = "test-support"))]
        Order::EpsInMu => {
            let eps = fixed.map(|f| f.0).unwrap_or_else(|| E::challenge(tr, MSC_EPS));
            let mu = sum_h + eps * (truth - claim_run);
            if use_tr {
                absorb_ext(tr, MSC_MU_T, &[mu]);
            }
            (eps, mu)
        }
    };
    let spread = if order == Order::Ordered { eps * off_val * pow2_inv(n) } else { E::zero() };
    let mut r: Vec<E> = Vec::with_capacity(n);
    let mut msgs = Vec::with_capacity(n);
    for j in 0..n {
        let dj = u.shape.deg(j);
        let mut g = Vec::with_capacity(dj + 1);
        for x in 0..=dj {
            let mut s = E::zero();
            for b in 0..1usize << (n - j - 1) {
                let mut y: Vec<E> = r.clone();
                y.push(e_u(x as u64));
                y.extend(bits(b, n - j - 1));
                s += eps * u.big_phi(&y) + u.h_at(&y) + spread;
            }
            g.push(s);
        }
        let mut msg = vec![g[0]];
        msg.extend_from_slice(&g[2..]);
        match fixed {
            Some((_, rf)) => r.push(rf[j]),
            None => {
                absorb_ext(tr, SC_ROUND, &msg);
                r.push(E::challenge(tr, SC_CH));
            }
        }
        msgs.push(msg);
    }
    let finals: Vec<E> = (0..u.atoms.len()).filter(|&a| u.shape.t[a].is_some()).map(|a| u.patom(a, &r)).collect();
    if use_tr {
        absorb_ext(tr, SC_FINALS, &finals);
    }
    (UnitProof { mu_t: Some(mu), msgs, finals }, ProverAux { eps, r, truth, sum_h })
}

#[derive(Clone, Debug)]
pub struct UnitReplay {
    pub eps: E,
    pub r: Vec<E>,
    pub expected_final: E,
}

/// Verifier replay of 1 unit (M1 to M5 of the masked form).
pub fn verify_unit<F: FsChain>(
    shape: &Shape,
    claim_run: E,
    z0: bool,
    p: &UnitProof,
    tr: &mut F,
) -> Result<UnitReplay, Refusal> {
    let n = shape.n;
    let mu = p.mu_t.ok_or(Refusal::NoMuT)?;
    let ts: Vec<usize> = shape.t.iter().flatten().copied().collect();
    for (i, a) in ts.iter().enumerate() {
        if ts[..i].contains(a) || *a >= n {
            return Err(Refusal::SharedT);
        }
    }
    if p.msgs.len() != n {
        return Err(Refusal::RoundCount);
    }
    for (j, m) in p.msgs.iter().enumerate() {
        if m.len() != shape.deg(j) {
            return Err(Refusal::RoundLen);
        }
    }
    if p.finals.len() != shape.masked() {
        return Err(Refusal::FinalsCount);
    }
    absorb_ext(tr, MSC_MU_T, &[mu]);
    let eps = if z0 { E::one() } else { E::challenge(tr, MSC_EPS) };
    let mut exp = if z0 { mu } else { eps * claim_run + mu };
    let mut r = Vec::with_capacity(n);
    for m in &p.msgs {
        let g0 = m[0];
        let mut evals = vec![g0, exp - g0];
        evals.extend_from_slice(&m[1..]);
        absorb_ext(tr, SC_ROUND, m);
        let rj = E::challenge(tr, SC_CH);
        exp = interp_at(&evals, rj).ok_or(Refusal::RoundLen)?;
        r.push(rj);
    }
    absorb_ext(tr, SC_FINALS, &p.finals);
    if ts.iter().any(|&t| kappa(r[t]).is_zero()) {
        return Err(Refusal::BooleanT);
    }
    Ok(UnitReplay { eps, r, expected_final: exp })
}

// ---------------------------------------------------------------- the gates

/// Clear head values that a version 6 proof must not carry (C3 census).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeadClear {
    pub rowscale_out: Option<Vec<u8>>,
    pub max: Vec<E>,
    pub rho_at: Option<E>,
    pub xi_at: Option<E>,
    pub logits_final: Option<E>,
    pub m_at: Option<[E; 2]>,
    /// `root_p`, `root_q` of a head side.
    pub ft_roots: Vec<E>,
    /// `a0, b0, a1, b1` of a top layer.
    pub ft_top: Vec<E>,
}

impl HeadClear {
    pub fn none() -> Self {
        HeadClear::default()
    }
    pub fn present(&self, f: ClearField) -> bool {
        match f {
            ClearField::RowscaleOut => self.rowscale_out.is_some(),
            ClearField::Max => !self.max.is_empty(),
            ClearField::RhoAt => self.rho_at.is_some(),
            ClearField::XiAt => self.xi_at.is_some(),
            ClearField::LogitsFinal => self.logits_final.is_some(),
            ClearField::MAt => self.m_at.is_some(),
            ClearField::FtRoot => !self.ft_roots.is_empty(),
            ClearField::FtTop => !self.ft_top.is_empty(),
        }
    }
    /// A value that sets exactly the entry `f`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn only(f: ClearField) -> Self {
        let mut c = HeadClear::none();
        match f {
            ClearField::RowscaleOut => c.rowscale_out = Some(vec![7, 8]),
            ClearField::Max => c.max = vec![e_u(5)],
            ClearField::RhoAt => c.rho_at = Some(e_u(5)),
            ClearField::XiAt => c.xi_at = Some(e_u(6)),
            ClearField::LogitsFinal => c.logits_final = Some(e_u(7)),
            ClearField::MAt => c.m_at = Some([e_u(8), e_u(9)]),
            ClearField::FtRoot => c.ft_roots = vec![e_u(10), e_u(11)],
            ClearField::FtTop => c.ft_top = vec![e_u(1), e_u(2), e_u(3), e_u(4)],
        }
        c
    }
}

/// C3 gate over a census, at the key. The census is a parameter only so that
/// a control can run a shorter one (6 names).
pub fn c3_gate_with(byte: u8, c: &HeadClear, census: &[ClearField], key: KeyMode) -> Result<(), Refusal> {
    if !applies(key, byte) {
        return Ok(());
    }
    for &f in census {
        if c.present(f) {
            return Err(Refusal::C3(f));
        }
    }
    Ok(())
}

/// The C3 gate of record: 8 names, exact byte 0xF6.
pub fn c3_gate(byte: u8, c: &HeadClear) -> Result<(), Refusal> {
    c3_gate_with(byte, c, &C3_ORDER, KeyMode::Exact)
}

/// The clear head forms that the sound head verifier still decodes on the
/// plaintext path: the parts 12, 3 and 4 of the clear list (CC-56, CC-57).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadClearForm {
    /// Part 12: `rowscale_out`.
    RowscaleOut,
    /// Part 3: the clear tie sum-check with `logits_final`.
    TieLogitsFinal,
    /// Part 4: the clear norm sum-check with `u_final`, `x_final_final`.
    NormFinals,
    /// The clear `max` scalars of the logit-row proof (tag 3 carries none).
    Max,
    /// The clear `rho_at` of the logit-row proof (tag 3 carries none).
    RhoAt,
    /// The clear `xi_at` of the logit-row proof (tag 3 carries none).
    XiAt,
}

/// Z7 hook: at the exact byte 0xF6 each clear head form is refused by its C3
/// or HN1 name, because the head units of version 6 are the masked units of
/// this module. `Ok(())` at every other byte (0x04, 0xF4, 0xF5 are unchanged).
pub fn clear_head_form_gate(byte: u8, form: HeadClearForm) -> Result<(), Refusal> {
    if !is_v6zk(byte) {
        return Ok(());
    }
    Err(match form {
        HeadClearForm::RowscaleOut => Refusal::C3(ClearField::RowscaleOut),
        HeadClearForm::TieLogitsFinal => Refusal::C3(ClearField::LogitsFinal),
        HeadClearForm::NormFinals => Refusal::Hn1,
        HeadClearForm::Max => Refusal::C3(ClearField::Max),
        HeadClearForm::RhoAt => Refusal::C3(ClearField::RhoAt),
        HeadClearForm::XiAt => Refusal::C3(ClearField::XiAt),
    })
}

/// The clear fields of a logit-row proof as a [`HeadClear`] for the C3 census: `max_len` entries
/// of `max`, and the `rho_at` and `xi_at` scalars when `true` (nonzero on the proof). The tag-3
/// decode sets all three empty, so the census at exact `0xF6` reads 0 of 8 there.
pub fn logit_row_clear(max_len: usize, has_rho_at: bool, has_xi_at: bool) -> HeadClear {
    let mut c = HeadClear::none();
    c.max = vec![E::zero(); max_len];
    c.rho_at = has_rho_at.then(E::one);
    c.xi_at = has_xi_at.then(E::one);
    c
}

/// HN6: at the exact byte, a head row needs the N3 certificate of slot 0, and
/// it must verify for this root and this row count. `Ok(None)`: the byte is
/// inert, or the check is off (control).
fn hn6_verify(
    o: &Opts,
    byte: u8,
    n: usize,
    k: usize,
    root: &[u8; 32],
    cert: Option<&N3Slot0Cert>,
) -> Result<Option<N3Out>, Refusal> {
    if !applies(o.key, byte) {
        return Ok(None);
    }
    match cert {
        None if o.checks.enabled(Check::Hn6) => Err(Refusal::Hn6),
        None => Ok(None),
        // the scale frac of the head units is the frac of the certificate
        Some(_) if k != o.n3.rf as usize => Err(Refusal::N3(N3Name::Params)),
        Some(c) => {
            let out = verify_n3_slot0(&N3Stmt { byte, n, root: *root, slot: 0, params: o.n3 }, c)?;

            crate::resident::reduce::masked_port::p7_note_n3(byte, &out);
            Ok(Some(out))
        }
    }
}

/// W0B-5 live `0xF6` HN6 head-to-N3 Part 7 binding: called by `resident::head::sound` at exact
/// `0xF6` when layer `L - 1` carries a Mode T `n3_final` certificate (cryptographically verified
/// on layer `L - 1` by `verify_layer15_n3_final`, which calls `p7_note_n3`). Records the 64-byte
/// `root || cert_digest` binding for `classa_p7_c1b::bind_oend`; inert outside exact `0xF6`.
pub fn hn6_note_live_head_bind(
    byte: u8,
    root: &[u8; 32],
    cert_digest: &[u8; 32],
) -> Result<(), Refusal> {
    if !zkml_verifier::fasr_next::is_v6zk(byte) {
        return Ok(());
    }
    if *root == [0u8; 32] || *cert_digest == [0u8; 32] {
        return Err(Refusal::Hn6);
    }
    let mut bind = Vec::with_capacity(64);
    bind.extend_from_slice(root);
    bind.extend_from_slice(cert_digest);
    crate::resident::reduce::masked_port::p7_note_head_bind(byte, &bind);
    Ok(())
}

/// The head transcripts absorb the root and the digest of the verified cert
/// before the first unit, so the head units are bound to the cert (E-15).
fn bind_bytes(root: &[u8; 32], digest: Option<&[u8; 32]>) -> Vec<u8> {
    let mut v = root.to_vec();
    if let Some(d) = digest {
        v.extend_from_slice(d);
    }
    v
}

// ---------------------------------------------------------------- head_norm (Part 4)

#[derive(Clone, Debug)]
pub struct HeadNormStmt {
    pub byte: u8,
    pub n: usize,
    pub k: usize,
    /// The head point `a` (`k_point`).
    pub a: Vec<E>,
    /// The incoming masked final of the unembed DS.
    pub a_n: E,
    /// `kappa` at the producer closing of `A_N`.
    pub kappa_n: E,
    /// Raised coordinates of `x` and `u`; the lemma has `(n-1, n-2)`.
    pub t: [usize; 2],
    /// Slot of the scale column; the head slot is 0 at `v = 2L`.
    pub scale_slot: u32,
    /// The commitment root of the head cells (the N3 certificate binds to it).
    pub root: [u8; 32],
    /// The unembed point `r_ds` the incoming claim sits at. Its first `nc`
    /// coordinates are the column point at which the handed claim reads the
    /// activation matrix `Xm` (Z7 Residual 2).
    pub k_point: Vec<E>,
    /// The RF challenge of the tie (provenance, sealed by the tie).
    pub tie_challenge: E,
    /// Where the statement came from. Private: no struct literal outside this
    /// module, and `verify_head_norm` re-checks HN7 against it (Z7 P2-2).
    prov: Prov,
}

/// The provenance of a [`HeadNormStmt`]: the sealed bind of the verified tie it
/// was derived from. Test builds add the bypass of the controls.
#[derive(Clone, Debug)]
enum Prov {
    Sealed(Box<TieBind>),
    #[cfg(any(test, feature = "test-support"))]
    Unbound,
}

impl HeadNormStmt {
    /// The only production constructor (C2-3, HN7): the statement comes from a
    /// verified `HeadTieOut` for the same root. Point, challenge, root and the
    /// masked value are taken together from the sealed tie, never value-only.
    pub fn from_tie(tie: &HeadTieOut, expect_root: &[u8; 32], k: usize) -> Result<Self, Refusal> {
        let b = &tie.bind;
        let n = b.n;
        if !is_v6zk(b.byte) || !b.intact() || n < 2 {
            return Err(Refusal::Hn7);
        }
        if tie.a_n != b.a_n || tie.kappa_n != b.kappa_n || tie.r_rf != b.r_rf || tie.r_ds != b.r_ds || tie.r_m != b.r_m {
            return Err(Refusal::Hn7);
        }
        if b.root != *expect_root || b.r_rf.len() != n || b.r_ds.len() != n {
            return Err(Refusal::Hn7);
        }
        Ok(HeadNormStmt {
            byte: b.byte,
            n,
            k,
            a: b.r_rf.clone(),
            a_n: b.a_n,
            kappa_n: b.kappa_n,
            t: [n - 1, n - 2],
            scale_slot: 0,
            root: b.root,
            k_point: b.r_ds.clone(),
            tie_challenge: b.eps_rf,
            prov: Prov::Sealed(Box::new(b.clone())),
        })
    }

    /// HN7 at the type (Z7 P2-2): every field that the tie fixes equals the
    /// sealed bind this statement carries. A statement edited after `from_tie`
    /// fails here, whatever the caller did. `t` and `scale_slot` are not tie
    /// data: HN3 and HN5 refuse them.
    fn check_hn7(&self) -> Result<(), Refusal> {
        match &self.prov {
            Prov::Sealed(b) => {
                let same = is_v6zk(b.byte)
                    && b.intact()
                    && b.n >= 2
                    && self.byte == b.byte
                    && self.n == b.n
                    && self.a == b.r_rf
                    && self.a_n == b.a_n
                    && self.kappa_n == b.kappa_n
                    && self.k_point == b.r_ds
                    && self.root == b.root
                    && self.tie_challenge == b.eps_rf;
                if same { Ok(()) } else { Err(Refusal::Hn7) }
            }
            #[cfg(any(test, feature = "test-support"))]
            Prov::Unbound => Ok(()),
        }
    }

    /// A statement that skips the derivation (test builds only): the control
    /// that shows HN7, and the fixtures of the algebra tests.
    #[cfg(any(test, feature = "test-support"))]
    #[allow(clippy::too_many_arguments)]
    pub fn unbound(
        byte: u8,
        n: usize,
        k: usize,
        a: Vec<E>,
        a_n: E,
        kappa_n: E,
        root: [u8; 32],
        k_point: Vec<E>,
        tie_challenge: E,
    ) -> Self {
        HeadNormStmt { byte, n, k, a, a_n, kappa_n, t: [n - 1, n - 2], scale_slot: 0, root, k_point, tie_challenge, prov: Prov::Unbound }
    }
}

/// The head norm wire. The 3 clear fields are the version 4 form.
#[derive(Clone, Debug)]
pub struct HeadNormWire {
    pub unit: UnitProof,
    pub u_final: Option<E>,
    pub x_final_final: Option<E>,
    pub normed_final: Option<E>,
}

/// Prover data of head_norm (all cells committed or masked). Test builds only.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Debug)]
pub struct HeadNormWitness {
    pub x: Vec<E>,
    /// The committed integer scale column, slot 0.
    pub rs: Vec<E>,
    pub m_x: E,
    pub m_u: E,
    pub m_n: E,
    pub h: Vec<Vec<E>>,
    /// The digest of the N3 cert the prover binds (`None`: root only).
    pub n3_digest: Option<[u8; 32]>,
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Clone)]
pub struct HeadNormAux {
    pub unit: Unit,
    pub aux: ProverAux,
}

pub fn head_norm_shape(n: usize, t: [usize; 2]) -> Shape {
    Shape { n, base_deg: 2, t: vec![Some(t[0]), Some(t[1])] }
}

/// The degrees of the round-mask block of head_norm.
pub fn head_norm_degs(n: usize) -> Vec<usize> {
    head_norm_shape(n, [n - 1, n - 2]).degs()
}

#[cfg(any(test, feature = "test-support"))]
fn mul2(v: &[E]) -> E {
    v[0] * v[1]
}

/// The prover unit of head_norm: atoms `x` and `u = eq(a, .) rs 2^-k`.
#[cfg(any(test, feature = "test-support"))]
pub fn head_norm_unit(st: &HeadNormStmt, w: &HeadNormWitness) -> Unit {
    let n = st.n;
    let eqa = eq_tab(&st.a);
    let inv2k = pow2_inv(st.k);
    let us: Vec<E> = (0..1usize << n).map(|s| eqa[s] * w.rs[s] * inv2k).collect();
    Unit {
        id: UnitId::Rn,
        shape: head_norm_shape(n, st.t),
        atoms: vec![w.x.clone(), us],
        m: vec![w.m_x, w.m_u],
        h: w.h.clone(),
        phi: std::sync::Arc::new(mul2),
    }
}

/// The honest prover of head_norm at exact 0xF6 (test builds only). `order` is `Ordered` in
/// every honest run; a control passes the planted order.
#[cfg(any(test, feature = "test-support"))]
pub fn prove_head_norm<F: FsChain>(
    st: &HeadNormStmt,
    w: &HeadNormWitness,
    tr: &mut F,
    order: Order,
) -> (HeadNormWire, HeadNormAux) {
    let unit = head_norm_unit(st, w);
    let mut ctx = vec![st.a_n];
    ctx.extend_from_slice(&st.a);
    absorb_ext(tr, GLOBAL_STATEMENT, &ctx);
    tr.absorb(N3_BIND, &bind_bytes(&st.root, w.n3_digest.as_ref()));
    let (p, aux) = prove_unit(&unit, st.a_n, w.m_n * st.kappa_n, tr, order, None);
    (HeadNormWire { unit: p, u_final: None, x_final_final: None, normed_final: None }, HeadNormAux { unit, aux })
}

#[derive(Clone, Debug)]
pub struct HeadNormOut {
    /// SIGMA' and ULINK: the head claims of `Lambda`.
    pub lambda: Vec<Claim>,
    /// The claim handed to the layer chain (producer of layer L-1).
    pub handed: Claim,
    pub eps: E,
    pub r: Vec<E>,
    /// The verified N3 certificate output (its claims go to `Lambda`).
    pub n3: Option<N3Out>,
}

/// The claims of head_norm from the replayed end point. Split out so that a
/// control can feed a degenerate point (HN4).
pub fn head_norm_claims(
    st: &HeadNormStmt,
    eps: E,
    r: &[E],
    expected_final: E,
    finals: &[E],
    o: &Opts,
) -> Result<HeadNormOut, Refusal> {
    let n = st.n;
    if finals.len() != 2 || r.len() != n || st.a.len() != n {
        return Err(Refusal::StmtShape);
    }
    let (ax, au) = (finals[0], finals[1]);
    let degs = head_norm_degs(n);
    // SIGMA': H(r) + eps kappa_N 2^-n m_N = expected_final - eps A_x A_u
    let mut fs = form_h_at(UnitId::Rn, &degs, r);
    fs.add(Cell::Mask(MaskId::Mn), eps * st.kappa_n * pow2_inv(n));
    let sigma = Claim { kind: ClaimKind::SigmaN, form: fs, value: expected_final - eps * ax * au };
    // ULINK: u~(r) = C 2^-k rs~(z), plus the mask term of the u final
    let (c, z) = fuse_eq_points(&st.a, r, o.checks.enabled(Check::Hn4)).ok_or(Refusal::Hn4)?;
    let eqz = eq_tab(&z);
    let inv2k = pow2_inv(st.k);
    let mut fu = LinForm::new();
    for (s, &q) in eqz.iter().enumerate() {
        fu.add(Cell::Rs(s as u32), c * inv2k * q);
    }
    fu.add(Cell::Mask(MaskId::Mu), kappa(r[st.t[1]]));
    let ulink = Claim { kind: ClaimKind::Ulink, form: fu, value: au };
    // handed: x~(r) + kappa(r[t0]) m_x = A_x at the producer of layer L-1. `x` is the column fold
    // of the activation matrix `Xm` that the N3 certificate reads, at the column point `z` (the
    // first `nc` coordinates of the unembed point). The claim is on those same cells, so the
    // matrix the head consumes is the matrix the certificate certifies (Z7 Residual 2). The point
    // `r` is drawn after the certificate digest is absorbed (`N3_BIND`) and `z` is the tie's.
    let eqr = eq_tab(r);
    let mut fx = LinForm::new();
    if o.checks.enabled(Check::XmTie) {
        let nc = o.n3.nc;
        if nc == 0 || n + nc > 28 || st.k_point.len() < nc {
            return Err(Refusal::StmtShape);
        }
        let eqz = eq_tab(&st.k_point[..nc]);
        for (s, &q) in eqr.iter().enumerate() {
            for (c, &w) in eqz.iter().enumerate() {
                fx.add(Cell::Xm(((s << nc) | c) as u32), q * w);
            }
        }
    } else {
        // CONTROL (never built: `Checks::off` is test-only): the legacy cell family `X`
        for (s, &q) in eqr.iter().enumerate() {
            fx.add(Cell::X(s as u32), q);
        }
    }
    fx.add(Cell::Mask(MaskId::Mx), kappa(r[st.t[0]]));
    let handed = Claim { kind: ClaimKind::Handed, form: fx, value: ax };
    Ok(HeadNormOut { lambda: vec![sigma, ulink], handed, eps, r: r.to_vec(), n3: None })
}

/// The verifier of head_norm. `Ok(None)`: the byte is not 0xF6 and the module
/// is inert. Gates run before the first transcript event.
pub fn verify_head_norm<F: FsChain>(
    st: &HeadNormStmt,
    w: &HeadNormWire,
    cert: Option<&N3Slot0Cert>,
    tr: &mut F,
    o: &Opts,
) -> Result<Option<HeadNormOut>, Refusal> {
    if !applies(o.key, st.byte) {
        return Ok(None);
    }
    if w.u_final.is_some() || w.x_final_final.is_some() || w.normed_final.is_some() || w.unit.mu_t.is_none() {
        return Err(Refusal::Hn1);
    }
    // HN7 at the type: re-derived here, not left to the caller (Z7 P2-2)
    st.check_hn7()?;
    let n = st.n;
    let n3 = hn6_verify(o, st.byte, n, st.k, &st.root, cert)?;
    if n < 2 || st.a.len() != n || st.k > 64 {
        return Err(Refusal::StmtShape);
    }
    if st.t != [n - 1, n - 2] {
        return Err(Refusal::Hn3);
    }
    if st.scale_slot != 0 {
        return Err(Refusal::Hn5);
    }
    if st.kappa_n.is_zero() {
        return Err(Refusal::BooleanT);
    }
    let shape = head_norm_shape(n, st.t);
    let mut ctx = vec![st.a_n];
    ctx.extend_from_slice(&st.a);
    absorb_ext(tr, GLOBAL_STATEMENT, &ctx);
    let n3_bind = bind_bytes(&st.root, n3.as_ref().map(|x| &x.digest));
    tr.absorb(N3_BIND, &n3_bind);
    let rp = verify_unit(&shape, st.a_n, false, &w.unit, tr)?;
    let mut out = head_norm_claims(st, rp.eps, &rp.r, rp.expected_final, &w.unit.finals, o)?;
    out.n3 = n3;
    crate::resident::reduce::masked_port::p7_note_head_bind(st.byte, &n3_bind);
    Ok(Some(out))
}

// ---------------------------------------------------------------- head tie (Parts 3, 12)

#[derive(Clone, Debug)]
pub struct HeadTieStmt {
    pub byte: u8,
    pub n: usize,
    pub k: usize,
    /// The public rho powers.
    pub q0: Vec<E>,
    /// The commitment root of the head cells.
    pub root: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct HeadTieWire {
    pub rf: UnitProof,
    pub ds: UnitProof,
    pub mh: UnitProof,
    pub clear: HeadClear,
}

/// Prover tables of the head tie (the prover's view; the oracle holds the
/// committed copies). Test builds only.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Debug)]
pub struct HeadTieWitness {
    /// Committed logit rows as the prover folds them.
    pub mv: Vec<E>,
    /// Scale column as the prover uses it in RF.
    pub rs: Vec<E>,
    /// What the unembed produces (the target of DS).
    pub l_true: Vec<E>,
    pub w_cols: Vec<E>,
    /// `N[1..]`; `N[0]` is solved so that DS proves `l_true~(r_rf)`.
    pub n_tail: Vec<E>,
    pub m_u_rf: E,
    pub m_n: E,
    pub m_m: E,
    pub h_rf: Vec<Vec<E>>,
    pub h_ds: Vec<Vec<E>>,
    pub h_m: Vec<Vec<E>>,
    /// The digest of the N3 cert the prover binds (`None`: root only).
    pub n3_digest: Option<[u8; 32]>,
}

/// Transcript orders of the 3 units (honest: `Ordered`, `Z0`, `Z0`).
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug)]
pub struct TieOrders {
    pub rf: Order,
    pub ds: Order,
    pub mh: Order,
}

#[cfg(any(test, feature = "test-support"))]
impl Default for TieOrders {
    fn default() -> Self {
        TieOrders { rf: Order::Ordered, ds: Order::Z0, mh: Order::Z0 }
    }
}

pub fn rf_shape(n: usize) -> Shape {
    Shape { n, base_deg: 2, t: vec![None, None, Some(n - 1), None] }
}

pub fn ds_shape(n: usize) -> Shape {
    Shape { n, base_deg: 2, t: vec![Some(n - 1), None] }
}

pub fn mh_shape(n: usize) -> Shape {
    Shape { n, base_deg: 2, t: vec![None, Some(n - 1)] }
}

#[cfg(any(test, feature = "test-support"))]
fn rf_phi(v: &[E]) -> E {
    v[0] * v[1] - v[2] * v[3]
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Clone)]
pub struct HeadTieAux {
    pub rf: Unit,
    pub ds: Unit,
    pub mh: Unit,
    pub aux_rf: ProverAux,
    pub aux_ds: ProverAux,
    pub aux_mh: ProverAux,
    /// `L~(r_rf)` the unembed value that DS proves.
    pub l_at_r: E,
}

#[cfg(any(test, feature = "test-support"))]
pub fn prove_head_tie<F: FsChain>(
    st: &HeadTieStmt,
    w: &HeadTieWitness,
    tr: &mut F,
    ord: TieOrders,
) -> (HeadTieWire, HeadTieAux) {
    let n = st.n;
    let inv2k = pow2_inv(st.k);
    let u_p: Vec<E> = w.rs.iter().map(|&x| x * inv2k).collect();
    let l_p: Vec<E> = u_p.iter().zip(&w.mv).map(|(&u, &m)| u * m).collect();
    let mh_p: Vec<E> = st.q0.iter().zip(&w.mv).map(|(&q, &m)| q * m).collect();
    let rf = Unit {
        id: UnitId::Rf,
        shape: rf_shape(n),
        atoms: vec![st.q0.clone(), l_p, u_p, mh_p],
        m: vec![E::zero(), E::zero(), w.m_u_rf, E::zero()],
        h: w.h_rf.clone(),
        phi: std::sync::Arc::new(rf_phi),
    };
    absorb_ext(tr, GLOBAL_STATEMENT, &st.q0);
    tr.absorb(N3_BIND, &bind_bytes(&st.root, w.n3_digest.as_ref()));
    let (p_rf, aux_rf) = prove_unit(&rf, E::zero(), E::zero(), tr, ord.rf, None);
    let r_rf = aux_rf.r.clone();
    // DS: N[0] is solved so that sum N W = L~(r_rf) of the true unembed output
    let l_at_r = mle(&w.l_true, &r_rf);
    let mut nt = vec![E::zero()];
    nt.extend_from_slice(&w.n_tail);
    let rest = (1..nt.len()).fold(E::zero(), |a, k| a + nt[k] * w.w_cols[k]);
    nt[0] = (l_at_r - rest) * w.w_cols[0].inverse().expect("W[0] is nonzero");
    let ds = Unit {
        id: UnitId::Ds,
        shape: ds_shape(n),
        atoms: vec![nt, w.w_cols.clone()],
        m: vec![w.m_n, E::zero()],
        h: w.h_ds.clone(),
        phi: std::sync::Arc::new(mul2),
    };
    absorb_ext(tr, GLOBAL_STATEMENT, &r_rf);
    let (p_ds, aux_ds) = prove_unit(&ds, E::zero(), E::zero(), tr, ord.ds, None);
    let eqr = eq_tab(&r_rf);
    let wv: Vec<E> = st.q0.iter().zip(&eqr).map(|(&q, &e)| q * e).collect();
    let mh = Unit {
        id: UnitId::Mh,
        shape: mh_shape(n),
        atoms: vec![wv, w.mv.clone()],
        m: vec![E::zero(), w.m_m],
        h: w.h_m.clone(),
        phi: std::sync::Arc::new(mul2),
    };
    absorb_ext(tr, GLOBAL_STATEMENT, &r_rf);
    let (p_m, aux_mh) = prove_unit(&mh, E::zero(), E::zero(), tr, ord.mh, None);
    (
        HeadTieWire { rf: p_rf, ds: p_ds, mh: p_m, clear: HeadClear::none() },
        HeadTieAux { rf, ds, mh, aux_rf, aux_ds, aux_mh, l_at_r },
    )
}

#[derive(Clone, Debug)]
pub struct HeadTieOut {
    /// LINK, SIGMA_DS, SIGMA_M, ULINK (RF), XCLOSE_M: 0 wire bytes.
    pub lambda: Vec<Claim>,
    /// `A_N`, the masked final of DS: the incoming claim of head_norm.
    pub a_n: E,
    /// `kappa` at the raised coordinate of DS.
    pub kappa_n: E,
    pub r_rf: Vec<E>,
    pub r_ds: Vec<E>,
    pub r_m: Vec<E>,
    /// The verified N3 certificate output (its claims go to `Lambda`).
    pub n3: Option<N3Out>,
    /// The sealed binding of this tie (point, challenge, root and value).
    pub bind: TieBind,
}

/// What a verified tie hands to head_norm: the point, the challenge, the root
/// and the masked value together, under a seal only `verify_head_tie` makes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TieBind {
    pub byte: u8,
    pub n: usize,
    pub root: [u8; 32],
    pub r_rf: Vec<E>,
    pub r_ds: Vec<E>,
    pub r_m: Vec<E>,
    pub eps_rf: E,
    pub a_n: E,
    pub kappa_n: E,
    seal: [u8; 32],
}

impl TieBind {
    fn seal_of(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key("fasr head tie seal v1");
        h.update(&[self.byte]);
        h.update(&(self.n as u64).to_le_bytes());
        h.update(&self.root);
        for v in [&self.r_rf, &self.r_ds, &self.r_m] {
            h.update(&(v.len() as u64).to_le_bytes());
            h.update(&ext_bytes(v));
        }
        h.update(&ext_bytes(&[self.eps_rf, self.a_n, self.kappa_n]));
        *h.finalize().as_bytes()
    }
    /// The seal covers every field: an edited copy is not intact.
    pub fn intact(&self) -> bool {
        self.seal == self.seal_of()
    }
    /// Re-seal after an edit (test builds only: the type is `non_exhaustive`
    /// with a private field, so no other crate builds or edits a `TieBind`).
    #[cfg(any(test, feature = "test-support"))]
    pub fn reseal_for_test(mut self) -> Self {
        self.seal = self.seal_of();
        self
    }
}

/// The verifier of the head tie. `Ok(None)`: not 0xF6, inert.
pub fn verify_head_tie<F: FsChain>(
    st: &HeadTieStmt,
    w: &HeadTieWire,
    cert: Option<&N3Slot0Cert>,
    tr: &mut F,
    o: &Opts,
) -> Result<Option<HeadTieOut>, Refusal> {
    if !applies(o.key, st.byte) {
        return Ok(None);
    }
    c3_gate_with(st.byte, &w.clear, &C3_ORDER, o.key)?;
    let n = st.n;
    let n3 = hn6_verify(o, st.byte, n, st.k, &st.root, cert)?;
    if n < 2 || st.q0.len() != 1usize << n || st.k > 64 {
        return Err(Refusal::StmtShape);
    }
    absorb_ext(tr, GLOBAL_STATEMENT, &st.q0);
    let n3_bind = bind_bytes(&st.root, n3.as_ref().map(|x| &x.digest));
    tr.absorb(N3_BIND, &n3_bind);
    let rf = verify_unit(&rf_shape(n), E::zero(), false, &w.rf, tr)?;
    absorb_ext(tr, GLOBAL_STATEMENT, &rf.r);
    let ds = verify_unit(&ds_shape(n), E::zero(), true, &w.ds, tr)?;
    absorb_ext(tr, GLOBAL_STATEMENT, &rf.r);
    let mh = verify_unit(&mh_shape(n), E::zero(), true, &w.mh, tr)?;
    let (a_u, a_n, a_m) = (w.rf.finals[0], w.ds.finals[0], w.mh.finals[0]);
    let (mu_ds, mu_m) = (w.ds.mu_t.ok_or(Refusal::NoMuT)?, w.mh.mu_t.ok_or(Refusal::NoMuT)?);
    let q0r = mle(&st.q0, &rf.r);
    let (d_rf, d_ds, d_m) = (rf_shape(n).degs(), ds_shape(n).degs(), mh_shape(n).degs());
    // LINK: the RF end test with L~(r) = mu_DS - sumH_DS and mh~(r) = mu_M - sumH_M
    let mut fl = form_h_at(UnitId::Rf, &d_rf, &rf.r);
    fl.add_scaled(-(rf.eps * q0r), &form_sum_h(UnitId::Ds, n, &d_ds));
    fl.add_scaled(rf.eps * a_u, &form_sum_h(UnitId::Mh, n, &d_m));
    let link = Claim {
        kind: ClaimKind::Link,
        form: fl,
        value: rf.expected_final - rf.eps * q0r * mu_ds + rf.eps * a_u * mu_m,
    };
    // SIGMA_DS: H_DS(r) + A_N W~(r) on the committed W (no weight-side final)
    let eq_ds = eq_tab(&ds.r);
    let mut fd = form_h_at(UnitId::Ds, &d_ds, &ds.r);
    for (s, &q) in eq_ds.iter().enumerate() {
        fd.add(Cell::W(s as u32), a_n * q);
    }
    let sigma_ds = Claim { kind: ClaimKind::SigmaDs, form: fd, value: ds.expected_final };
    // SIGMA_M: H_M(r) = expected - w~(r) A_M
    let eqr = eq_tab(&rf.r);
    let wv: Vec<E> = st.q0.iter().zip(&eqr).map(|(&q, &e)| q * e).collect();
    let sigma_m = Claim {
        kind: ClaimKind::SigmaM,
        form: form_h_at(UnitId::Mh, &d_m, &mh.r),
        value: mh.expected_final - mle(&wv, &mh.r) * a_m,
    };
    // ULINK (RF): u~(r) on the scale column + the mask term of the u final
    let inv2k = pow2_inv(st.k);
    let mut fu = LinForm::new();
    for (s, &q) in eqr.iter().enumerate() {
        fu.add(Cell::Rs(s as u32), inv2k * q);
    }
    fu.add(Cell::Mask(MaskId::MuRf), kappa(rf.r[n - 1]));
    let ulink = Claim { kind: ClaimKind::UlinkRf, form: fu, value: a_u };
    // XCLOSE_M: the committed logit rows at the M point
    let eq_m = eq_tab(&mh.r);
    let mut fm = LinForm::new();
    for (s, &q) in eq_m.iter().enumerate() {
        fm.add(Cell::Mv(s as u32), q);
    }
    fm.add(Cell::Mask(MaskId::Mm), kappa(mh.r[n - 1]));
    let xclose = Claim { kind: ClaimKind::XcloseM, form: fm, value: a_m };
    let kappa_n = kappa(ds.r[n - 1]);
    let mut bind = TieBind {
        byte: st.byte,
        n,
        root: st.root,
        r_rf: rf.r.clone(),
        r_ds: ds.r.clone(),
        r_m: mh.r.clone(),
        eps_rf: rf.eps,
        a_n,
        kappa_n,
        seal: [0; 32],
    };
    bind.seal = bind.seal_of();
    crate::resident::reduce::masked_port::p7_note_head_bind(st.byte, &n3_bind);
    Ok(Some(HeadTieOut {
        lambda: vec![link, sigma_ds, sigma_m, ulink, xclose],
        a_n,
        kappa_n,
        r_rf: rf.r,
        r_ds: ds.r,
        r_m: mh.r,
        n3,
        bind,
    }))
}

// ---------------------------------------------------------------- table unit (Q-c4 model)

/// The multiplicity side of Q-c4. A MODEL of the flat sum-check of
/// `m * Dinv`; the tree form is OWED to Z-GKR (C3-5, O-2), so the head FT
/// roots and top children stay refused by C3-root and C3-top.
#[derive(Clone, Debug)]
pub struct TableStmt {
    pub byte: u8,
    pub n: usize,
    pub inst: u8,
    /// `1 / (alpha - t)` per table entry (public).
    pub dinv: Vec<E>,
    /// The witness-side masked final that the table side must match.
    pub a_w: E,
    pub kappa_w: E,
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Debug)]
pub struct TableWitness {
    /// The multiplicity column as the prover uses it.
    pub mt: Vec<E>,
    pub m_p: E,
    pub m_w: E,
    pub h: Vec<Vec<E>>,
}

pub fn table_shape(n: usize) -> Shape {
    Shape { n, base_deg: 2, t: vec![None, Some(n - 1)] }
}

#[cfg(any(test, feature = "test-support"))]
pub fn prove_table<F: FsChain>(st: &TableStmt, w: &TableWitness, tr: &mut F, order: Order) -> (UnitProof, Unit, ProverAux) {
    let u = Unit {
        id: UnitId::Tb(st.inst),
        shape: table_shape(st.n),
        atoms: vec![st.dinv.clone(), w.mt.clone()],
        m: vec![E::zero(), w.m_p],
        h: w.h.clone(),
        phi: std::sync::Arc::new(mul2),
    };
    absorb_ext(tr, GLOBAL_STATEMENT, &[st.a_w]);
    let (p, aux) = prove_unit(&u, st.a_w, w.m_w * st.kappa_w, tr, order, None);
    (p, u, aux)
}

#[derive(Clone, Debug)]
pub struct TableOut {
    pub lambda: Vec<Claim>,
}

impl Refusal {
    /// The name the flat table form was refused under before the tree form was wired (`S4_WA`, `S4-05`).
    #[allow(non_upper_case_globals)]
    pub const TreeFormOwed: Refusal = Refusal::FlatTableForm;
}

/// The verifier of the FLAT table side at 0xF6 (C2-2): the table-only form is NOT a proof of the
/// multiplicities (no FT root, no top child), so at the exact byte every flat `UnitProof` is refused by name
/// ([`Refusal::FlatTableForm`]). The table side of 0xF6 is the tree form: [`verify_table_via_head_ft`].
/// `Ok(None)` at any other byte. The model of the flat form is `verify_table_model` (test builds only).
pub fn verify_table<F: FsChain>(
    st: &TableStmt,
    p: &UnitProof,
    clear_m_at: Option<[E; 2]>,
    tr: &mut F,
    o: &Opts,
) -> Result<Option<TableOut>, Refusal> {
    let _ = (p, &tr);
    if !applies(o.key, st.byte) {
        return Ok(None);
    }
    if clear_m_at.is_some() {
        return Err(Refusal::C3(ClearField::MAt));
    }
    Err(Refusal::FlatTableForm)
}

/// The table side of 0xF6 as the tree form (`S4-05`): the multiplicities are proven by the masked head FT
/// (`rtie_c1b::head_ft`, 2 instances, 96 `O_end` claims bound by `head_ft::bind_oend`), so this adds no claim
/// of its own (`lambda` empty). It accepts only when `head_ft` holds a verified record for this proof, and
/// refuses a clear `m_at` and a missing record by name. `Ok(None)` at any other byte.
pub fn verify_table_via_head_ft(
    st: &TableStmt,
    clear_m_at: Option<[E; 2]>,
    o: &Opts,
) -> Result<Option<TableOut>, Refusal> {
    if !applies(o.key, st.byte) {
        return Ok(None);
    }
    if clear_m_at.is_some() {
        return Err(Refusal::C3(ClearField::MAt));
    }
    if !crate::skel::v4v::rtie_c1b::head_ft::has_pending() {
        return Err(Refusal::HeadFtMissing);
    }
    Ok(Some(TableOut { lambda: Vec::new() }))
}

/// The flat model of the table side (test builds only; the tree form is OWED).
#[cfg(any(test, feature = "test-support"))]
pub fn verify_table_model<F: FsChain>(
    st: &TableStmt,
    p: &UnitProof,
    clear_m_at: Option<[E; 2]>,
    tr: &mut F,
    o: &Opts,
) -> Result<Option<TableOut>, Refusal> {
    if !applies(o.key, st.byte) {
        return Ok(None);
    }
    if clear_m_at.is_some() {
        return Err(Refusal::C3(ClearField::MAt));
    }
    let n = st.n;
    if n < 2 || st.dinv.len() != 1usize << n {
        return Err(Refusal::StmtShape);
    }
    if st.kappa_w.is_zero() {
        return Err(Refusal::BooleanT);
    }
    absorb_ext(tr, GLOBAL_STATEMENT, &[st.a_w]);
    let rp = verify_unit(&table_shape(n), st.a_w, false, p, tr)?;
    let a_p = p.finals[0];
    let degs = table_shape(n).degs();
    // SIGMA_T': H(r) + eps kappa_W 2^-n m_W = expected - eps Dinv~(r) A_p
    let mut fs = form_h_at(UnitId::Tb(st.inst), &degs, &rp.r);
    fs.add(Cell::Mask(MaskId::Mw(st.inst)), rp.eps * st.kappa_w * pow2_inv(n));
    let sigma = Claim {
        kind: ClaimKind::SigmaT(st.inst),
        form: fs,
        value: rp.expected_final - rp.eps * mle(&st.dinv, &rp.r) * a_p,
    };
    // XCLOSE_T: the multiplicity column at the end point + the pad cell
    let eq = eq_tab(&rp.r);
    let mut fx = LinForm::new();
    for (j, &q) in eq.iter().enumerate() {
        fx.add(Cell::Mcol(j as u32), q);
    }
    fx.add(Cell::Mask(MaskId::Mp(st.inst)), kappa(rp.r[n - 1]));
    let xclose = Claim { kind: ClaimKind::XcloseT(st.inst), form: fx, value: a_p };
    Ok(Some(TableOut { lambda: vec![sigma, xclose] }))
}

// ---------------------------------------------------------------- round-mask map and rank

/// The H-linear part of a unit's wire (`mu_t`, then each round message in
/// form (b)) as a matrix over the H cells, built analytically for any `n`.
/// It does not depend on `eps`. Rows `1 + sum deg`, columns `sum (deg + 1)`.
pub fn round_mask_map(n: usize, degs: &[usize], r: &[E]) -> Vec<Vec<E>> {
    let order: Vec<(usize, usize)> = (0..n).flat_map(|i| (0..=degs[i]).map(move |k| (i, k))).collect();
    let half = e_u(2).pow([(n - 1) as u64]);
    let mut rows = vec![order.iter().map(|&(_i, k)| if k == 0 { half + half } else { half }).collect::<Vec<E>>()];
    for j in 0..n {
        let xs: Vec<usize> = std::iter::once(0).chain(2..=degs[j]).collect();
        for x in xs {
            let row = order
                .iter()
                .map(|&(i, k)| {
                    if i < j {
                        e_u(2).pow([(n - j - 1) as u64]) * r[i].pow([k as u64])
                    } else if i == j {
                        e_u(2).pow([(n - j - 1) as u64]) * e_u(x as u64).pow([k as u64])
                    } else {
                        let c = if k == 0 { e_u(2) } else { E::one() };
                        if n >= j + 2 { e_u(2).pow([(n - j - 2) as u64]) * c } else { E::zero() }
                    }
                })
                .collect();
            rows.push(row);
        }
    }
    rows
}

/// Rank of a matrix over E.
pub fn rank_e(rows: &[Vec<E>]) -> usize {
    let mut m: Vec<Vec<E>> = rows.to_vec();
    let ncol = m.first().map_or(0, |r| r.len());
    let mut rk = 0;
    for c in 0..ncol {
        let Some(p) = (rk..m.len()).find(|&i| !m[i][c].is_zero()) else { continue };
        m.swap(rk, p);
        let iv = m[rk][c].inverse().expect("pivot is nonzero");
        for x in m[rk].iter_mut() {
            *x *= iv;
        }
        for i in 0..m.len() {
            if i != rk && !m[i][c].is_zero() {
                let f = m[i][c];
                let pr = m[rk].clone();
                for (x, y) in m[i].iter_mut().zip(pr) {
                    *x -= f * y;
                }
            }
        }
        rk += 1;
    }
    rk
}

/// A solution `x` of `M x = d`, when one exists.
pub fn solve_e(rows: &[Vec<E>], d: &[E]) -> Option<Vec<E>> {
    let ncol = rows.first().map_or(0, |r| r.len());
    let mut m: Vec<Vec<E>> = rows.iter().zip(d).map(|(r, &b)| r.iter().copied().chain(std::iter::once(b)).collect()).collect();
    let mut piv = Vec::new();
    let mut rk = 0;
    for c in 0..ncol {
        let Some(p) = (rk..m.len()).find(|&i| !m[i][c].is_zero()) else { continue };
        m.swap(rk, p);
        let iv = m[rk][c].inverse().expect("pivot is nonzero");
        for x in m[rk].iter_mut() {
            *x *= iv;
        }
        for i in 0..m.len() {
            if i != rk && !m[i][c].is_zero() {
                let f = m[i][c];
                let pr = m[rk].clone();
                for (x, y) in m[i].iter_mut().zip(pr) {
                    *x -= f * y;
                }
            }
        }
        piv.push(c);
        rk += 1;
    }
    if (rk..m.len()).any(|i| !m[i][ncol].is_zero()) {
        return None;
    }
    let mut x = vec![E::zero(); ncol];
    for (i, &c) in piv.iter().enumerate() {
        x[c] = m[i][ncol];
    }
    Some(x)
}

// ---------------------------------------------------------------- test fixtures

#[cfg(any(test, feature = "test-support"))]
pub mod fixtures {
    //! Deterministic fixtures for the tests (witness data from a fixed PRNG).
    use super::*;
    use crate::fasr_next::fs::{Blake3Chain, Event, KIND_ABSORB, KIND_SQUEEZE};
    use crate::fasr_next::n3_slot0::{N3Fix, n3_fix};

    /// splitmix64: test data only, never a mask source.
    pub struct Prng(pub u64);

    impl Prng {
        pub fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        pub fn base(&mut self) -> B {
            B::from(self.next_u64() % 0xFFFF_FFFF_0000_0001)
        }
        pub fn ext(&mut self) -> E {
            E::from_coords(&[self.base(), self.base(), self.base()]).expect("3 coordinates")
        }
        pub fn ext_n(&mut self, n: usize) -> Vec<E> {
            (0..n).map(|_| self.ext()).collect()
        }
        /// An odd integer scale below 2^20 (a committed `rs` entry).
        pub fn scale(&mut self) -> E {
            e_u((self.next_u64() % (1 << 20)) * 2 + 1)
        }
        pub fn block(&mut self, degs: &[usize]) -> Vec<Vec<E>> {
            degs.iter().map(|&d| self.ext_n(d + 1)).collect()
        }
    }

    pub fn chain(label: &str) -> Blake3Chain {
        Blake3Chain::new(label.as_bytes(), 7, <E as ChallengeField>::FIELD_ID, &[0u8; 32])
    }

    pub fn is_abs(e: &Event, tag: &[u8]) -> bool {
        e.kind == KIND_ABSORB && e.tag == tag
    }

    pub fn is_sq(e: &Event, tag: &[u8]) -> bool {
        e.kind == KIND_SQUEEZE && e.tag == tag
    }

    /// D23: after the context, `mu_t` absorbed strictly BEFORE `eps` is
    /// squeezed, and `eps` before the first round message.
    pub fn order_ok(ev: &[Event]) -> bool {
        let i_mu = ev.iter().position(|e| is_abs(e, b"msc/mu_t"));
        let i_eps = ev.iter().position(|e| is_sq(e, b"msc/eps"));
        let i_r0 = ev.iter().position(|e| is_abs(e, b"sc/round"));
        matches!((i_mu, i_eps, i_r0), (Some(a), Some(b), Some(c)) if a < b && b < c)
    }

    /// Form Z0: no `eps` squeeze, `mu_t` absorbed before the first round.
    pub fn z0_ok(ev: &[Event]) -> bool {
        let i_mu = ev.iter().position(|e| is_abs(e, b"msc/mu_t"));
        let i_r0 = ev.iter().position(|e| is_abs(e, b"sc/round"));
        !ev.iter().any(|e| is_sq(e, b"msc/eps")) && matches!((i_mu, i_r0), (Some(a), Some(c)) if a < c)
    }

    /// The root of the head cells in the fixtures.
    pub const ROOT: [u8; 32] = [0x6f; 32];

    /// The scale frac of the fixtures: the frac of the certificate.
    pub fn fix_k() -> usize {
        N3Params::for_build().rf as usize
    }

    /// The certificate fixture of a root and a row count (so that a norm and a
    /// tie of the same layer share the committed scale column).
    pub fn n3_for(n: usize, root: [u8; 32]) -> N3Fix {
        n3_fix(0x3300 + n as u64 + ((root[0] as u64) << 8), n, root)
    }

    /// An honest head_norm instance at `n` variables.
    pub struct NormFix {
        pub st: HeadNormStmt,
        pub w: HeadNormWitness,
        pub n3: N3Fix,
    }

    pub fn norm_fix(seed: u64, n: usize) -> NormFix {
        norm_fix_at(seed, n, ROOT)
    }

    pub fn norm_fix_at(seed: u64, n: usize, root: [u8; 32]) -> NormFix {
        let mut g = Prng(seed);
        let n3 = n3_for(n, root);
        let a = g.ext_n(n);
        let r_n = g.ext();
        let st = HeadNormStmt::unbound(BYTE_V6ZK, n, fix_k(), a, E::zero(), kappa(r_n), root, g.ext_n(n), g.ext());
        let _free_x = g.ext_n(1 << n); // keeps the stream of the older fixtures
        let w = HeadNormWitness {
            x: fold_cols(&n3.w.x, &st.k_point[..n3.st.params.nc]),
            rs: n3.w.rs.clone(),
            m_x: g.ext(),
            m_u: g.ext(),
            m_n: g.ext(),
            h: g.block(&head_norm_degs(n)),
            n3_digest: Some(n3.cert.digest()),
        };
        let mut f = NormFix { st, w, n3 };
        f.set_honest_claim();
        f
    }

    /// The column fold of the activation matrix `xm` (row-major, `2^nc` columns) at the column
    /// point `z`: `x(s) = sum_c eq(z, c) xm(s, c)`.
    pub fn fold_cols(xm: &[E], z: &[E]) -> Vec<E> {
        let cols = 1usize << z.len();
        let eqz = eq_tab(z);
        (0..xm.len() / cols).map(|s| (0..cols).fold(E::zero(), |a, c| a + eqz[c] * xm[s * cols + c])).collect()
    }

    impl NormFix {
        /// The N3 certificate of the head scale.
        pub fn cert(&self) -> &N3Slot0Cert {
            &self.n3.cert
        }
        /// `x` as the certified matrix gives it at the column point of the statement.
        pub fn refold_x(&mut self) {
            let nc = self.n3.st.params.nc;
            self.w.x = fold_cols(&self.n3.w.x, &self.st.k_point[..nc]);
        }
        /// `A_N = N + kappa_N m_N` with `N = sum_s x(s) eq(a,s) rs(s) 2^-k`.
        pub fn set_honest_claim(&mut self) {
            self.st.a_n = self.n_value() + self.w.m_n * self.st.kappa_n;
        }
        /// Make the incoming claim `a_n` hold for the honest `x` by the choice of the mask scalar
        /// `m_N` (the algebra accepts any pair of `N` and `A_N`).
        pub fn force_claim(&mut self, a_n: E) {
            self.st.a_n = a_n;
            self.w.m_n = (a_n - self.n_value()) * self.st.kappa_n.inverse().expect("kappa_N is nonzero");
        }
        /// `N = sum_s x(s) eq(a,s) rs(s) 2^-k`.
        pub fn n_value(&self) -> E {
            let eqa = eq_tab(&self.st.a);
            let inv2k = pow2_inv(self.st.k);
            (0..self.w.x.len()).fold(E::zero(), |s, i| s + self.w.x[i] * eqa[i] * self.w.rs[i] * inv2k)
        }
        /// Make `N` equal `v` and keep `x` the fold of the certified matrix: `N` is affine in the
        /// first column coordinate `z0` of the unbound statement, so solve it there.
        pub fn force_n(&mut self, v: E) {
            let at = |f: &mut NormFix, z0: E| {
                f.st.k_point[0] = z0;
                f.refold_x();
                f.n_value()
            };
            let (n0, n1) = (at(self, E::zero()), at(self, E::one()));
            let z0 = (v - n0) * (n1 - n0).inverse().expect("N depends on z0");
            assert_eq!(at(self, z0), v, "N is affine in z0");
        }
        /// The committed cells (x, rs, the 3 scalars, the H block, the N3 cells).
        pub fn oracle(&self, unit_h: &[(Cell, E)]) -> Oracle {
            let mut m = self.n3.cells.clone();
            for (s, &v) in self.w.x.iter().enumerate() {
                m.insert(Cell::X(s as u32), v);
            }
            for (s, &v) in self.w.rs.iter().enumerate() {
                m.insert(Cell::Rs(s as u32), v);
            }
            m.insert(Cell::Mask(MaskId::Mx), self.w.m_x);
            m.insert(Cell::Mask(MaskId::Mu), self.w.m_u);
            m.insert(Cell::Mask(MaskId::Mn), self.w.m_n);
            for &(c, v) in unit_h {
                m.insert(c, v);
            }
            Oracle(m)
        }
    }

    /// An honest head tie instance at `n` variables.
    pub struct TieFix {
        pub st: HeadTieStmt,
        pub w: HeadTieWitness,
        pub n3: N3Fix,
    }

    pub fn tie_fix(seed: u64, n: usize) -> TieFix {
        tie_fix_at(seed, n, ROOT)
    }

    pub fn tie_fix_at(seed: u64, n: usize, root: [u8; 32]) -> TieFix {
        let mut g = Prng(seed);
        let nn = 1usize << n;
        let n3 = n3_for(n, root);
        let rho = g.ext();
        let q0: Vec<E> = (0..nn).scan(E::one(), |p, _| {
            let v = *p;
            *p *= rho;
            Some(v)
        }).collect();
        let st = HeadTieStmt { byte: BYTE_V6ZK, n, k: fix_k(), q0, root };
        let inv2k = pow2_inv(st.k);
        let mv = g.ext_n(nn);
        let rs: Vec<E> = n3.w.rs.clone();
        let l_true: Vec<E> = rs.iter().zip(&mv).map(|(&r, &m)| r * inv2k * m).collect();
        let w = HeadTieWitness {
            mv,
            rs,
            l_true,
            w_cols: g.ext_n(nn),
            n_tail: g.ext_n(nn - 1),
            m_u_rf: g.ext(),
            m_n: g.ext(),
            m_m: g.ext(),
            h_rf: g.block(&rf_shape(n).degs()),
            h_ds: g.block(&ds_shape(n).degs()),
            h_m: g.block(&mh_shape(n).degs()),
            n3_digest: Some(n3.cert.digest()),
        };
        TieFix { st, w, n3 }
    }

    impl TieFix {
        /// The N3 certificate of the head scale.
        pub fn cert(&self) -> &N3Slot0Cert {
            &self.n3.cert
        }
        /// The committed cells: honest `Mv`, `rs`, `W`, scalars, H blocks, N3 cells.
        pub fn oracle(&self, aux: &HeadTieAux) -> Oracle {
            let mut m = self.n3.cells.clone();
            for (s, &v) in self.w.mv.iter().enumerate() {
                m.insert(Cell::Mv(s as u32), v);
            }
            for (s, &v) in self.w.rs.iter().enumerate() {
                m.insert(Cell::Rs(s as u32), v);
            }
            for (s, &v) in self.w.w_cols.iter().enumerate() {
                m.insert(Cell::W(s as u32), v);
            }
            m.insert(Cell::Mask(MaskId::MuRf), self.w.m_u_rf);
            m.insert(Cell::Mask(MaskId::Mn), self.w.m_n);
            m.insert(Cell::Mask(MaskId::Mm), self.w.m_m);
            for u in [&aux.rf, &aux.ds, &aux.mh] {
                for (c, v) in u.h_cells() {
                    m.insert(c, v);
                }
            }
            Oracle(m)
        }
    }

    /// An honest table instance at `n` variables (8 table entries at n = 3).
    pub struct TableFix {
        pub st: TableStmt,
        pub w: TableWitness,
        /// The true histogram (the committed multiplicity column).
        pub hist: Vec<E>,
    }

    pub fn table_fix(seed: u64, n: usize, inst: u8) -> TableFix {
        let mut g = Prng(seed);
        let nn = 1usize << n;
        let alpha = g.ext();
        let tvals: Vec<E> = (0..nn).map(|j| e_u(3 + 5 * j as u64)).collect();
        let dinv: Vec<E> = tvals.iter().map(|&t| (alpha - t).inverse().expect("alpha is not a table value")).collect();
        let idxs: Vec<usize> = (0..16).map(|_| (g.next_u64() % nn as u64) as usize).collect();
        let hist: Vec<E> = (0..nn).map(|j| e_u(idxs.iter().filter(|&&i| i == j).count() as u64)).collect();
        let s_w = idxs.iter().fold(E::zero(), |a, &i| a + dinv[i]);
        let (m_w, r_w) = (g.ext(), g.ext());
        let kappa_w = kappa(r_w);
        let st = TableStmt { byte: BYTE_V6ZK, n, inst, dinv, a_w: s_w + m_w * kappa_w, kappa_w };
        let w = TableWitness { mt: hist.clone(), m_p: g.ext(), m_w, h: g.block(&table_shape(n).degs()) };
        TableFix { st, w, hist }
    }

    impl TableFix {
        pub fn oracle(&self, u: &Unit) -> Oracle {
            let mut m = BTreeMap::new();
            for (j, &v) in self.hist.iter().enumerate() {
                m.insert(Cell::Mcol(j as u32), v);
            }
            m.insert(Cell::Mask(MaskId::Mp(self.st.inst)), self.w.m_p);
            m.insert(Cell::Mask(MaskId::Mw(self.st.inst)), self.w.m_w);
            for (c, v) in u.h_cells() {
                m.insert(c, v);
            }
            Oracle(m)
        }
    }
}
