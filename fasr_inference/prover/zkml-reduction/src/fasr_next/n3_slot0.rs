#[cfg(any(test, feature = "test-support"))]
use super::field::canon;
use super::field::{ChallengeField, eq_eval};
use super::fs::{Blake3Chain, FsChain, challenges, ext_bytes};
use super::head_masked::{
    Cell, Claim, ClaimKind, E, LinForm, MaskId, Refusal, Shape, UnitId, UnitProof, e_u, eq_tab, form_h_at, kappa, pow2_inv,
    verify_unit,
};
use super::fs::Tag;
use ark_ff::{One, Zero};
use std::sync::Arc;
use zkml_verifier::fasr_next::is_v6zk;

/// The limb form (Mode T) of E-15 rev 3: verifier, claims, CPU reference prover.
#[path = "n3_mode_t.rs"]
pub mod mode_t;

/// Mode T v2 (`REL_EXACT_UNSHIFTED = 3`, exact unshifted 34-bit 2-limb relation at `0xF7`).
#[path = "n3_mode_t_v2.rs"]
pub mod mode_t_v2;

pub const N3_RHO: Tag = Tag::new(b"n3/rho");
pub const N3_RHOB: Tag = Tag::new(b"n3/rho_b");
pub const N3_SIGMA: Tag = Tag::new(b"n3/sigma");
/// The head units absorb the root and the digest of the verified certificate under this tag.
pub const N3_BIND: Tag = Tag::new(b"n3/bind");

/// The Goldilocks modulus.
const P: u128 = 0xFFFF_FFFF_0000_0001;

// ---------------------------------------------------------------- names

/// The refusals of the certificate, by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum N3Name {
    Byte,
    Slot,
    Root,
    Shape,
    Params,
    SumSq,
    Rel,
    Bracket,
    Link,
    Range,
    ModeTParams,
    ModeTLayer,
    ModeTShape,
    ModeTTie,
    ModeTBind,
    ModeTRange,
    ModeTSink,
    ModeTClose,
    ModeTKappa,
    ModeTMask,
    ModeTPresence,
    ModeTClearLeaf,
    ModeTNote,
    RevealedRowscaleCert,
}

pub const N3_NAMES: [&str; 24] = [
    "n3 slot 0 certificate not at the version-6 byte",
    "n3 slot 0 certificate slot not the head slot",
    "n3 slot 0 certificate not bound to the head root",
    "n3 slot 0 certificate shape",
    "n3 slot 0 parameters fail the public checks",
    "n3 slot 0 sum of squares not bound",
    "n3 slot 0 sum of squares split not bound",
    "n3 slot 0 inverse sqrt bracket not bound",
    "n3 slot 0 input or scale not the committed cell",
    "n3 slot 0 residual out of range",
    "n3 mode T parameters fail the public checks",
    "n3 mode T certificate not on the last layer",
    "n3 mode T certificate shape",
    "n3 mode T sum of squares tie not bound",
    "n3 mode T limb binding not bound",
    "n3 mode T limb or leg out of range",
    "n3 mode T code column sink not bound",
    "n3 mode T committed column not bound",
    "n3 slot 0 kappa zero at a raised coordinate",
    "n3 mode T mask not read exactly once",
    "n3 slot 0 certificate presence differs from the statement",
    "n3 mode T clear leaf claims at version 6",
    "n3 mode T verified note missing or conflicting at O_end",
    "revealed row-scale certificate at version 6",
];

impl N3Name {
    pub fn name(self) -> &'static str {
        N3_NAMES[self as usize]
    }
}

// ---------------------------------------------------------------- parameters

/// The public parameters of the relation (E-15 (2), PD row 13 and the site).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct N3Params {
    /// The frac of the scale: the row scale is `r 2^-rf`.
    pub rf: u32,
    /// `N = 2^e_n`.
    pub e_n: u32,
    /// `Q = floor(T / 2^sh)`.
    pub sh: u32,
    /// The integer `eps` of `m = Q + eps` (derived, see [`N3Params::from_rational`]).
    pub eps: u64,
    /// `r` is in `[1, 2^rb)`.
    pub rb: u32,
    /// `Q` is in `[0, 2^qb)`.
    pub qb: u32,
    /// `Lo` and `Hi` are in `[0, 2^w)`.
    pub w: u32,
    /// Column variables: `2^nc` columns.
    pub nc: usize,
    /// `|X| < 2^xb`: the width of an entry of the activation matrix, as the producer layer
    /// bounds it by its exact casts. The screen takes it as an input (Z7 P2-3).
    pub xb: u32,
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl N3Params {
    /// `eps = floor((2 eps_num 2^(e_n - 2 rf) + eps_den) / (2 eps_den))` (E-15 (2)),
    /// after the screen P0: `eps_den >= 1`, `gcd = 1`, `e_n >= 2 rf`, `e_n <= 61`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_rational(
        rf: u32,
        e_n: u32,
        eps_num: u64,
        eps_den: u64,
        sh: u32,
        rb: u32,
        qb: u32,
        w: u32,
        nc: usize,
        xb: u32,
    ) -> Result<Self, N3Name> {
        if eps_den == 0 || gcd(eps_num, eps_den) != 1 || e_n < 2 * rf || e_n > 61 {
            return Err(N3Name::Params);
        }
        let num = 2u128 * eps_num as u128 * (1u128 << (e_n - 2 * rf)) + eps_den as u128;
        let eps = num / (2u128 * eps_den as u128);
        let eps = u64::try_from(eps).map_err(|_| N3Name::Params)?;
        let p = N3Params { rf, e_n, sh, eps, rb, qb, w, nc, xb };
        p.screen()?;
        Ok(p)
    }

    /// The production values of E-15 (2): `rf 14, e_N 58, eps 1/100000`, `sh 23`,
    /// `rb 23`, `qb 43`, `w 54`, 2048 columns. `screen_mode_t` ACCEPTS them (P1 to P9,
    /// `B_max = 2^62.0279 < p`). `screen` REFUSES them (the single-element
    /// form wraps). `xb 27` is the Mode F width kept for the head tests; the widest
    /// census element (`|x| = 450` at frac 21 is `2^29.81`) is carried by Mode T, which
    /// never forms `T` in the field and so does not use `xb`.
    pub fn production() -> Self {
        let num = 2u128 * (1u128 << (58 - 28)) + 100_000;
        N3Params { rf: 14, e_n: 58, sh: 23, eps: (num / 200_000) as u64, rb: 23, qb: 43, w: 54, nc: 11, xb: 27 }
    }

    /// The Mode T public screen (E-15 rev 3 10.x.3, P0 to P10, T1 to T3, F1) on these
    /// values. The stated `sh`, `qb`, `rb` and `w` must equal the derived ones.
    /// `ns` is the row variables, `fx` the site read frac, `f` the producer frac.
    pub fn screen_mode_t(&self, ns: usize, fx: u32, f: u32) -> Result<(), N3Name> {
        use mode_t::{ModeTInputs, ModeTParams};
        let inp = ModeTInputs {
            rf: self.rf,
            e_n: self.e_n,
            eps: self.eps,
            nd: self.nc as u32,
            ns: ns as u32,
            fx,
            f,
            sb_t: self.sh + self.qb,
            field_id: <E as ChallengeField>::FIELD_ID,
            rel: mode_t::REL_E15,
            rb_in: 0,
        };
        let d = ModeTParams::derive(inp).map_err(|_| N3Name::ModeTParams)?;
        if d.sh != self.sh || d.qb != self.qb || d.rb != self.rb || d.w != self.w {
            return Err(N3Name::ModeTParams);
        }
        d.screen().map_err(|_| N3Name::ModeTParams)
    }

    /// The toy parameters of the CPU reference (`|x| < 16`, 4 columns).
    pub fn toy() -> Self {
        // e_n = 2 rf + nc - sh = 12 + 2 - 2; eps = floor((2 * 3 * 2^0 + 4) / 8) = 1
        N3Params::from_rational(6, 12, 3, 4, 2, 7, 8, 13, 2, 4).expect("toy parameters pass the screen")
    }

    /// The parameters a build uses when the caller names none: the toy set in a
    /// build with `test-support`, the production set (refused) otherwise.
    pub fn for_build() -> Self {
        if cfg!(any(test, feature = "test-support")) { N3Params::toy() } else { N3Params::production() }
    }

    /// `4N`.
    pub fn four_n(&self) -> u128 {
        1u128 << (self.e_n + 2)
    }

    /// The public checks of MODE F: P0 shape and the no-wrap bound. Every integer of the
    /// bracket must stay below `p`, so that the field equations are integer equations.
    /// Refuses the production widths (they wrap); the Mode T screen is `screen_mode_t`.
    pub fn screen(&self) -> Result<(), N3Name> {
        if self.e_n < 2 * self.rf || self.e_n > 61 || self.eps == 0 || self.nc == 0 || self.nc > 20 {
            return Err(N3Name::Params);
        }
        if self.rb == 0 || self.rb > 30 || self.qb == 0 || self.qb > 62 || self.w == 0 || self.w > 62 || self.sh > 62 {
            return Err(N3Name::Params);
        }
        if self.sh + self.qb > 62 {
            return Err(N3Name::Params);
        }
        // `SS` proves `sum_c X^2 = T` in GF(p); the integer sum must stay below `p` so that the field
        // equation is the integer one. `|X| < 2^xb` and `2^nc` columns: `2^(nc + 2 xb) < p`.
        if self.xb == 0 || self.xb > 62 {
            return Err(N3Name::Params);
        }
        match (1u128 << self.nc).checked_mul(1u128 << (2 * self.xb)) {
            Some(t) if t < P => {}
            _ => return Err(N3Name::Params),
        }
        let rmax = 1u128 << (self.rb + 1);
        let m_max = (1u128 << self.qb) + self.eps as u128;
        // (2 r + 1)^2 m + 4N + 2^w < p
        let top = (rmax + 1)
            .checked_mul(rmax + 1)
            .and_then(|v| v.checked_mul(m_max))
            .and_then(|v| v.checked_add(self.four_n()))
            .and_then(|v| v.checked_add(1u128 << self.w));
        match top {
            Some(t) if t < P => Ok(()),
            _ => Err(N3Name::Params),
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        for v in [self.rf as u64, self.e_n as u64, self.sh as u64, self.eps, self.rb as u64, self.qb as u64, self.w as u64, self.nc as u64, self.xb as u64] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }
}

// ---------------------------------------------------------------- statement and wire

/// The public statement of the certificate (the verifier's own values).
#[derive(Clone, Debug)]
pub struct N3Stmt {
    pub byte: u8,
    /// Row variables: `2^n` head rows.
    pub n: usize,
    /// The commitment root of the head oracle that holds the cells.
    pub root: [u8; 32],
    /// The slot of the scale column; the head slot is 0 (`v = 2L`).
    pub slot: u32,
    pub params: N3Params,
}

impl N3Stmt {
    fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key("fasr n3 slot0 statement 2026-11-30");
        h.update(&[self.byte]);
        h.update(&(self.n as u64).to_le_bytes());
        h.update(&self.slot.to_le_bytes());
        h.update(&self.root);
        h.update(&self.params.bytes());
        *h.finalize().as_bytes()
    }
}

/// The certificate wire: 3 masked units. The 4 header fields are what the
/// prover says it certifies; the verifier compares each with its own value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct N3Slot0Cert {
    pub byte: u8,
    pub slot: u32,
    pub n: usize,
    pub root: [u8; 32],
    pub ss: UnitProof,
    pub lo: UnitProof,
    pub hi: UnitProof,
}

impl N3Slot0Cert {
    /// A digest of the whole wire. The head units absorb it.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key("fasr n3 slot0 wire 2026-11-30");
        h.update(&[self.byte]);
        h.update(&self.slot.to_le_bytes());
        h.update(&(self.n as u64).to_le_bytes());
        h.update(&self.root);
        for u in [&self.ss, &self.lo, &self.hi] {
            h.update(&[u.mu_t.is_some() as u8]);
            if let Some(m) = u.mu_t {
                h.update(&ext_bytes(&[m]));
            }
            for m in &u.msgs {
                h.update(&(m.len() as u64).to_le_bytes());
                h.update(&ext_bytes(m));
            }
            h.update(&(u.finals.len() as u64).to_le_bytes());
            h.update(&ext_bytes(&u.finals));
        }
        *h.finalize().as_bytes()
    }
}

/// A range claim: every cell of the column, minus `minus`, is in `[0, 2^width)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeClaim {
    pub col: RangeCol,
    pub width: u32,
    pub minus: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RangeCol {
    Rem,
    Q,
    Lo,
    Hi,
    Rs,
}

/// The committed columns of the certificate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum N3Col {
    T,
    Q,
    Rem,
    Lo,
    Hi,
    /// Mode T columns (`mode_t`): `A1`, `c0`, `s`, the lower limbs and `A_sq`.
    A1,
    C0,
    S,
    Ql0,
    Vl0,
    L1l0,
    L1l1,
    L2l0,
    L2l1,
    Asq,
    /// Mode T v2 (`mode_t_v2`, `0xF7`) Oracle-1 committed column index `0..107`.
    V2(u8),
}

#[derive(Clone, Debug)]
pub struct N3Out {
    pub lambda: Vec<Claim>,
    pub ranges: Vec<RangeClaim>,
    pub digest: [u8; 32],
    pub root: [u8; 32],
    seal: (),
}

impl N3Out {
    /// The bytes the head units absorb under [`N3_BIND`].
    pub fn bind_bytes(&self) -> Vec<u8> {
        let mut v = self.root.to_vec();
        v.extend_from_slice(&self.digest);
        v
    }
}

#[cfg(any(test, feature = "test-support"))]
fn range_cell(col: RangeCol, i: u32) -> Cell {
    match col {
        RangeCol::Rem => Cell::N3(N3Col::Rem, i),
        RangeCol::Q => Cell::N3(N3Col::Q, i),
        RangeCol::Lo => Cell::N3(N3Col::Lo, i),
        RangeCol::Hi => Cell::N3(N3Col::Hi, i),
        RangeCol::Rs => Cell::Rs(i),
    }
}

/// The range claims the verifier requires (never read from the wire).
pub fn required_ranges(p: &N3Params) -> Vec<RangeClaim> {
    vec![
        RangeClaim { col: RangeCol::Rem, width: p.sh, minus: 0 },
        RangeClaim { col: RangeCol::Q, width: p.qb, minus: 0 },
        RangeClaim { col: RangeCol::Lo, width: p.w, minus: 0 },
        RangeClaim { col: RangeCol::Hi, width: p.w, minus: 0 },
        RangeClaim { col: RangeCol::Rs, width: p.rb, minus: 1 },
    ]
}

/// Discharge the range claims on the committed cells (the RG tree in a real
/// proof; the oracle model of the tests here).
#[cfg(any(test, feature = "test-support"))]
pub fn check_ranges(rs: &[RangeClaim], n: usize, o: &super::head_masked::Oracle) -> Result<(), Refusal> {
    for rc in rs {
        for i in 0..(1u32 << n) {
            let Some(v) = o.0.get(&range_cell(rc.col, i)) else { return Err(Refusal::StmtShape) };
            let c = v.coords();
            if !c[1].is_zero() || !c[2].is_zero() {
                return Err(Refusal::N3(N3Name::Range));
            }
            let u = canon(c[0]);
            if u < rc.minus || (rc.width < 64 && (u - rc.minus) >> rc.width != 0) {
                return Err(Refusal::N3(N3Name::Range));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- shapes and summands

pub fn ss_shape(n: usize, nc: usize) -> Shape {
    let t = n + nc;
    Shape { n: t, base_deg: 3, t: vec![None, Some(t - 1), Some(t - 2), Some(t - 3)] }
}

pub fn br_shape(n: usize) -> Shape {
    Shape { n, base_deg: 4, t: vec![None, Some(n - 1), Some(n - 2), Some(n - 3), Some(n - 4)] }
}

type Phi = Arc<dyn Fn(&[E]) -> E + Send + Sync>;

fn phi_ss() -> Phi {
    Arc::new(|v: &[E]| v[0] * (v[1] * v[2] - v[3]))
}

fn phi_lo(eps: E, four_n: E) -> Phi {
    Arc::new(move |v: &[E]| {
        let two = e_u(2);
        v[0] * ((two * v[1] - E::one()) * (two * v[2] - E::one()) * (v[3] + eps) + v[4] - four_n)
    })
}

fn phi_hi(eps: E, four_n: E) -> Phi {
    Arc::new(move |v: &[E]| {
        let two = e_u(2);
        v[0] * ((two * v[1] + E::one()) * (two * v[2] + E::one()) * (v[3] + eps) - v[4] - four_n - E::one())
    })
}

fn four_n_e(p: &N3Params) -> E {
    // 4N < 2^63 < p, so the canonical value is the integer
    e_u(p.four_n() as u64)
}

// ---------------------------------------------------------------- the chain

fn n3_chain(st: &N3Stmt) -> Blake3Chain {
    Blake3Chain::new(b"fasr n3 slot0 certificate", 7, <E as ChallengeField>::FIELD_ID, &st.digest())
}

// ---------------------------------------------------------------- verifier

fn mask(i: u8) -> Cell {
    Cell::Mask(MaskId::N3(i))
}

/// `sum_s eq(r, s) cell(s)` plus the mask term `kappa(r[t]) mask`, as a form.
fn open_form(r: &[E], cell: impl Fn(u32) -> Cell, coef: E, t: usize, mask_id: u8) -> LinForm {
    let mut f = LinForm::new();
    for (s, &q) in eq_tab(r).iter().enumerate() {
        f.add(cell(s as u32), q * coef);
    }
    f.add(mask(mask_id), kappa(r[t]));
    f
}

struct Replay {
    eps: E,
    r: Vec<E>,
    expected_final: E,
}

fn replay<F: FsChain>(shape: &Shape, p: &UnitProof, tr: &mut F) -> Result<Replay, Refusal> {
    let rp = verify_unit(shape, E::zero(), false, p, tr)?;
    Ok(Replay { eps: rp.eps, r: rp.r, expected_final: rp.expected_final })
}

/// Verify the certificate. Inert is not an option here: the caller has
/// already keyed on the exact byte, and any other byte is refused by name.
pub fn verify_n3_slot0(st: &N3Stmt, c: &N3Slot0Cert) -> Result<N3Out, Refusal> {
    let bad = |n: N3Name| Err(Refusal::N3(n));
    if !is_v6zk(st.byte) || c.byte != st.byte {
        return bad(N3Name::Byte);
    }
    st.params.screen().map_err(Refusal::N3)?;
    if st.slot != 0 || c.slot != st.slot {
        return bad(N3Name::Slot);
    }
    if c.root != st.root {
        return bad(N3Name::Root);
    }
    let (n, nc, p) = (st.n, st.params.nc, st.params);
    if c.n != n || !(4..=24).contains(&n) || n + nc > 28 {
        return bad(N3Name::Shape);
    }
    let mut tr = n3_chain(st);
    let rho = challenges::<E, _>(&mut tr, N3_RHO, n);
    let ss_sh = ss_shape(n, nc);
    let ss = replay(&ss_sh, &c.ss, &mut tr)?;
    let rho_b = challenges::<E, _>(&mut tr, N3_RHOB, n);
    let br_sh = br_shape(n);
    let lo = replay(&br_sh, &c.lo, &mut tr)?;
    let hi = replay(&br_sh, &c.hi, &mut tr)?;
    let sigma = challenges::<E, _>(&mut tr, N3_SIGMA, n);
    let (eps, four_n) = (e_u(p.eps), four_n_e(&p));
    let tt = n + nc;
    let mut lambda = Vec::new();
    // ---- SS: sigma, X, X', Tb
    {
        let fin = &c.ss.finals;
        let eq_pub = eq_eval(&rho, &ss.r[..n]).ok_or(Refusal::StmtShape)?;
        let phi = phi_ss();
        let val = phi(&[eq_pub, fin[0], fin[1], fin[2]]);
        let degs = ss_sh.degs();
        lambda.push(Claim {
            kind: ClaimKind::N3Sigma(0),
            form: form_h_at(UnitId::N3(0), &degs, &ss.r),
            value: ss.expected_final - ss.eps * val,
        });
        lambda.push(Claim {
            kind: ClaimKind::N3Link(0),
            form: open_form(&ss.r, Cell::Xm, E::one(), tt - 1, 0),
            value: fin[0],
        });
        lambda.push(Claim {
            kind: ClaimKind::N3Link(1),
            form: open_form(&ss.r, Cell::Xm, E::one(), tt - 2, 1),
            value: fin[1],
        });
        let mut ft = LinForm::new();
        for (i, &q) in eq_tab(&ss.r[..n]).iter().enumerate() {
            ft.add(Cell::N3(N3Col::T, i as u32), q * pow2_inv(nc));
        }
        ft.add(mask(2), kappa(ss.r[tt - 3]));
        lambda.push(Claim { kind: ClaimKind::N3Link(2), form: ft, value: fin[2] });
    }
    // ---- LO and HI
    for (which, (rp, pr)) in [(&lo, &c.lo), (&hi, &c.hi)].into_iter().enumerate() {
        let fin = &pr.finals;
        let eq_pub = eq_eval(&rho_b, &rp.r).ok_or(Refusal::StmtShape)?;
        let phi = if which == 0 { phi_lo(eps, four_n) } else { phi_hi(eps, four_n) };
        let val = phi(&[eq_pub, fin[0], fin[1], fin[2], fin[3]]);
        let degs = br_sh.degs();
        let m0 = 3 + 4 * which as u8;
        lambda.push(Claim {
            kind: ClaimKind::N3Sigma(1 + which as u8),
            form: form_h_at(UnitId::N3(1 + which as u8), &degs, &rp.r),
            value: rp.expected_final - rp.eps * val,
        });
        let lastcol = if which == 0 { N3Col::Lo } else { N3Col::Hi };
        lambda.push(Claim {
            kind: ClaimKind::N3Link(3 + 4 * which as u8),
            form: open_form(&rp.r, Cell::Rs, E::one(), n - 1, m0),
            value: fin[0],
        });
        lambda.push(Claim {
            kind: ClaimKind::N3Link(4 + 4 * which as u8),
            form: open_form(&rp.r, Cell::Rs, E::one(), n - 2, m0 + 1),
            value: fin[1],
        });
        lambda.push(Claim {
            kind: ClaimKind::N3Link(5 + 4 * which as u8),
            form: open_form(&rp.r, |s| Cell::N3(N3Col::Q, s), E::one(), n - 3, m0 + 2),
            value: fin[2],
        });
        lambda.push(Claim {
            kind: ClaimKind::N3Link(6 + 4 * which as u8),
            form: open_form(&rp.r, move |s| Cell::N3(lastcol, s), E::one(), n - 4, m0 + 3),
            value: fin[3],
        });
    }
    // ---- REL: T = 2^sh Q + Rem at the point sigma
    {
        let mut f = LinForm::new();
        let two_sh = e_u(1u64 << p.sh);
        for (i, &q) in eq_tab(&sigma).iter().enumerate() {
            f.add(Cell::N3(N3Col::T, i as u32), q);
            f.add(Cell::N3(N3Col::Q, i as u32), -(q * two_sh));
            f.add(Cell::N3(N3Col::Rem, i as u32), -q);
        }
        lambda.push(Claim { kind: ClaimKind::N3Rel, form: f, value: E::zero() });
    }
    Ok(N3Out { lambda, ranges: required_ranges(&p), digest: c.digest(), root: st.root, seal: () })
}

// ---------------------------------------------------------------- prover (CPU reference, test builds only)

#[cfg(any(test, feature = "test-support"))]
pub use prover::*;

#[cfg(any(test, feature = "test-support"))]
mod prover {
    use super::*;
    use crate::fasr_next::head_masked::{Order, Unit, prove_unit};

    /// The prover data of the certificate. Every column is a pub field so that
    /// a forgery test can edit it after `honest_witness`.
    #[derive(Clone, Debug)]
    pub struct N3Witness {
        /// `X(i, c)` at index `i 2^nc + c`.
        pub x: Vec<E>,
        pub rs: Vec<E>,
        pub t: Vec<E>,
        pub q: Vec<E>,
        pub rem: Vec<E>,
        pub lo: Vec<E>,
        pub hi: Vec<E>,
        /// The 11 mask scalars: SS 0..2, LO 3..6, HI 7..10.
        pub masks: Vec<E>,
        /// The round-mask blocks of the 3 units.
        pub h: [Vec<Vec<E>>; 3],
    }

    /// Transcript orders of the 3 units, and a planted early `rho_b`.
    #[derive(Clone, Copy, Debug)]
    pub struct N3Order {
        pub units: [Order; 3],
        /// PLANTED: `rho_b` is squeezed before the SS unit.
        pub rho_b_early: bool,
    }

    impl Default for N3Order {
        fn default() -> Self {
            N3Order { units: [Order::Ordered; 3], rho_b_early: false }
        }
    }

    fn signed(v: i128) -> E {
        if v < 0 { -e_u((-v) as u64) } else { e_u(v as u64) }
    }

    /// The integers of the relation for one row sum `t`:
    /// `(q, rem, r, lo, hi)`. `r` is the unique integer of the bracket.
    pub fn n3_row(p: &N3Params, t: u128) -> (u128, u128, u128, i128, i128) {
        let q = t >> p.sh;
        let rem = t & ((1u128 << p.sh) - 1);
        let m = q + p.eps as u128;
        let s = isqrt(p.four_n() / m);
        let r = (s + 1) / 2;
        let (a, b) = ((2 * r - 1) as i128, (2 * r + 1) as i128);
        let lo = p.four_n() as i128 - a * a * m as i128;
        let hi = b * b * m as i128 - p.four_n() as i128 - 1;
        (q, rem, r, lo, hi)
    }

    fn isqrt(v: u128) -> u128 {
        let mut x = (v as f64).sqrt() as u128;
        while x * x > v {
            x -= 1;
        }
        while (x + 1) * (x + 1) <= v {
            x += 1;
        }
        x
    }

    /// The honest witness for the integer matrix `xs` (`2^n` rows, `2^nc` columns).
    pub fn honest_witness(st: &N3Stmt, xs: &[i64], g: &mut crate::fasr_next::head_masked::fixtures::Prng) -> N3Witness {
        let (rows, cols) = (1usize << st.n, 1usize << st.params.nc);
        assert_eq!(xs.len(), rows * cols);
        let p = &st.params;
        let (mut t, mut q, mut rem, mut rs, mut lo, mut hi) = (vec![], vec![], vec![], vec![], vec![], vec![]);
        for i in 0..rows {
            let ti: u128 = xs[i * cols..(i + 1) * cols].iter().map(|&v| (v as i128 * v as i128) as u128).sum();
            let (qi, ri, r, l, h) = n3_row(p, ti);
            t.push(e_u(ti as u64));
            q.push(e_u(qi as u64));
            rem.push(e_u(ri as u64));
            rs.push(e_u(r as u64));
            lo.push(signed(l));
            hi.push(signed(h));
        }
        let x: Vec<E> = xs.iter().map(|&v| signed(v as i128)).collect();
        let masks = (0..11).map(|_| g.ext()).collect();
        let h = [g.block(&ss_shape(st.n, p.nc).degs()), g.block(&br_shape(st.n).degs()), g.block(&br_shape(st.n).degs())];
        N3Witness { x, rs, t, q, rem, lo, hi, masks, h }
    }

    /// Set row `i` to the honest values of the row sum `t` (a forging prover that lies about `t`).
    pub fn set_row_from_t(w: &mut N3Witness, p: &N3Params, i: usize, t: u128) {
        let (q, rem, r, l, h) = n3_row(p, t);
        w.t[i] = e_u(t as u64);
        w.q[i] = e_u(q as u64);
        w.rem[i] = e_u(rem as u64);
        w.rs[i] = e_u(r as u64);
        w.lo[i] = signed(l);
        w.hi[i] = signed(h);
    }

    /// A forging prover: set the scale of row `i` to `r` and set `lo` and `hi` so that the
    /// bracket relation holds in the field (it fails the range of the residuals instead).
    pub fn forge_scale(w: &mut N3Witness, p: &N3Params, i: usize, r: E) {
        let m = w.q[i] + e_u(p.eps);
        let (fnn, two) = (four_n_e(p), e_u(2));
        w.rs[i] = r;
        w.lo[i] = fnn - (two * r - E::one()) * (two * r - E::one()) * m;
        w.hi[i] = (two * r + E::one()) * (two * r + E::one()) * m - fnn - E::one();
    }

    fn bcast_rows(v: &[E], rows: usize, cols: usize, k: E) -> Vec<E> {
        (0..rows * cols).map(|s| v[s / cols] * k).collect()
    }

    /// The SS unit for the challenge `rho`.
    pub fn ss_unit(st: &N3Stmt, w: &N3Witness, rho: &[E]) -> Unit {
        let (n, nc) = (st.n, st.params.nc);
        let (rows, cols) = (1usize << n, 1usize << nc);
        Unit {
            id: UnitId::N3(0),
            shape: ss_shape(n, nc),
            atoms: vec![bcast_rows(&eq_tab(rho), rows, cols, E::one()), w.x.clone(), w.x.clone(), bcast_rows(&w.t, rows, cols, pow2_inv(nc))],
            m: vec![E::zero(), w.masks[0], w.masks[1], w.masks[2]],
            h: w.h[0].clone(),
            phi: phi_ss(),
        }
    }

    /// The LO (`which` 1) and HI (`which` 2) units for the challenge `rho_b`.
    pub fn br_unit(st: &N3Stmt, w: &N3Witness, rho_b: &[E], which: u8) -> Unit {
        let p = st.params;
        let (eps, four_n) = (e_u(p.eps), four_n_e(&p));
        let (last, m0, phi) = if which == 1 { (&w.lo, 3, phi_lo(eps, four_n)) } else { (&w.hi, 7, phi_hi(eps, four_n)) };
        Unit {
            id: UnitId::N3(which),
            shape: br_shape(st.n),
            atoms: vec![eq_tab(rho_b), w.rs.clone(), w.rs.clone(), w.q.clone(), last.clone()],
            m: vec![E::zero(), w.masks[m0], w.masks[m0 + 1], w.masks[m0 + 2], w.masks[m0 + 3]],
            h: w.h[which as usize].clone(),
            phi,
        }
    }

    /// Prove the certificate on the chain of the statement.
    pub fn prove_n3_slot0(st: &N3Stmt, w: &N3Witness, ord: N3Order) -> (N3Slot0Cert, [Unit; 3]) {
        let mut tr = n3_chain(st);
        let n = st.n;
        let early = ord.rho_b_early.then(|| challenges::<E, _>(&mut tr, N3_RHOB, n));
        let rho = challenges::<E, _>(&mut tr, N3_RHO, n);
        let ss = ss_unit(st, w, &rho);
        let (p_ss, _a) = prove_unit(&ss, E::zero(), E::zero(), &mut tr, ord.units[0], None);
        let rho_b = early.unwrap_or_else(|| challenges::<E, _>(&mut tr, N3_RHOB, n));
        let (lo, hi) = (br_unit(st, w, &rho_b, 1), br_unit(st, w, &rho_b, 2));
        let (p_lo, _a) = prove_unit(&lo, E::zero(), E::zero(), &mut tr, ord.units[1], None);
        let (p_hi, _a) = prove_unit(&hi, E::zero(), E::zero(), &mut tr, ord.units[2], None);
        let cert = N3Slot0Cert { byte: st.byte, slot: st.slot, n, root: st.root, ss: p_ss, lo: p_lo, hi: p_hi };
        (cert, [ss, lo, hi])
    }

    /// The committed cells of the certificate as an oracle fragment, with the H cells of the 3 units.
    pub fn n3_oracle(st: &N3Stmt, w: &N3Witness, units: &[Unit; 3]) -> std::collections::BTreeMap<Cell, E> {
        let mut m = std::collections::BTreeMap::new();
        for (s, &v) in w.x.iter().enumerate() {
            m.insert(Cell::Xm(s as u32), v);
        }
        for i in 0..(1usize << st.n) {
            m.insert(Cell::Rs(i as u32), w.rs[i]);
            m.insert(Cell::N3(N3Col::T, i as u32), w.t[i]);
            m.insert(Cell::N3(N3Col::Q, i as u32), w.q[i]);
            m.insert(Cell::N3(N3Col::Rem, i as u32), w.rem[i]);
            m.insert(Cell::N3(N3Col::Lo, i as u32), w.lo[i]);
            m.insert(Cell::N3(N3Col::Hi, i as u32), w.hi[i]);
        }
        for (i, &v) in w.masks.iter().enumerate() {
            m.insert(mask(i as u8), v);
        }
        for u in units {
            for (c, v) in u.h_cells() {
                m.insert(c, v);
            }
        }
        m
    }

    /// An honest fixture: the statement, witness, certificate and oracle cells.
    pub struct N3Fix {
        pub st: N3Stmt,
        pub w: N3Witness,
        pub cert: N3Slot0Cert,
        pub units: [Unit; 3],
        pub cells: std::collections::BTreeMap<Cell, E>,
    }

    /// A fixture at `n` row variables with small integer inputs `|x| <= 3`.
    pub fn n3_fix(seed: u64, n: usize, root: [u8; 32]) -> N3Fix {
        let mut g = crate::fasr_next::head_masked::fixtures::Prng(seed);
        let params = N3Params::toy();
        let st = N3Stmt { byte: zkml_verifier::fasr_next::STMT_DEV_V6ZK, n, root, slot: 0, params };
        let xs: Vec<i64> = (0..(1usize << n) * (1usize << params.nc)).map(|_| (g.next_u64() % 7) as i64 - 3).collect();
        let w = honest_witness(&st, &xs, &mut g);
        let (cert, units) = prove_n3_slot0(&st, &w, N3Order::default());
        let cells = n3_oracle(&st, &w, &units);
        N3Fix { st, w, cert, units, cells }
    }

    impl N3Fix {
        /// Re-prove after the witness was edited (a forgery test edits `w`).
        pub fn reprove(&self, w: &N3Witness, ord: N3Order) -> (N3Slot0Cert, N3Fix) {
            let (cert, units) = prove_n3_slot0(&self.st, w, ord);
            let cells = n3_oracle(&self.st, w, &units);
            (cert.clone(), N3Fix { st: self.st.clone(), w: w.clone(), cert, units, cells })
        }
    }

}
