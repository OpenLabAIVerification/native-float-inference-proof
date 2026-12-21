use super::v6zk::Refusal;
use super::wrange::{
    eq_point, eq_table, interp5, Challenger, ClaimPoint, Event, FieldCfg, JointOpening, Kind, Layout, OpenClaim, Sponge,
    Transcript, E3, LAYOUT_LLAMA32_1B,
};
use crate::wire::{self, Reader};
use crate::Root;

/// `A_cap` at statement bytes `0xF4` and `0xF6` (EWREG 1.6 R1): W2, site `mlp.out`.
pub const A_CAP: u64 = 155_517_726;
/// `A_o_cap = 2^27`: W2o, site `X2`.
pub const A_O_CAP: u64 = 1 << 27;
/// `C_gate = 90,223,127,849,849` (EWREG 1.2): W4 on the gate columns.
pub const C_GATE: u64 = 90_223_127_849_849;
/// `C_up = 360,892,511,399,396` (EWREG 1.2): W4 on the up columns.
pub const C_UP: u64 = 360_892_511_399_396;

/// R-EW1: a registration with no norm argument.
pub const NAME_EW1: &str = "registration without a weight l2 norm proof";
/// R-EW2: a norm argument over another root than `R_R`.
pub const NAME_EW2: &str = "weight l2 norm proof over another root";
/// R-EW3: a norm argument that fails.
pub const NAME_EW3: &str = "weight l2 column norm proof fails";
/// G-EW-CAP: a file cap that differs from the statement constant.
pub const NAME_EW_CAP: &str = "registration cap differs from the statement constant";
/// Prover side (L2, W4): a column over its cap, refused before `R_R`.
pub const NAME_PROVER_L2: &str = "registered weight l2 column norm above its cap";
/// Prover side (L1, W2 and W2o): a column over its cap, refused before `R_R`.
pub const NAME_PROVER_L1: &str = "registered weight column norm above its cap";

/// The 4 caps of a statement version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EwCaps {
    pub a_cap: u64,
    pub a_o_cap: u64,
    pub c_gate: u64,
    pub c_up: u64,
}

/// The constants of the statement byte. Only `0xF4`, `0xF6` and `0xF7` carry the caps of
/// the registered checkpoint; every other byte has no E(W) section.
pub fn statement_caps(stmt: u8) -> Option<EwCaps> {
    if stmt == crate::fasr_next::STMT_DEV || crate::fasr_next::is_v6zk(stmt) {
        Some(EwCaps { a_cap: A_CAP, a_o_cap: A_O_CAP, c_gate: C_GATE, c_up: C_UP })
    } else {
        None
    }
}

/// Is the norm argument required (production) or owed (Phase 1, DEV)?
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EwPolicy {
    Required,
    Phase1Owed,
}

/// What an accepted section says about the argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EwStatus {
    /// The caps are the statement constants and no norm argument is in the file.
    ArgumentOwed,
    /// The caps are the statement constants and the file holds an argument over `R_R`
    /// (verified by [`check_norm`], not by [`check_section`]).
    ArgumentPresent,
}

const EW_MAGIC: &[u8; 8] = b"FASREW06";
const EW_VERSION: u32 = 1;

/// The E(W) section of a version-6 registration (after the range proof).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EwSection {
    pub caps: EwCaps,
    /// The column-norm argument, as `absorbed_root (32 B) ++ body`. `None` in Phase 1.
    pub argument: Option<(Root, Vec<u8>)>,
}

impl EwSection {
    /// The section of the registering tool: the statement caps, no argument.
    pub fn phase1(caps: EwCaps) -> Self {
        EwSection { caps, argument: None }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(EW_MAGIC);
        wire::put_u32(&mut w, EW_VERSION);
        for c in [self.caps.a_cap, self.caps.a_o_cap, self.caps.c_gate, self.caps.c_up] {
            w.extend_from_slice(&c.to_le_bytes());
        }
        match &self.argument {
            None => w.push(0),
            Some((root, body)) => {
                w.push(1);
                w.extend_from_slice(root);
                wire::put_bytes(&mut w, body);
            }
        }
        w
    }

    /// Total decoder: a truncation, a trailing byte, a bad magic, version or tag
    /// is an `Err(detail)`, never a panic.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        let bad = |e: wire::WireError| format!("{e:?}");
        let mut r = Reader::new(buf);
        if r.take(8).map_err(bad)? != &EW_MAGIC[..] {
            return Err("E(W) magic".into());
        }
        let v = r.u32().map_err(bad)?;
        if v != EW_VERSION {
            return Err(format!("E(W) version {v}"));
        }
        let mut c = [0u64; 4];
        for x in &mut c {
            let b = r.take(8).map_err(bad)?;
            *x = u64::from_le_bytes(b.try_into().map_err(|_| "u64".to_string())?);
        }
        let argument = match r.u8().map_err(bad)? {
            0 => None,
            1 => {
                let root = r.arr32().map_err(bad)?;
                let body = r.bytes().map_err(bad)?;
                Some((root, body))
            }
            t => return Err(format!("E(W) argument tag {t}")),
        };
        r.finish().map_err(bad)?;
        Ok(EwSection { caps: EwCaps { a_cap: c[0], a_o_cap: c[1], c_gate: c[2], c_up: c[3] }, argument })
    }
}

/// Verifier side of the section: `G-EW-CAP` first (each of the 4 caps), then the
/// argument rules. `r_r` is the registered root.
pub fn check_section(sec: &EwSection, stmt: u8, r_r: &Root, policy: EwPolicy) -> Result<EwStatus, Refusal> {
    check_section_caps(sec, stmt, statement_caps(stmt), r_r, policy)
}

/// [`check_section`] with the statement constants given (a test seam: small caps make the
/// forged-norm vectors small; production passes [`statement_caps`]).
#[doc(hidden)]
pub fn check_section_caps(
    sec: &EwSection,
    stmt: u8,
    want: Option<EwCaps>,
    r_r: &Root,
    policy: EwPolicy,
) -> Result<EwStatus, Refusal> {
    let refuse = |name: &'static str, detail: String| Refusal { name, site: "E(W)", detail };
    let Some(want) = want else {
        return Err(refuse(NAME_EW_CAP, format!("statement byte {stmt:#04x} has no E(W) constants")));
    };
    for (what, got, want) in [
        ("A_cap", sec.caps.a_cap, want.a_cap),
        ("A_o_cap", sec.caps.a_o_cap, want.a_o_cap),
        ("C_gate", sec.caps.c_gate, want.c_gate),
        ("C_up", sec.caps.c_up, want.c_up),
    ] {
        if got != want {
            return Err(refuse(NAME_EW_CAP, format!("{what} {got}, statement {want}")));
        }
    }
    match (&sec.argument, policy) {
        (None, EwPolicy::Required) => Err(refuse(NAME_EW1, "no norm argument in the file".into())),
        (None, EwPolicy::Phase1Owed) => Ok(EwStatus::ArgumentOwed),
        (Some((root, _)), _) if root != r_r => {
            Err(refuse(NAME_EW2, "the norm argument absorbed another root than R_R".into()))
        }
        (Some(_), _) => Ok(EwStatus::ArgumentPresent),
    }
}

/// One weight matrix of the registered model, row-major: cell `(i, j)` is
/// `cells[i * cols + j]`. `i` is the summation index of a column norm.
#[derive(Clone, Copy, Debug)]
pub struct EwMatrix<'a> {
    pub kind: Kind,
    pub rows: usize,
    pub cols: usize,
    pub cells: &'a [i64],
}

/// The largest column norms the tool found (an internal report; nothing of it is
/// written to the file).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct EwReport {
    pub max_l1_down: u128,
    pub max_l1_o: u128,
    pub max_l2sq_gate: u128,
    pub max_l2sq_up: u128,
}

/// **Tool-side E(W) predicates** on clear integer mantissas, before `R_R` exists.
///
/// W2: `down`, `max_j sum_i |m_ij| <= A_cap`. W2o: `o`, same with `A_o_cap`.
/// W4: `gate` and `up`, `max_j sum_i m_ij^2 <= C_k`. A column over its cap
/// refuses by the prover-side name and the tool writes nothing. `u128` sums: no
/// column of a registered shape wraps. A matrix whose `cells` length is not
/// `rows * cols` refuses (a caller bug, not a weight property).
pub fn tool_check(mats: &[EwMatrix<'_>], caps: &EwCaps) -> Result<EwReport, Refusal> {
    let mut rep = EwReport::default();
    for m in mats {
        if m.cells.len() != m.rows * m.cols {
            return Err(Refusal {
                name: NAME_PROVER_L1,
                site: "E(W)",
                detail: format!("matrix of {} cells is not {} x {}", m.cells.len(), m.rows, m.cols),
            });
        }
        let (l1, l2) = match m.kind {
            Kind::Down | Kind::O => (true, false),
            Kind::Gate | Kind::Up => (false, true),
            _ => continue,
        };
        for j in 0..m.cols {
            let (mut s1, mut s2) = (0u128, 0u128);
            for i in 0..m.rows {
                let v = m.cells[i * m.cols + j];
                let a = u128::from(v.unsigned_abs());
                s1 += a;
                s2 += a * a;
            }
            let over = |name: &'static str, what: &str, got: u128, cap: u64| Refusal {
                name,
                site: "E(W)",
                detail: format!("{what}: a column of a {:?} matrix is over its cap {cap} ({got} > {cap})", m.kind),
            };
            match m.kind {
                Kind::Down => {
                    rep.max_l1_down = rep.max_l1_down.max(s1);
                    if s1 > u128::from(caps.a_cap) {
                        return Err(over(NAME_PROVER_L1, "W2", s1, caps.a_cap));
                    }
                }
                Kind::O => {
                    rep.max_l1_o = rep.max_l1_o.max(s1);
                    if s1 > u128::from(caps.a_o_cap) {
                        return Err(over(NAME_PROVER_L1, "W2o", s1, caps.a_o_cap));
                    }
                }
                Kind::Gate => {
                    rep.max_l2sq_gate = rep.max_l2sq_gate.max(s2);
                    if s2 > u128::from(caps.c_gate) {
                        return Err(over(NAME_PROVER_L2, "W4", s2, caps.c_gate));
                    }
                }
                Kind::Up => {
                    rep.max_l2sq_up = rep.max_l2sq_up.max(s2);
                    if s2 > u128::from(caps.c_up) {
                        return Err(over(NAME_PROVER_L2, "W4", s2, caps.c_up));
                    }
                }
                _ => {}
            }
            let _ = (l1, l2);
        }
    }
    Ok(rep)
}

/// The 4 kinds that carry a norm cap, in the order of the challenges.
pub const EW_KINDS: [Kind; 4] = [Kind::Down, Kind::O, Kind::Gate, Kind::Up];

/// Column bits `b` of a kind (`2^b` columns): `o` and `down` have 2,048 columns, `gate` and `up`
/// 8,192 in the real layout. The toy layouts use 4 columns.
pub fn col_bits(layout: &Layout, kind: Kind) -> usize {
    if layout.id == LAYOUT_LLAMA32_1B {
        match kind {
            Kind::Down | Kind::O => 11,
            Kind::Gate | Kind::Up => 13,
            _ => 0,
        }
    } else {
        2
    }
}

fn kind_cap(kind: Kind, c: &EwCaps) -> u64 {
    match kind {
        Kind::Down => c.a_cap,
        Kind::O => c.a_o_cap,
        Kind::Gate => c.c_gate,
        _ => c.c_up,
    }
}

fn ceil_log2(n: usize) -> usize {
    (usize::BITS - n.saturating_sub(1).leading_zeros()) as usize
}

/// Per-kind facts of the norm argument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormKind {
    pub kind: Kind,
    /// Column bits `b`.
    pub b: usize,
    /// Slack bits `K`: the bit length of the cap.
    pub k_bits: usize,
    /// Bits of the slack index `t`: `ceil(log2 K)`, so a block is `2^(t_bits + b)` cells.
    pub t_bits: usize,
    pub cap: u64,
    pub n_mats: usize,
    /// `ceil(log2 n_mats)`.
    pub la: usize,
    pub max_rows: usize,
    /// The largest `a'` of the public table of this kind.
    pub max_a: u64,
}

/// One matrix: a run of same-kind chunks, and its block of slack cells in `R_Z`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormMat {
    pub kind_ix: usize,
    pub local: usize,
    pub first_chunk: usize,
    pub n_chunks: usize,
    /// Start of the block (`2^(t_bits + b)` cells, aligned to its size).
    pub z_start: usize,
}

/// The public structure of the norm argument, derived from the layout and the caps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormSpec {
    pub n: usize,
    pub cc: usize,
    pub kinds: Vec<NormKind>,
    pub mats: Vec<NormMat>,
    pub z_end: usize,
}

impl NormSpec {
    /// The matrices of `layout` (maximal runs of chunks of 1 kind, 1 matrix per run).
    pub fn new(layout: &Layout, caps: &EwCaps) -> Result<NormSpec, String> {
        let n = layout.n_vars as usize;
        let cc = layout.chunk_log as usize;
        let mut kinds: Vec<NormKind> = Vec::new();
        for kind in EW_KINDS {
            if !layout.kinds.contains(&kind) {
                continue;
            }
            let cap = kind_cap(kind, caps);
            if cap == 0 || cap >= 1 << 63 {
                return Err(format!("{kind:?}: cap {cap} outside [1, 2^63)"));
            }
            let b = col_bits(layout, kind);
            let k_bits = (64 - cap.leading_zeros()) as usize;
            let t_bits = ceil_log2(k_bits);
            if b > cc || n < t_bits + b {
                return Err(format!("{kind:?}: {b} column bits do not fit the cube"));
            }
            let max_a = layout
                .table
                .iter()
                .filter(|(k, ..)| *k == kind)
                .map(|(_, _, a)| a.unsigned_abs())
                .max()
                .ok_or_else(|| format!("{kind:?}: no grid in the table"))?;
            kinds.push(NormKind {
                kind,
                b,
                k_bits,
                t_bits,
                cap,
                n_mats: 0,
                la: 0,
                max_rows: 0,
                max_a,
            });
        }
        let mut mats = Vec::new();
        let mut cursor = 0usize;
        let mut i = 0;
        while i < layout.kinds.len() {
            let k = layout.kinds[i];
            let mut j = i;
            while j < layout.kinds.len() && layout.kinds[j] == k {
                j += 1;
            }
            if let Some(kind_ix) = kinds.iter().position(|nk| nk.kind == k) {
                let nk = &mut kinds[kind_ix];
                let size = 1usize << (nk.t_bits + nk.b);
                let z_start = cursor.div_ceil(size) * size;
                cursor = z_start + size;
                let n_chunks = j - i;
                nk.max_rows = nk.max_rows.max(n_chunks << (cc - nk.b));
                mats.push(NormMat { kind_ix, local: nk.n_mats, first_chunk: i, n_chunks, z_start });
                nk.n_mats += 1;
            }
            i = j;
        }
        for nk in &mut kinds {
            nk.la = ceil_log2(nk.n_mats);
        }
        if cursor > layout.pad_start() {
            return Err("the slack blocks overlap the pad slot".into());
        }
        Ok(NormSpec { n, cc, kinds, mats, z_end: cursor })
    }

    /// The no-wrap condition for the field of prime `p`: `rows * max a' + 2^K < p` for every
    /// kind. Then `S + z = cap` over `F` is an equation over the integers.
    pub fn check_nowrap(&self, p: u64) -> Result<(), String> {
        for nk in &self.kinds {
            let top = nk.max_rows as u128 * u128::from(nk.max_a) + (1u128 << nk.k_bits);
            if top >= u128::from(p) {
                return Err(format!(
                    "no-wrap fails for {:?}: rows {} * max a' {} + 2^{} = {top} >= p {p}",
                    nk.kind, nk.max_rows, nk.max_a, nk.k_bits
                ));
            }
        }
        Ok(())
    }
}

/// The random combination of the argument: per kind `mu`, `rho_J` (`b` coordinates) and `rho_M` (`la`).
#[derive(Clone, Debug)]
pub struct EwChallenges<C: FieldCfg> {
    pub mu: Vec<E3<C>>,
    pub rho_j: Vec<Vec<E3<C>>>,
    pub rho_m: Vec<Vec<E3<C>>>,
}

fn eq_pair<C: FieldCfg>(a: &[E3<C>], b: &[E3<C>]) -> E3<C> {
    a.iter().zip(b).fold(E3::<C>::ONE, |acc, (x, y)| acc * (*x * *y + (E3::<C>::ONE - *x) * (E3::<C>::ONE - *y)))
}

impl NormSpec {
    /// Draw the combination: per kind `mu`, then `b` `rho_j`, then `la` `rho_m`.
    pub fn draw<C: FieldCfg, T: Challenger<C>>(&self, ts: &mut T) -> EwChallenges<C> {
        let mut out = EwChallenges { mu: Vec::new(), rho_j: Vec::new(), rho_m: Vec::new() };
        for nk in &self.kinds {
            out.mu.push(ts.challenge("mu"));
            out.rho_j.push((0..nk.b).map(|_| ts.challenge("rho_j")).collect());
            out.rho_m.push((0..nk.la).map(|_| ts.challenge("rho_m")).collect());
        }
        out
    }

    /// The event sequence that the argument requires (the order rule, as in `rw3_expected`).
    pub fn expected_events(&self) -> Vec<Event> {
        let mut v = vec![Event::Absorb("R_R"), Event::Absorb("R_A"), Event::Absorb("R_Z")];
        for nk in &self.kinds {
            v.push(Event::Challenge("mu"));
            v.extend((0..nk.b).map(|_| Event::Challenge("rho_j")));
            v.extend((0..nk.la).map(|_| Event::Challenge("rho_m")));
        }
        v.extend((0..self.n).map(|_| Event::Challenge("tau")));
        v.push(Event::Challenge("lambda"));
        v.push(Event::Absorb("S_H"));
        v.push(Event::Challenge("eps"));
        for _ in 0..self.n {
            v.push(Event::Absorb("msg"));
            v.push(Event::Challenge("r"));
        }
        v.push(Event::Absorb("finals"));
        v.push(Event::JointOpen { roots: 3, claims: 4 });
        v
    }

    /// The constant of the claim: `sum_k mu_k cap_k sum_{local < n_k} eq(rho_M^k, local)`.
    pub fn constant<C: FieldCfg>(&self, ch: &EwChallenges<C>) -> E3<C> {
        let mut c = E3::<C>::ZERO;
        for (ki, nk) in self.kinds.iter().enumerate() {
            let em = (0..nk.n_mats).fold(E3::<C>::ZERO, |a, l| a + eq_point(&ch.rho_m[ki], l));
            c = c + ch.mu[ki] * E3::<C>::from_u64(nk.cap) * em;
        }
        c
    }

    /// `(w~(r), om~(r), lz~(r))` from the structure, `O(#chunks)`.
    pub fn publics_at<C: FieldCfg>(&self, ch: &EwChallenges<C>, r: &[E3<C>]) -> (E3<C>, E3<C>, E3<C>) {
        assert_eq!(r.len(), self.n);
        let eh = eq_table(&r[self.cc..]);
        let (mut w, mut om, mut lz) = (E3::<C>::ZERO, E3::<C>::ZERO, E3::<C>::ZERO);
        // Per kind: T(u) = sum_{t<K} 2^t eq(u, t), U(u) = sum_{t<K} eq(u, t) over u = r[b..b+t_bits].
        let tu: Vec<(E3<C>, E3<C>)> = self
            .kinds
            .iter()
            .map(|nk| {
                let et = eq_table(&r[nk.b..nk.b + nk.t_bits]);
                let mut t = E3::<C>::ZERO;
                let mut u = E3::<C>::ZERO;
                for (i, e) in et.iter().enumerate().take(nk.k_bits) {
                    t = t + *e * E3::<C>::from_u64(1u64 << i);
                    u = u + *e;
                }
                (t, u)
            })
            .collect();
        for m in &self.mats {
            let nk = &self.kinds[m.kind_ix];
            let (ki, b) = (m.kind_ix, nk.b);
            let fac = ch.mu[ki] * eq_point(&ch.rho_m[ki], m.local) * eq_pair(&ch.rho_j[ki], &r[..b]);
            let chunks = (m.first_chunk..m.first_chunk + m.n_chunks).fold(E3::<C>::ZERO, |a, c| a + eh[c]);
            w = w + fac * chunks;
            let addr = eq_point(&r[nk.t_bits + b..], m.z_start >> (nk.t_bits + b));
            om = om + fac * addr * tu[ki].0;
            lz = lz + addr * tu[ki].1;
        }
        (w, om, lz)
    }

    /// The dense tables `(w, om, lz)` over the cube: the reference of [`Self::publics_at`] and the
    /// input of the CPU prover.
    pub fn dense<C: FieldCfg>(&self, ch: &EwChallenges<C>) -> (Vec<E3<C>>, Vec<E3<C>>, Vec<E3<C>>) {
        let size = 1usize << self.n;
        let (mut w, mut om, mut lz) =
            (vec![E3::<C>::ZERO; size], vec![E3::<C>::ZERO; size], vec![E3::<C>::ZERO; size]);
        for m in &self.mats {
            let nk = &self.kinds[m.kind_ix];
            let (ki, b) = (m.kind_ix, nk.b);
            let eqj = eq_table(&ch.rho_j[ki]);
            let em = ch.mu[ki] * eq_point(&ch.rho_m[ki], m.local);
            for c in m.first_chunk..m.first_chunk + m.n_chunks {
                for off in 0..1usize << self.cc {
                    w[(c << self.cc) + off] = em * eqj[off & ((1 << b) - 1)];
                }
            }
            for t in 0..nk.k_bits {
                for (j, e) in eqj.iter().enumerate() {
                    let at = m.z_start + (t << b) + j;
                    om[at] = em * *e * E3::<C>::from_u64(1u64 << t);
                    lz[at] = E3::<C>::ONE;
                }
            }
        }
        (w, om, lz)
    }
}

/// The proof of the norm argument over field `C`: `S_H`, `n` round messages, the 3 finals and the opening.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormProof<C: FieldCfg> {
    pub layout_id: u8,
    pub pcs_kind: u8,
    /// `R_A` of the range proof (the same root: 1 oracle for `a'`).
    pub r_a: Root,

    pub r_z: Root,
    pub s_h: E3<C>,
    pub msgs: Vec<[E3<C>; 5]>,
    pub a_r: E3<C>,
    pub z_r: E3<C>,
    pub hm_r: E3<C>,
    pub opening: Vec<u8>,
}

const NORM_MAGIC: &[u8; 8] = b"FASREWN6";
const NORM_VERSION: u32 = 1;

impl<C: FieldCfg> NormProof<C> {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(NORM_MAGIC);
        wire::put_u32(&mut w, NORM_VERSION);
        w.extend_from_slice(&[C::ID, self.layout_id, self.pcs_kind, self.msgs.len() as u8]);
        w.extend_from_slice(&self.r_a);
        w.extend_from_slice(&self.r_z);
        w.extend_from_slice(&self.s_h.to_bytes());
        for m in &self.msgs {
            for e in m {
                w.extend_from_slice(&e.to_bytes());
            }
        }
        for e in [self.a_r, self.z_r, self.hm_r] {
            w.extend_from_slice(&e.to_bytes());
        }
        wire::put_bytes(&mut w, &self.opening);
        w
    }

    /// Total decoder of the whole buffer: a truncation, a trailing byte, a bad magic, version,
    /// field id or a non-canonical limb is an `Err(detail)`, never a panic.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        let bad = |e: wire::WireError| format!("{e:?}");
        let mut r = Reader::new(buf);
        if r.take(8).map_err(bad)? != &NORM_MAGIC[..] {
            return Err("norm proof magic".into());
        }
        let v = r.u32().map_err(bad)?;
        if v != NORM_VERSION {
            return Err(format!("norm proof version {v}"));
        }
        let hdr = r.take(4).map_err(bad)?;
        let (fid, layout_id, pcs_kind, n) = (hdr[0], hdr[1], hdr[2], hdr[3] as usize);
        if fid != C::ID {
            return Err(format!("field id {fid}, this verifier reads {}", C::ID));
        }
        if n == 0 || n > 40 {
            return Err(format!("n_vars {n}"));
        }
        let (r_a, r_z) = (r.arr32().map_err(bad)?, r.arr32().map_err(bad)?);
        let e = |r: &mut Reader<'_>| -> Result<E3<C>, String> {
            let b = r.take(24).map_err(bad)?;
            E3::<C>::from_bytes(b).ok_or_else(|| "non-canonical limb".to_string())
        };
        let s_h = e(&mut r)?;
        let mut msgs = Vec::with_capacity(n);
        for _ in 0..n {
            let mut g = [E3::<C>::ZERO; 5];
            for x in &mut g {
                *x = e(&mut r)?;
            }
            msgs.push(g);
        }
        let (a_r, z_r, hm_r) = (e(&mut r)?, e(&mut r)?, e(&mut r)?);
        let opening = r.bytes().map_err(bad)?;
        r.finish().map_err(bad)?;
        Ok(NormProof { layout_id, pcs_kind, r_a, r_z, s_h, msgs, a_r, z_r, hm_r, opening })
    }
}

/// The 4 claims of the argument for the joint opening over `[R_R, R_A, R_Z]`.
pub fn norm_claims<C: FieldCfg>(n: usize, r: &[E3<C>], p: &NormProof<C>) -> Vec<OpenClaim<C>> {
    let mut mono = Vec::with_capacity(5 * n);
    let mut ws = Vec::with_capacity(5 * n);
    let half = E3::<C>::from_u64(1u64 << (n - 1));
    for ri in r.iter().take(n) {
        let mut pw = E3::<C>::ONE;
        for j in 0..5 {
            mono.push(pw);
            pw = pw * *ri;
            ws.push(if j == 0 { half.scale(2) } else { half });
        }
    }
    vec![
        OpenClaim { terms: vec![(1, 0, E3::ONE)], point: ClaimPoint::Mle(r.to_vec()), value: p.a_r },
        OpenClaim { terms: vec![(2, 0, E3::ONE)], point: ClaimPoint::Mle(r.to_vec()), value: p.z_r },
        OpenClaim { terms: vec![(2, 1, E3::ONE)], point: ClaimPoint::Weights(mono), value: p.hm_r },
        OpenClaim { terms: vec![(2, 1, E3::ONE)], point: ClaimPoint::Weights(ws), value: p.s_h },
    ]
}

/// The transcript domain of the argument (prover and verifier).
pub const FS_EW_DOMAIN: &[u8] = b"FASR-RWRANGE-EW-v1";

/// The mutation seam of the removal controls: each variant removes 1 check of the norm verifier.
/// Production passes [`EwMutation::None`] only.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EwMutation {
    None,
    /// Skip `g_0(0) + g_0(1) = claim` and the later round sums.
    SkipRoundSum,
    /// Skip the final identity at `r`.
    SkipFinal,
    /// Leave the booleanity term out of the final identity.
    SkipBoolean,
    /// Skip the no-wrap condition.
    SkipNoWrap,
    /// Skip the order rule.
    SkipOrder,
    /// Absorb the mask-bearing root `R_Z` after the `tau` challenges (CC-28: a late mask root).
    LateMaskRoot,
    /// The same late replay with the order rule removed (the removal control of CC-28).
    LateMaskRootNoRule,
}

/// What a checked argument leaves for the joint opening.
#[derive(Clone, Debug)]
pub struct NormChecked<C: FieldCfg> {
    pub roots: [Root; 3],
    pub claims: Vec<OpenClaim<C>>,
    pub opening: Vec<u8>,
    /// The transcript state at the `JointOpen` event of the argument.
    pub bind: [u8; 32],
}

impl<C: FieldCfg> NormChecked<C> {
    /// The joint opening, the last step.
    pub fn open(&self, opener: &dyn JointOpening<C>, layout: &Layout) -> Result<(), Refusal> {
        self.open_ctx(opener, layout, 0, 0)
    }

    /// [`Self::open`] with the registered `rv` and `N_max` of the opening context.
    pub fn open_ctx(&self, opener: &dyn JointOpening<C>, layout: &Layout, rv: u8, n_max: u32) -> Result<(), Refusal> {
        let ctx = super::wrange::OpenCtx { which: super::wrange::OpenWhich::Norm, bind: self.bind, rv, n_max };
        opener.verify_ctx(&ctx, &self.roots, &self.claims, layout, &self.opening)
    }
}

fn ew3(detail: impl Into<String>) -> Refusal {
    Refusal { name: NAME_EW3, site: "E(W)", detail: detail.into() }
}

/// **Verify the norm argument, every check except the opening.** `r_r` is the registered root,
/// `range_r_a` the `R_A` of the range proof of the same file (the argument must read that oracle:
/// another root is refused by R-EW2), `expects_kind` the header kind of the opener.
pub fn check_norm<C: FieldCfg>(
    layout: &Layout,
    caps: &EwCaps,
    r_r: &Root,
    range_r_a: &Root,
    body: &[u8],
    expects_kind: Option<u8>,
    mutation: EwMutation,
) -> Result<NormChecked<C>, Refusal> {
    check_norm_hdr::<C>(layout, caps, r_r, range_r_a, body, expects_kind, mutation, None)
}

/// [`check_norm`] with the `REG14` header (`rv`, `lp`, `N_max`) in the initial transcript state
/// (`None` is [`check_norm`]). A registered norm argument runs under `Some` (P2-6).
#[allow(clippy::too_many_arguments)]
pub fn check_norm_hdr<C: FieldCfg>(
    layout: &Layout,
    caps: &EwCaps,
    r_r: &Root,
    range_r_a: &Root,
    body: &[u8],
    expects_kind: Option<u8>,
    mutation: EwMutation,
    hdr: Option<&[u8; 14]>,
) -> Result<NormChecked<C>, Refusal> {
    let p = NormProof::<C>::from_bytes(body).map_err(|e| ew3(format!("malformed: {e}")))?;
    if p.layout_id != layout.id || p.msgs.len() != layout.n_vars as usize {
        return Err(ew3("the argument is not over the layout of this verifier"));
    }
    if p.r_a != *range_r_a {
        return Err(Refusal {
            name: NAME_EW2,
            site: "E(W)",
            detail: "the norm argument reads another R_A than the range proof".into(),
        });
    }
    if let Some(k) = expects_kind {
        if p.pcs_kind != k {
            return Err(Refusal {
                name: super::v6zk::NAME_PCS_KIND,
                site: "E(W)",
                detail: format!("commitment kind {} where this verifier reads {k}", p.pcs_kind),
            });
        }
    }
    let spec = NormSpec::new(layout, caps).map_err(|e| ew3(format!("structure: {e}")))?;
    if mutation != EwMutation::SkipNoWrap {
        spec.check_nowrap(C::P).map_err(|e| ew3(e))?;
    }
    let n = spec.n;

    // Replay the transcript, then the order rule.
    let mut ts = Transcript::new_hdr(FS_EW_DOMAIN, &layout.digest(), hdr);
    let late = matches!(mutation, EwMutation::LateMaskRoot | EwMutation::LateMaskRootNoRule);
    ts.absorb("R_R", r_r);
    ts.absorb("R_A", &p.r_a);
    if !late {
        ts.absorb("R_Z", &p.r_z);
    }
    let ch = spec.draw::<C, _>(&mut ts);
    let tau: Vec<E3<C>> = (0..n).map(|_| ts.challenge("tau")).collect();
    if late {
        ts.absorb("R_Z", &p.r_z);
    }
    let lambda: E3<C> = ts.challenge("lambda");
    ts.absorb("S_H", &p.s_h.to_bytes());
    let eps: E3<C> = ts.challenge("eps");
    let mut r = Vec::with_capacity(n);
    for g in &p.msgs {
        let mut b = Vec::with_capacity(5 * 24);
        for e in g {
            b.extend_from_slice(&e.to_bytes());
        }
        ts.absorb("msg", &b);
        r.push(ts.challenge("r"));
    }
    let mut fb = Vec::with_capacity(3 * 24);
    for e in [p.a_r, p.z_r, p.hm_r] {
        fb.extend_from_slice(&e.to_bytes());
    }
    ts.absorb("finals", &fb);
    let claims = norm_claims(n, &r, &p);
    ts.mark(Event::JointOpen { roots: 3, claims: claims.len() });
    super::wrange::pad_slot_guard(&claims, layout)?;
    if !matches!(mutation, EwMutation::SkipOrder | EwMutation::LateMaskRootNoRule) && ts.events != spec.expected_events() {
        return Err(Refusal {
            name: super::v6zk::NAME_R_W3,
            site: "E(W)",
            detail: "the transcript order is not the order of the rule (the mask root comes before every challenge of the sum-check)".into(),
        });
    }

    // The sum-check: claim0 = C + eps S_H, rounds, final identity.
    if eps.is_zero() {
        return Err(ew3("eps is zero"));
    }
    let mut claim = spec.constant(&ch) + eps * p.s_h;
    for (i, g) in p.msgs.iter().enumerate() {
        if mutation != EwMutation::SkipRoundSum && g[0] + g[1] != claim {
            return Err(ew3(format!("round {i}: g(0) + g(1) is not the claim")));
        }
        claim = interp5(g, r[i]);
    }
    let (w_r, om_r, lz_r) = spec.publics_at(&ch, &r);
    let eq_tau_r = tau.iter().zip(&r).fold(E3::<C>::ONE, |a, (t, ri)| {
        a * (*t * *ri + (E3::<C>::ONE - *t) * (E3::<C>::ONE - *ri))
    });
    let mut g_r = w_r * p.a_r + om_r * p.z_r;
    if mutation != EwMutation::SkipBoolean {
        g_r = g_r + lambda * eq_tau_r * lz_r * p.z_r * (E3::<C>::ONE - p.z_r);
    }
    if mutation != EwMutation::SkipFinal && claim != g_r + eps * p.hm_r {
        return Err(ew3("the final identity at r fails"));
    }
    Ok(NormChecked { roots: [*r_r, p.r_a, p.r_z], claims, opening: p.opening, bind: ts.digest() })
}

#[derive(Clone, Debug)]
pub enum EwOutcome<C: FieldCfg> {
    ArgumentOwed,
    Checked(NormChecked<C>),
}

/// **The verifier side of the section with the argument.** `G-EW-CAP`, R-EW1 and R-EW2 first
/// ([`check_section_caps`]), then [`check_norm`] when the file holds an argument.
#[allow(clippy::too_many_arguments)]
pub fn verify_section<C: FieldCfg>(
    sec: &EwSection,
    stmt: u8,
    want: Option<EwCaps>,
    r_r: &Root,
    policy: EwPolicy,
    layout: &Layout,
    range_r_a: &Root,
    expects_kind: Option<u8>,
    mutation: EwMutation,
) -> Result<EwOutcome<C>, Refusal> {
    verify_section_hdr::<C>(sec, stmt, want, r_r, policy, layout, range_r_a, expects_kind, mutation, None)
}

/// [`verify_section`] with the `REG14` header in the initial state of the norm transcript.
#[allow(clippy::too_many_arguments)]
pub fn verify_section_hdr<C: FieldCfg>(
    sec: &EwSection,
    stmt: u8,
    want: Option<EwCaps>,
    r_r: &Root,
    policy: EwPolicy,
    layout: &Layout,
    range_r_a: &Root,
    expects_kind: Option<u8>,
    mutation: EwMutation,
    hdr: Option<&[u8; 14]>,
) -> Result<EwOutcome<C>, Refusal> {
    match check_section_caps(sec, stmt, want, r_r, policy)? {
        EwStatus::ArgumentOwed => Ok(EwOutcome::ArgumentOwed),
        EwStatus::ArgumentPresent => {
            let (_, body) = sec.argument.as_ref().expect("present");
            check_norm_hdr::<C>(layout, &sec.caps, r_r, range_r_a, body, expects_kind, mutation, hdr).map(EwOutcome::Checked)
        }
    }
}
