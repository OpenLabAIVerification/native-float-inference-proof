use super::field::{B, ChallengeField, P};
use super::fs::{Blake3Chain, FsChain, Tag};
use zkml_verifier::fasr_next::is_v6zk;
use zkml_verifier::frac_table_v6::FRAC_DOWN;
use zkml_verifier::registration_v4::v6zk::Refusal;

/// Refusal: the descale relation is asked for at a statement byte other than `0xF6`.
pub const NAME_DESCALE_BYTE: &str = "descale relation outside statement 0xF6";
/// Refusal: the challenge field is not GF(p^3).
pub const NAME_DESCALE_FIELD: &str = "descale challenge field is not GF(p^3) at statement 0xF6";
/// Refusal: the weight frac is not the F-1 constant of `down` (a wrong scale).
pub const NAME_DESCALE_SCALE: &str = "descale weight frac differs from the F-1 constant";
/// Refusal: the output frac is not 25.
pub const NAME_DESCALE_OUT_FRAC: &str = "descale output frac is not 25";
/// Refusal: the shift `k` is outside 7 to 18.
pub const NAME_DESCALE_K_RANGE: &str = "descale shift outside 7 to 18";
/// Refusal: the proof's statement differs from the auditor's statement.
pub const NAME_DESCALE_STMT: &str = "descale statement differs from the registered statement";
/// Refusal: the factor is not `2^k`.
pub const NAME_DESCALE_FACTOR: &str = "descale factor is not 2^k";
/// Refusal: a per-block shift field is on the wire (the `f_b` leak).
pub const NAME_DESCALE_SHIFT_FIELD: &str = "per-block shift field present in the descale proof";
/// Refusal: a column length differs from `n`.
pub const NAME_DESCALE_LEN: &str = "descale column length differs from n";
/// Refusal: a column element is not a canonical field element.
pub const NAME_DESCALE_NONCANON: &str = "descale column element not canonical";
/// Refusal: a column differs from its digest.
pub const NAME_DESCALE_COMMIT: &str = "descale column differs from its digest";
/// Refusal: the challenge is not the one of the fixed transcript order.
pub const NAME_DESCALE_ORDER: &str = "descale challenge not from the fixed transcript order";
/// Refusal: a remainder is outside `[0, 2^k)`.
pub const NAME_DESCALE_REM_RANGE: &str = "descale remainder outside 0 to 2^k";
/// Refusal: an output magnitude is above `B(k)`.
pub const NAME_DESCALE_Q_BOUND: &str = "descale output above the R-CLIP bound";
/// Refusal: the relation `z = 2^k q + rem` fails.
pub const NAME_DESCALE_RELATION: &str = "descale relation z = 2^k q + rem fails";
/// Refusal: the operand frac is not the value of the F-1 table for the layer (B2-5).
pub const NAME_DESCALE_F_ACT: &str = "descale operand frac differs from the F-1 table at statement 0xF6";

/// Site of a prover refusal.
pub const SITE_PROVER: &str = "DescaleProver";
/// Site of a verifier refusal.
pub const SITE_VERIFIER: &str = "DescaleVerifier";

/// The fixed output frac of `mlp_out` (CC-54: 25).
pub const F_OUT: u32 = 25;
/// Smallest shift: `f_act = 14`.
pub const K_MIN: u32 = 7;
/// Largest shift: `f_act = 25`.
pub const K_MAX: u32 = 18;
/// The weight frac of `down` at F-1.
pub const F_W: u32 = FRAC_DOWN;
#[cfg(any(test, feature = "test-support"))]
const HALF: u64 = (P - 1) / 2;

/// `B(k) = floor((p - 2^k) / 2^(k+1))`.
pub const fn q_bound(k: u32) -> u64 {
    (P - (1u64 << k)) / (1u64 << (k + 1))
}

/// The public statement of 1 descale site: layer, element count, operand frac, weight frac, output frac.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescaleStatement {
    pub layer: u32,
    pub n: u64,
    pub f_act: u32,
    pub f_w: u32,
    pub f_out: u32,
}

impl DescaleStatement {
    /// The statement of the table: F-1 weight frac and output frac 25.
    pub fn for_layer(layer: u32, n: u64, f_act: u32) -> Self {
        DescaleStatement { layer, n, f_act, f_w: F_W, f_out: F_OUT }
    }

    /// The shift `k`: from the statement only. Refuses a wrong scale, a wrong output frac and a
    /// shift outside `7..=18`.
    pub fn shift(&self) -> Result<u32, &'static str> {
        if self.f_w != F_W {
            return Err(NAME_DESCALE_SCALE);
        }
        if self.f_out != F_OUT {
            return Err(NAME_DESCALE_OUT_FRAC);
        }
        let k = (self.f_act + self.f_w).checked_sub(self.f_out).ok_or(NAME_DESCALE_K_RANGE)?;
        if !(K_MIN..=K_MAX).contains(&k) {
            return Err(NAME_DESCALE_K_RANGE);
        }
        Ok(k)
    }
}

fn refuse(site: &'static str, name: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal { name, site, detail: detail.into() }
}

// ---------------------------------------------------------------------------
// B2-5: the operand frac f_act from the F-1 table
// ---------------------------------------------------------------------------

/// Layers of the registered shape `1x4096x16`.
pub const LAYERS_V6: usize = 16;

/// The operand frac `f_act` of the `down` GEMM per layer at `0xF6` (frac of `h_s`): a constant of
/// (shape, statement byte, F-1), never a function of W. The values are OWED: see
/// [`F_ACT_TABLE_V6`]. The constructor refuses a value whose shift is outside `7..=18`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FActTable {
    f_act: [u32; LAYERS_V6],
}

impl FActTable {
    /// A table of 16 operand fracs, each with a shift `k` in `7..=18`.
    pub fn new(f_act: [u32; LAYERS_V6]) -> Result<Self, Refusal> {
        for (l, &f) in f_act.iter().enumerate() {
            DescaleStatement::for_layer(l as u32, 1, f)
                .shift()
                .map_err(|n| refuse(SITE_VERIFIER, n, format!("table layer {l} f_act {f}")))?;
        }
        Ok(FActTable { f_act })
    }

    /// The table value of `layer`. A layer outside the shape is refused by name.
    pub fn f_act(&self, layer: u32) -> Result<u32, Refusal> {
        self.f_act.get(layer as usize).copied().ok_or_else(|| {
            refuse(SITE_VERIFIER, NAME_DESCALE_F_ACT, format!("layer {layer} outside the {LAYERS_V6}-layer table"))
        })
    }

    pub fn statement(&self, layer: u32, n: u64) -> Result<DescaleStatement, Refusal> {
        Ok(DescaleStatement::for_layer(layer, n, self.f_act(layer)?))
    }
}

/// The production table of `f_act` per layer. `None` until the F-1 text pins the frac of `h_s`
/// (OI-14: `F_H` 39 or 40 is open; the FMAX table is a census of today's fitted fracs, which are
/// functions of W). No value is invented: a build that needs a statement before this is `Some`
/// has no statement to prove at `0xF6`.
pub const F_ACT_TABLE_V6: Option<FActTable> = None;

fn f_act_core(applies: Key, stmt: u8, table: &FActTable, ds: &DescaleStatement) -> Result<(), Refusal> {
    if !applies(stmt) {
        return Err(refuse(SITE_VERIFIER, NAME_DESCALE_BYTE, format!("byte {stmt:#04x}")));
    }
    let want = table.f_act(ds.layer)?;
    if ds.f_act != want {
        return Err(refuse(
            SITE_VERIFIER,
            NAME_DESCALE_F_ACT,
            format!("layer {} f_act {}, table {want}", ds.layer, ds.f_act),
        ));
    }
    Ok(())
}

/// B2-5: the statement carries the operand frac of the F-1 table for its layer, nothing else.
/// Acts at the exact byte `0xF6`; at every other byte the relation does not exist and this refuses
/// by [`NAME_DESCALE_BYTE`].
pub fn check_f_act(stmt: u8, table: &FActTable, ds: &DescaleStatement) -> Result<(), Refusal> {
    f_act_core(&is_v6zk, stmt, table, ds)
}

// ---------------------------------------------------------------------------
// B2-6: R-CLIP of the committed form
// ---------------------------------------------------------------------------

/// O2: the `MLP_OUT` cast table clips `q` at `floor(B(k))` per layer (`cast_table.rs` CLIP row).
/// Without it nothing in the committed form bounds `q`: the wrap pair is accepted.
pub const R_CLIP_O2: &str = "O2: MLP_OUT cast-table clip at floor(B(k)) per layer";

pub const R_CLIP_O4: &str = "O4: LQ screen-line spec row, Delta refusal line 19 to 18 at A_cap 155,517,726";

pub const R_CLIP_LQ_LOG2: f64 = 62.999_999_999_66;

/// The contract of the committed `q`: the 2 rows that carry R-CLIP and the clip value per layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RClipContract {
    /// The 2 named rows, in order: O2 then O4.
    pub rows: [&'static str; 2],
    /// `floor(B(k_l))` for each layer: the value of the O2 clip row.
    pub clip_q: [u64; LAYERS_V6],
    /// The shift `k_l` of each layer.
    pub k: [u32; LAYERS_V6],
}

/// The R-CLIP contract of the committed form for a table. Refuses a table with a shift outside
/// `7..=18` (cannot happen for a table built by [`FActTable::new`]).
pub fn r_clip_committed_contract(table: &FActTable) -> Result<RClipContract, Refusal> {
    let mut clip_q = [0u64; LAYERS_V6];
    let mut k = [0u32; LAYERS_V6];
    for l in 0..LAYERS_V6 {
        let ds = table.statement(l as u32, 1)?;
        k[l] = ds.shift().map_err(|n| refuse(SITE_VERIFIER, n, format!("layer {l}")))?;
        clip_q[l] = q_bound(k[l]);
    }
    Ok(RClipContract { rows: [R_CLIP_O2, R_CLIP_O4], clip_q, k })
}

// ---------------------------------------------------------------------------
// the prover's scalar steps: no branch, no match, no index, no table
// ---------------------------------------------------------------------------

/// The centred lift of a canonical element: `x` if `x <= (p-1)/2`, else `x - p`. Masks only.
#[cfg(any(test, feature = "test-support"))]
#[inline(never)]
fn fold_signed(x: u64) -> i64 {
    let gt = HALF.wrapping_sub(x) >> 63;
    let mask = gt.wrapping_neg();
    x.wrapping_sub(P & mask) as i64
}

/// The canonical element of a signed value of magnitude below `p/2`. Masks only.
#[cfg(any(test, feature = "test-support"))]
#[inline(never)]
fn unfold(v: i64) -> u64 {
    let neg = ((v as u64) >> 63).wrapping_neg();
    (v as u64).wrapping_add(P & neg)
}

/// `(q, rem)` of `z` at the public shift `k`: `q = z >> k` (floor) and `rem = z mod 2^k`
/// (two's complement mask, so `rem >= 0`). The shift is public; no step reads a secret bit as a
/// branch or an index.
#[cfg(any(test, feature = "test-support"))]
#[inline(never)]
fn descale_one(z: u64, k: u32) -> (u64, u64) {
    let s = fold_signed(z);
    let q = s >> k;
    let rem = (s as u64) & ((1u64 << k).wrapping_sub(1));
    (unfold(q), rem)
}

/// `0` iff `|q| <= bound` and `z` is canonical, else a nonzero word. Masks only.
#[cfg(any(test, feature = "test-support"))]
#[inline(never)]
fn q_flag(z: u64, q_signed: i64, bound: u64) -> u64 {
    let sign = ((q_signed >> 63) as u64) & 1;
    let mag = ((q_signed as u64) ^ sign.wrapping_neg()).wrapping_add(sign);
    let over = bound.wrapping_sub(mag) >> 63;
    let noncanon = (((P - 1) as u128).wrapping_sub(z as u128) >> 127) as u64;
    over | noncanon
}

#[cfg(any(test, feature = "test-support"))]
/// The columns `(q, rem)` of `z` and an aggregate flag: `0` iff every element is canonical and has
/// `|q| <= B(k)`. The loop trip count is the public `n`.
fn descale_cols(z: &[u64], k: u32) -> (Vec<u64>, Vec<u64>, u64) {
    let bound = q_bound(k);
    let mut q = Vec::with_capacity(z.len());
    let mut r = Vec::with_capacity(z.len());
    let mut flag = 0u64;
    for &zi in z {
        let (qi, ri) = descale_one(zi, k);
        flag |= q_flag(zi, fold_signed(qi), bound);
        q.push(qi);
        r.push(ri);
    }
    (q, r, flag)
}

// ---------------------------------------------------------------------------
// digests and the fixed transcript order
// ---------------------------------------------------------------------------

#[cfg(any(test, feature = "test-support"))]
const CTX_COL: &str = "fasr-zkml 2026-11-30 v6zk P1 descale column";
const CHAIN_PARAMS: &[u8] = b"v6zk p1 descale F_OUT=25 K=7..18 order=stmt,z,q,rem,gamma";
const TAG_STMT: Tag = Tag::new(b"v6zk/p1-descale/stmt");
#[cfg(any(test, feature = "test-support"))]
const TAG_Z: Tag = Tag::new(b"v6zk/p1-descale/digest-z");
#[cfg(any(test, feature = "test-support"))]
const TAG_Q: Tag = Tag::new(b"v6zk/p1-descale/digest-q");
#[cfg(any(test, feature = "test-support"))]
const TAG_REM: Tag = Tag::new(b"v6zk/p1-descale/digest-rem");
#[cfg(any(test, feature = "test-support"))]
const TAG_GAMMA: Tag = Tag::new(b"v6zk/p1-descale/gamma");

#[cfg(any(test, feature = "test-support"))]
fn column_digest(label: &[u8], salt: &[u8; 32], col: &[u64]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key(CTX_COL);
    h.update(&(label.len() as u64).to_le_bytes());
    h.update(label);
    h.update(salt);
    h.update(&(col.len() as u64).to_le_bytes());
    for v in col {
        h.update(&v.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// A fresh chain of the descale transcript.
pub fn open_chain<C: ChallengeField>() -> Blake3Chain {
    let pd = *blake3::hash(CHAIN_PARAMS).as_bytes();
    Blake3Chain::new(b"fasr-v6zk-p1-descale", 0x07, C::FIELD_ID, &pd)
}

/// Absorb the statement: the first event of the order.
pub fn absorb_statement(ch: &mut Blake3Chain, stmt: u8, ds: &DescaleStatement, k: u32) {
    let mut b = Vec::with_capacity(1 + 4 + 8 + 4 * 4);
    b.push(stmt);
    b.extend_from_slice(&ds.layer.to_le_bytes());
    b.extend_from_slice(&ds.n.to_le_bytes());
    for v in [ds.f_act, ds.f_w, ds.f_out, k] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    ch.absorb(TAG_STMT, &b);
}

/// The fixed order: statement, digest of `z`, digest of `q`, digest of `rem`, then `gamma`.
#[cfg(any(test, feature = "test-support"))]
fn gamma_in_order<C: ChallengeField>(stmt: u8, ds: &DescaleStatement, k: u32, d: &[[u8; 32]; 3]) -> C {
    let mut ch = open_chain::<C>();
    absorb_statement(&mut ch, stmt, ds, k);
    ch.absorb(TAG_Z, &d[0]);
    ch.absorb(TAG_Q, &d[1]);
    ch.absorb(TAG_REM, &d[2]);
    C::challenge(&mut ch, TAG_GAMMA)
}

// ---------------------------------------------------------------------------
// proof, prover
// ---------------------------------------------------------------------------

/// The reference proof of 1 descale site. The columns are ORACLE OPENINGS of the reference (see
/// the module doc); they are not a `0xF6` wire form.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescaleProof<C: ChallengeField> {
    pub stmt: DescaleStatement,
    /// `2^k` as the prover applied it.
    pub factor: u64,
    /// MUST be empty: a per-block shift would be an `f_b` on the wire.
    pub block_shifts: Vec<u8>,
    pub salt: [u8; 32],
    /// Digests of `z`, `q`, `rem`.
    pub digests: [[u8; 32]; 3],
    /// The challenge the prover used.
    pub gamma: C,
    pub z: Vec<u64>,
    pub q: Vec<u64>,
    pub rem: Vec<u64>,
}

#[cfg(any(test, feature = "test-support"))]
impl<C: ChallengeField> DescaleProof<C> {
    /// Recompute the 3 digests and `gamma` over the columns as they stand (an attacker who
    /// re-commits after a change). The factor, the statement and the shifts are not touched.
    pub fn reseal(&mut self, stmt: u8) {
        let k = self.stmt.shift().unwrap_or(K_MIN);
        self.digests = [
            column_digest(b"z", &self.salt, &self.z),
            column_digest(b"q", &self.salt, &self.q),
            column_digest(b"rem", &self.salt, &self.rem),
        ];
        self.gamma = gamma_in_order::<C>(stmt, &self.stmt, k, &self.digests);
    }
}

/// The reference prover. Refuses before it writes anything when the byte, the field or the
/// statement is wrong, and once, after the loop, when a magnitude is above `B(k)`.
#[cfg(any(test, feature = "test-support"))]
pub fn prove_descale<C: ChallengeField>(
    stmt: u8,
    ds: &DescaleStatement,
    z: &[u64],
    salt: [u8; 32],
) -> Result<DescaleProof<C>, Refusal> {
    prove_core(&is_v6zk, stmt, ds, z, salt)
}

#[cfg(any(test, feature = "test-support"))]
fn prove_core<C: ChallengeField>(
    applies: Key,
    stmt: u8,
    ds: &DescaleStatement,
    z: &[u64],
    salt: [u8; 32],
) -> Result<DescaleProof<C>, Refusal> {
    if !applies(stmt) {
        return Err(refuse(SITE_PROVER, NAME_DESCALE_BYTE, format!("byte {stmt:#04x}")));
    }
    if C::DEGREE != 3 {
        return Err(refuse(SITE_PROVER, NAME_DESCALE_FIELD, format!("degree {}", C::DEGREE)));
    }
    let k = ds.shift().map_err(|n| refuse(SITE_PROVER, n, format!("{ds:?}")))?;
    if z.len() as u64 != ds.n {
        return Err(refuse(SITE_PROVER, NAME_DESCALE_LEN, format!("{} values, n {}", z.len(), ds.n)));
    }
    let (q, rem, flag) = descale_cols(z, k);
    if flag != 0 {
        return Err(refuse(SITE_PROVER, NAME_DESCALE_Q_BOUND, "a magnitude is above B(k) or not canonical"));
    }
    let digests = [column_digest(b"z", &salt, z), column_digest(b"q", &salt, &q), column_digest(b"rem", &salt, &rem)];
    let gamma = gamma_in_order::<C>(stmt, ds, k, &digests);
    Ok(DescaleProof {
        stmt: *ds,
        factor: 1u64 << k,
        block_shifts: Vec::new(),
        salt,
        digests,
        gamma,
        z: z.to_vec(),
        q,
        rem,
    })
}

// ---------------------------------------------------------------------------
// verifier
// ---------------------------------------------------------------------------

/// `sum_i gamma^i (z_i - 2^k q_i - rem_i)` over GF(p^3), by Horner. The form of the linear claim.
/// It is `0` for every `gamma` when the relation holds, and `0` at a random `gamma` for a forged
/// column with probability at most `n / p^3`. The arithmetic of each term is `u128`.
pub fn lc_residual<C: ChallengeField>(gamma: C, z: &[u64], q: &[u64], rem: &[u64], k: u32) -> C {
    let fac = 1u128 << k;
    let p = P as u128;
    let mut acc = C::zero();
    for i in (0..z.len()).rev() {
        let t = (fac * (q[i] as u128) % p + rem[i] as u128) % p;
        let e = (z[i] as u128 + p - t) % p;
        acc = acc.mul_fast(gamma) + C::from_base(B::from(e as u64));
    }
    acc
}

type Key<'a> = &'a dyn Fn(u8) -> bool;

#[cfg(any(test, feature = "test-support"))]
fn signed(x: u64) -> i128 {
    if x > HALF { x as i128 - P as i128 } else { x as i128 }
}

#[cfg(any(test, feature = "test-support"))]
fn verify_core<C: ChallengeField>(
    applies: Key,
    clip: bool,
    stmt: u8,
    expected: &DescaleStatement,
    pr: &DescaleProof<C>,
) -> Result<(), Refusal> {
    let no = |name: &'static str, d: String| Err(refuse(SITE_VERIFIER, name, d));
    if !applies(stmt) {
        return no(NAME_DESCALE_BYTE, format!("byte {stmt:#04x}"));
    }
    if C::DEGREE != 3 {
        return no(NAME_DESCALE_FIELD, format!("degree {}", C::DEGREE));
    }
    // The auditor's own statement first (a wrong scale in the table is the auditor's fault).
    let k = match expected.shift() {
        Ok(k) => k,
        Err(n) => return no(n, format!("auditor statement {expected:?}")),
    };
    // The proof's declared statement against it, scale before the rest.
    if pr.stmt.f_w != expected.f_w {
        return no(NAME_DESCALE_SCALE, format!("proof f_w {}, table {}", pr.stmt.f_w, expected.f_w));
    }
    if pr.stmt.f_out != expected.f_out {
        return no(NAME_DESCALE_OUT_FRAC, format!("proof f_out {}, table {}", pr.stmt.f_out, expected.f_out));
    }
    if pr.stmt != *expected {
        return no(NAME_DESCALE_STMT, format!("proof {:?}, table {expected:?}", pr.stmt));
    }
    if pr.factor != 1u64 << k {
        return no(NAME_DESCALE_FACTOR, format!("factor {}, 2^{k}", pr.factor));
    }
    if !pr.block_shifts.is_empty() {
        return no(NAME_DESCALE_SHIFT_FIELD, format!("{} shift(s)", pr.block_shifts.len()));
    }
    let n = expected.n as usize;
    if pr.z.len() != n || pr.q.len() != n || pr.rem.len() != n {
        return no(NAME_DESCALE_LEN, format!("{}, {}, {} against n {n}", pr.z.len(), pr.q.len(), pr.rem.len()));
    }
    if pr.z.iter().chain(&pr.q).chain(&pr.rem).any(|&v| v >= P) {
        return no(NAME_DESCALE_NONCANON, "an element is >= p".to_string());
    }
    let d = [column_digest(b"z", &pr.salt, &pr.z), column_digest(b"q", &pr.salt, &pr.q), column_digest(b"rem", &pr.salt, &pr.rem)];
    if d != pr.digests {
        return no(NAME_DESCALE_COMMIT, "a column does not hash to its digest".to_string());
    }
    // The challenge from the fixed order, replayed from the digests.
    if gamma_in_order::<C>(stmt, expected, k, &pr.digests) != pr.gamma {
        return no(NAME_DESCALE_ORDER, "gamma differs from the replayed transcript".to_string());
    }
    let bound = q_bound(k) as i128;
    let fac = 1i128 << k;
    for i in 0..n {
        if pr.rem[i] as u128 >= 1u128 << k {
            return no(NAME_DESCALE_REM_RANGE, format!("rem[{i}] = {}", pr.rem[i]));
        }
        if clip && signed(pr.q[i]).abs() > bound {
            return no(NAME_DESCALE_Q_BOUND, format!("|q[{i}]| above B({k})"));
        }
        let lhs = (fac * signed(pr.q[i]) + pr.rem[i] as i128).rem_euclid(P as i128);
        if lhs != pr.z[i] as i128 {
            return no(NAME_DESCALE_RELATION, format!("element {i}"));
        }
    }
    if !lc_residual::<C>(pr.gamma, &pr.z, &pr.q, &pr.rem, k).is_zero() {
        return no(NAME_DESCALE_RELATION, "linear combination is not zero".to_string());
    }
    Ok(())
}

/// The verifier. `expected` is the auditor's statement for the site.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_descale<C: ChallengeField>(
    stmt: u8,
    expected: &DescaleStatement,
    proof: &DescaleProof<C>,
) -> Result<(), Refusal> {
    verify_core(&is_v6zk, true, stmt, expected, proof)
}

/// The reference prover with the operand frac read from the F-1 table (B2-5): the statement of
/// `layer` is `table.statement(layer, z.len())`, so no caller number reaches `f_act`.
#[cfg(any(test, feature = "test-support"))]
pub fn prove_descale_f1<C: ChallengeField>(
    stmt: u8,
    table: &FActTable,
    layer: u32,
    z: &[u64],
    salt: [u8; 32],
) -> Result<DescaleProof<C>, Refusal> {
    let ds = table.statement(layer, z.len() as u64)?;
    prove_descale(stmt, &ds, z, salt)
}

/// The verifier with the operand frac pinned to the F-1 table (B2-5): both the auditor's statement
/// and the statement that the proof declares must carry the table value, else
/// [`NAME_DESCALE_F_ACT`] (before the generic statement mismatch). A non-table `f_act` that is
/// self-consistent (the same in both statements) is refused here and accepted by
/// [`verify_descale`] alone: the control of the tests.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_descale_f1<C: ChallengeField>(
    stmt: u8,
    table: &FActTable,
    expected: &DescaleStatement,
    proof: &DescaleProof<C>,
) -> Result<(), Refusal> {
    check_f_act(stmt, table, expected)?;
    check_f_act(stmt, table, &proof.stmt)?;
    verify_descale(stmt, expected, proof)
}
