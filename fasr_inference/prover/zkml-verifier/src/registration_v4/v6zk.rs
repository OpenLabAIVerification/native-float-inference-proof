use std::fmt;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::expectation::registration::{peek_registration_version, REGISTRATION_MAGIC};
use crate::fasr_next::{base_version, is_v6zk, STMT_DEV, STMT_DEV_C1B, STMT_DEV_V6ZK, STMT_DEV_V7ZK, STMT_V4};
use crate::wire::{self, Reader};
use crate::Root;

// ---------------------------------------------------------------------------
// versions, constants of the statement version
// ---------------------------------------------------------------------------

/// Registration version of the port file (`ModelRegistration`).
pub const REG_VERSION_V1: u32 = 1;
/// Registration version of the fitted-frac version-4 file (E-16 R3-14 (b)).
pub const REG_VERSION_V2: u32 = 2;
/// Registration version of the version-6 file: "the next after 2" (E-25 (1)(f)
/// (vi)). The value is OWED to ST; this is the value of the DEV file only.
pub const REG_VERSION_V6ZK: u32 = 3;

/// `lp` of every version-6 registration (R-b6: Theorem G is stated at lp 19).
pub const LP_V6: u8 = 19;
/// Pad block split of version 6: `2^m` sub-blocks, `m = 3` (R-b6).
pub const M_SPLIT_V6: u32 = 3;
/// The registration is 1 ledger unit (`u_reg`, R-b6).
pub const U_REG: u64 = 1;
/// `t0 + 3` at version 4 and 6 (`192`, E-16 (5) (R-b)).
const T0_PLUS_3: u64 = 192;

/// `A' = 2^(lp - m)`: the size of 1 aligned pad sub-block.
pub const fn a_prime(lp: u32) -> u64 {
    1u64 << (lp - M_SPLIT_V6)
}

/// `Q_tot <= floor((A' - 1) / 192)` (Thm G-V1 whole-cube bound: `189 Q + 3 (Q - 1) + 4 <= A'`,
/// including the `+3` final joint evaluation term; `65,473 <= 65,536` with exact `63` slack at `lp = 19`).
pub const fn q_tot_max(lp: u32) -> u64 {
    a_prime(lp).saturating_sub(1) / T0_PLUS_3
}

/// `189 Q + 3 (Q - 1) + 4 <= A'`, the Thm G-V1 whole-cube inequality that `q_tot_max` solves
/// (overflow-free in `u128` for all `q_tot: u64`).
pub const fn q_tot_fits(q_tot: u64, lp: u32) -> bool {
    if q_tot == 0 {
        return false;
    }
    let lhs = 189u128 * (q_tot as u128) + 3u128 * ((q_tot - 1) as u128) + 4u128;
    lhs <= a_prime(lp) as u128
}

/// `lp` of the pad block of each registration oracle `[R_R, R_A, R_H, R_Z]` (P5_Y reads each root at
/// its OWN `lp`, never at 19 for all 4). The engine gives the real `R_R` (oracle 5) `2^19` pad
/// coefficients per row and every other registration oracle `ZK_PAD_COEFFS_E = 2^11`
/// (`c2p::pcs::pad_coeffs_e`; a reduction test pins this table to it). The toy `R_R` (oracle 10) has
/// only `2^11`: it is a test layout, it is read at `19` here and is sized for 1 unit only (P3-8).
pub const LP_REG_ROOTS: [u32; 4] = [LP_V6 as u32, 11, 11, 11];

pub fn reg14_header(rv: u8, lp: u8, n_max: u32) -> [u8; 14] {
    let mut b = [0u8; 14];
    b[..8].copy_from_slice(b"FASRRG14");
    b[8] = rv;
    b[9] = lp;
    b[10..].copy_from_slice(&n_max.to_le_bytes());
    b
}

/// 341 at lp 19: the most units (registration + openings) of 1 root.
pub const Q_TOT_MAX_V6: u64 = q_tot_max(LP_V6 as u32);
/// 340 at lp 19: the largest `N_max` a REG14 may carry (`Q_tot = N_max + u_reg`).
pub const N_MAX_V6: u32 = (Q_TOT_MAX_V6 - U_REG) as u32;

// ---------------------------------------------------------------------------
// refusal names (each owes a failing control in `tests/registration_v6zk_tests.rs`)
// ---------------------------------------------------------------------------

/// Record build at `0xF6` (spec 2.1; the name differs from `0xF4` and `0xF5`).
pub const NAME_DEV_V6ZK_NOT_OF_RECORD: &str = "statement version 0xF6 is DEV, not of record";
/// Record build at `0xF7` (Stage 2a Tier 2; the name differs from `0xF4`, `0xF5` and `0xF6`).
pub const NAME_DEV_V7ZK_NOT_OF_RECORD: &str = "statement version 0xF7 is DEV, not of record";
/// E-16 R3-14: a file that does not decode or breaks a rule of the layout.
pub const NAME_REG_MALFORMED: &str = "registration file malformed";
/// R-W1: a version-6 registration with no R-WRANGE proof.
pub const NAME_R_W1: &str = "registration without a weight range proof";
/// R-W2: a registration version that the statement byte does not admit.
pub const NAME_R_W2: &str = "registration version not allowed at statement version";
/// R-W3: a range proof that absorbed or opened another root than `R_R`.
pub const NAME_R_W3: &str = "weight range proof over another root";
/// E-25 (1)(f) (iii): a range proof over `R_R` that fails.
pub const NAME_WEIGHT_RANGE: &str = "registered weight outside the format range of its kind";
/// Fail-closed default: no R-WRANGE verifier is built (Z3A-2).
pub const NAME_RANGE_VERIFIER_NOT_BUILT: &str = "weight range proof verifier not built";
/// E-16 (8): `rv` outside `[2, 255]`.
pub const NAME_RV_RANGE: &str = "registration value outside [2, 255]";
/// E-16 (8) with R-b6: `N_max` outside `[1, 340]` at lp 19.
pub const NAME_PAD_BUDGET: &str = "registered pad budget outside the lemma";
/// R-b6: an `lp` other than 19 at version 6.
pub const NAME_LP_NOT_19: &str = "registered pad exponent not 19";
/// CC-03: a 2nd registration unit under 1 `R_R` (and so 1 model key).
pub const NAME_REG_TWICE: &str = "registration opened twice under one model key";
/// CC-05: the high-water file must read exactly `u_reg = 1` after registration.
pub const NAME_HW_NOT_ONE: &str = "registered model high-water file not 1 at registration";
/// E-16 R3-3 (c): no high-water file for the root.
pub const NAME_HW_MISSING: &str = "registered model high-water file missing";
/// E-16 R3-3 (c): the high-water file is not 8 bytes.
pub const NAME_HW_UNREADABLE: &str = "registered model high-water file unreadable";
/// E-16 R3-3 (c1): the ledger is shorter than the high-water count.
pub const NAME_LEDGER_WENT_BACK: &str = "registered model ledger went back";

pub const NAME_BUDGET_EXHAUSTED: &str = "registered model opening budget exhausted";
/// E-16 (8): a relative ledger directory.
pub const NAME_LEDGER_NOT_ABSOLUTE: &str = "registered model ledger path not absolute";
/// P2-5: the `REG14` record of the root is missing beside its `.hw` file.
pub const NAME_REG14_MISSING: &str = "registered model REG14 record missing";
/// P2-5: the `REG14` record is not 14 B, has a bad magic or a value outside the lemma,
/// or differs from the record of the accepted file.
pub const NAME_REG14_UNREADABLE: &str = "registered model REG14 record unreadable";
/// Z3A-2: the range proof is sound so far but the C2' joint opening is not built (production).
pub const NAME_JOINT_OPENING_NOT_BUILT: &str = "weight range joint opening not built";
/// Z3A-2: a commitment kind of the proof header that this verifier does not read.
pub const NAME_PCS_KIND: &str = "weight range proof commitment kind not allowed";
/// MN-03: the partial output file could not be overwritten with zeros and removed.
pub const NAME_SCRUB_FAILED: &str = "registration output scrub failed";
/// R-201 (CC-29, route B): a registration claim that reads a pad slot with a non-pad weight.
pub const NAME_REG_PAD_SLOT: &str = "registration claim on the pad slot";
/// Z2a: the C2' joint opening of the range or the norm argument was refused (a tampered byte, a
/// swapped root, a claim the committed vectors do not hold).
pub const NAME_C2P_OPENING: &str = "registration C2' joint opening refused";

pub const NAME_RZ_MISMATCH: &str = "registered R_Z record differs from the accepted registration";
/// RA13 (CC-66): an id at or above the tokenizer vocabulary `n_vocab_tok`.
pub const NAME_RQ6_ID_OVER_VOCAB: &str = "RQ6 id at or above the tokenizer vocabulary";
/// RA17 (CC-66): an `SB14` tokenizer digest that the table does not hold.
pub const NAME_RQ6_VOCAB: &str = "RQ6 tokenizer digest not in the tokenizer table";
/// RA14 (CC-66): a registered shape whose vocabulary variables are not the real vocabulary's.
pub const NAME_V6_ARGMAX_RANGE: &str = "version-6 argmax range not the registered real vocabulary";

/// A refusal with its stable name (the KAT string), its site and a detail line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub name: &'static str,
    pub site: &'static str,
    pub detail: String,
}

impl Refusal {
    fn new(name: &'static str, site: &'static str, detail: impl Into<String>) -> Self {
        Refusal { name, site, detail: detail.into() }
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "REFUSED {} (site {})", self.name, self.site)?;
        if !self.detail.is_empty() {
            write!(f, ": {}", self.detail)?;
        }
        Ok(())
    }
}

fn malformed(detail: impl Into<String>) -> Refusal {
    Refusal::new(NAME_REG_MALFORMED, "Registration", detail)
}

// ---------------------------------------------------------------------------
// CC-66: the vocabulary `n_vocab_tok = 128,256` and the SB14 tokenizer digest table
// ---------------------------------------------------------------------------

/// `n_vocab_tok`: the vocabulary of the tokenizer of record (Llama 3.2). It is a constant of
/// the table row below, never read from a manifest, a file or an environment value.
pub const N_VOCAB_TOK: u64 = 128_256;
/// `ARGMAX_VOCAB_V6` (N-B7): the argmax range at version 6 is the real columns.
pub const ARGMAX_VOCAB_V6: u64 = N_VOCAB_TOK;
/// The padded vocabulary of the model of record is `2^17 = 131,072` columns.
pub const N_VOCAB_VARS_V6: usize = 17;

const fn hex_nibble(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("hex digit"),
    }
}

const fn digest_of_hex(s: &str) -> [u8; 32] {
    let b = s.as_bytes();
    assert!(b.len() == 64);
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = (hex_nibble(b[2 * i]) << 4) | hex_nibble(b[2 * i + 1]);
        i += 1;
    }
    out
}

pub const TOKENIZER_DIGEST_OF_RECORD: Root =
    digest_of_hex("6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b");

/// The tokenizer table: 1 row at version 6 (`QY3`, the general table of a 2nd model, is later).
pub const TOKENIZER_TABLE: [(Root, u64); 1] = [(TOKENIZER_DIGEST_OF_RECORD, N_VOCAB_TOK)];

/// `n_vocab_tok` of the row of `digest`, `None` if the table has no such row.
pub fn n_vocab_tok_of(digest: &Root) -> Option<u64> {
    n_vocab_tok_in(&TOKENIZER_TABLE, digest)
}

/// [`n_vocab_tok_of`] over an explicit table (the removal control passes a table that answers any digest).
#[doc(hidden)]
pub fn n_vocab_tok_in(table: &[(Root, u64)], digest: &Root) -> Option<u64> {
    table.iter().find(|(d, _)| d == digest).map(|(_, v)| *v)
}

fn vocab_refusal(name: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal::new(name, "Statement", detail)
}

pub fn vocab_screen(digest: &Root, ids: &[u64]) -> Result<u64, Refusal> {
    vocab_screen_in(&TOKENIZER_TABLE, digest, ids)
}

/// [`vocab_screen`] over an explicit table (a control seam; production calls [`vocab_screen`]).
#[doc(hidden)]
pub fn vocab_screen_in(table: &[(Root, u64)], digest: &Root, ids: &[u64]) -> Result<u64, Refusal> {
    let Some(v) = n_vocab_tok_in(table, digest) else {
        return Err(vocab_refusal(NAME_RQ6_VOCAB, "the SB14 tokenizer digest is not a row of the tokenizer table"));
    };
    if let Some(bad) = ids.iter().find(|&&t| t >= v) {
        return Err(vocab_refusal(NAME_RQ6_ID_OVER_VOCAB, format!("id {bad} >= n_vocab_tok {v}")));
    }
    Ok(v)
}

/// **RA14 on the registered shape** (CC-66): a registration whose vocabulary variables are not
/// [`N_VOCAB_VARS_V6`] is refused by name. The `n_vocab_vars` of a file never sets `n_vocab_tok`; it
/// only has to hold it: `2^(n - 1) < 128,256 <= 2^n` holds for `n = 17` only.
pub fn check_vocab_shape(n_vocab_vars: usize) -> Result<(), Refusal> {
    let fits = n_vocab_vars < 64 && (1u64 << n_vocab_vars) >= N_VOCAB_TOK && (1u64 << (n_vocab_vars - 1)) < N_VOCAB_TOK;
    if n_vocab_vars != N_VOCAB_VARS_V6 || !fits {
        return Err(Refusal::new(
            NAME_V6_ARGMAX_RANGE,
            "Registration",
            format!("n_vocab_vars {n_vocab_vars}, the registered vocabulary {N_VOCAB_TOK} needs {N_VOCAB_VARS_V6}"),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// the file
// ---------------------------------------------------------------------------

/// The model dims without `S` (E-16 R3-14 (c)): 1 registration serves every `S`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ShapeV6 {
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub n_vocab_vars: usize,
}

/// The RoPE values without `S` (E-16 R3-14 (e)).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RopeV6 {
    pub n_dim_vars: usize,
    pub q_base: usize,
    pub theta_base: f64,
    pub llama3_scaling: Option<(f64, f64, f64, usize)>,
    pub table_format: u8,
}

/// The R-WRANGE proof of the file: the root it absorbed first, and its bytes.
/// The argument is Z3A-2; this container only fixes where it sits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RangeProofV6 {
    /// The 32 B that the argument absorbed before its 1st challenge (R-W3).
    pub absorbed_root: Root,
    pub body: Vec<u8>,
}

/// **The version-6 registration file.** Layout: E-16 R3-14 (a) magic, (b)
/// version, (c) shape, (d) `L`, (e) rope, (h) `R_R`, (i) `rv, lp, N_max`; then
/// the R-WRANGE proof as `put_opt`. No frac field ((f) and (g) are gone), no
/// `log_n`, no `log_m` (derived by the reader from the layout of `L`).
#[derive(Clone, Debug, PartialEq)]
pub struct RegistrationV6 {
    pub shape: ShapeV6,
    pub n_layers: u32,
    pub rope: RopeV6,
    pub r_r: Root,
    pub rv: u8,
    pub lp: u8,
    pub n_max: u32,
    pub range_proof: Option<RangeProofV6>,
}

/// Largest layer count (`C2P_MAIN(l)` has 8 layer bits).
const MAX_LAYERS: u32 = 256;

impl RegistrationV6 {
    /// Canonical bytes: what the owner signs.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(REGISTRATION_MAGIC);
        wire::put_u32(&mut w, REG_VERSION_V6ZK);
        for v in [
            self.shape.n_model_vars,
            self.shape.n_ff_vars,
            self.shape.n_dim_vars,
            self.shape.n_q_heads,
            self.shape.n_kv_heads,
            self.shape.n_vocab_vars,
        ] {
            wire::put_usize(&mut w, v);
        }
        wire::put_u32(&mut w, self.n_layers);
        wire::put_usize(&mut w, self.rope.n_dim_vars);
        wire::put_usize(&mut w, self.rope.q_base);
        wire::put_f64(&mut w, self.rope.theta_base);
        wire::put_opt(&mut w, &self.rope.llama3_scaling, |w, (a, b, c, d)| {
            wire::put_f64(w, *a);
            wire::put_f64(w, *b);
            wire::put_f64(w, *c);
            wire::put_usize(w, *d);
        });
        wire::put_u8(&mut w, self.rope.table_format);
        wire::put_arr32(&mut w, &self.r_r);
        wire::put_u8(&mut w, self.rv);
        wire::put_u8(&mut w, self.lp);
        wire::put_u32(&mut w, self.n_max);
        wire::put_opt(&mut w, &self.range_proof, |w, p| {
            wire::put_arr32(w, &p.absorbed_root);
            wire::put_bytes(w, &p.body);
        });
        w
    }

    /// The version-6 decoder. TOTAL, reads only through [`Reader`], and refuses
    /// every other registration version. The admit door picks it from the
    /// statement byte, never from the file.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, Refusal> {
        let bad = |e: wire::WireError| malformed(format!("{e:?}"));
        let mut r = Reader::new(buf);
        if r.take(8).map_err(bad)? != &REGISTRATION_MAGIC[..] {
            return Err(malformed("magic"));
        }
        let v = r.u32().map_err(bad)?;
        if v != REG_VERSION_V6ZK {
            return Err(malformed(format!("registration version {v}, the version-6 decoder reads {REG_VERSION_V6ZK}")));
        }
        let shape = ShapeV6 {
            n_model_vars: r.usize().map_err(bad)?,
            n_ff_vars: r.usize().map_err(bad)?,
            n_dim_vars: r.usize().map_err(bad)?,
            n_q_heads: r.usize().map_err(bad)?,
            n_kv_heads: r.usize().map_err(bad)?,
            n_vocab_vars: r.usize().map_err(bad)?,
        };
        let n_layers = r.u32().map_err(bad)?;
        let rope = RopeV6 {
            n_dim_vars: r.usize().map_err(bad)?,
            q_base: r.usize().map_err(bad)?,
            theta_base: r.f64().map_err(bad)?,
            llama3_scaling: r
                .opt(|r| Ok((r.f64()?, r.f64()?, r.f64()?, r.usize()?)))
                .map_err(bad)?,
            table_format: r.u8().map_err(bad)?,
        };
        let r_r = r.arr32().map_err(bad)?;
        let (rv, lp, n_max) = (r.u8().map_err(bad)?, r.u8().map_err(bad)?, r.u32().map_err(bad)?);
        let range_proof = r
            .opt(|r| Ok(RangeProofV6 { absorbed_root: r.arr32()?, body: r.bytes()? }))
            .map_err(bad)?;
        r.finish().map_err(bad)?;
        if n_layers == 0 || n_layers > MAX_LAYERS {
            return Err(malformed(format!("layer count {n_layers} outside [1, {MAX_LAYERS}]")));
        }
        if r_r == [0u8; 32] {
            return Err(malformed("R_R is 32 zero bytes"));
        }
        Ok(RegistrationV6 { shape, n_layers, rope, r_r, rv, lp, n_max, range_proof })
    }
}

// ---------------------------------------------------------------------------
// the admit door (R-W2) and the accepted type
// ---------------------------------------------------------------------------

/// The verifier of the R-WRANGE proof of a registration (Z3A-2 provides it).
pub trait RangeVerifier {
    /// Called by [`admit`] with the decoded registration before the range proof is
    /// read: does the declared shape fit the oracle that this verifier checks?
    /// The default accepts (a test verifier has no layout).
    fn check_shape(&self, _reg: &RegistrationV6) -> Result<(), Refusal> {
        Ok(())
    }
    /// `Ok` only if `proof` is an accepted range argument over `r_r`: it absorbs
    /// `r_r` before its 1st challenge and opens only the oracle under `r_r`.
    fn verify(&self, r_r: &Root, proof: &RangeProofV6) -> Result<(), Refusal>;
    /// [`Self::verify`] with the whole registration: the real verifier reads the registered `rv`
    /// and `N_max` (the `R_R` leaf domain, the pad budget P5_Y) and returns the roots it read
    /// (`R_A`, `R_H`, `R_Z`) for the expectation record. The default has no such roots.
    fn verify_reg(&self, reg: &RegistrationV6, proof: &RangeProofV6) -> Result<Option<RegRoots>, Refusal> {
        self.verify(&reg.r_r, proof).map(|_| None)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegRoots {
    pub r_a: Root,
    pub r_h: Root,
    /// `None` for a DEV phase-1 file with no norm argument.
    pub r_z: Option<Root>,
}

/// The default: refuses every proof. A build with no R-WRANGE admits no file.
#[derive(Clone, Copy, Debug, Default)]
pub struct FailClosedRangeVerifier;

impl RangeVerifier for FailClosedRangeVerifier {
    fn verify(&self, _r_r: &Root, _proof: &RangeProofV6) -> Result<(), Refusal> {
        Err(Refusal::new(
            NAME_RANGE_VERIFIER_NOT_BUILT,
            "Registration",
            "R-WRANGE is Z3A-2; no registration is admitted before it is built",
        ))
    }
}

/// A registration that [`admit`] accepted. **No public constructor**: `MR14` and
/// `REG14` bytes come from this type only, so a refused file writes no `MR14`
/// (E-25 (1)(f) (vi) order rule; plan 5.1 trap (c)).
#[derive(Clone, Debug, PartialEq)]
pub struct Accepted {
    reg: RegistrationV6,
    roots: Option<RegRoots>,
}

/// Magic of the `RT14` record (`R_A`, `R_H`, `R_Z` of an accepted registration at `0xF6`).
pub const RT14_MAGIC: &[u8; 8] = b"FASRRT14";

/// Refusal name of a malformed `.mr14` file (length other than 53, 67 or 171 B, or bad REG14/RT14 tail).
pub const NAME_REG_MR14_FILE: &str =
    "MR14 file is not 53, 67 or 171 B, or its REG14/RT14 tail is malformed";

/// Refusal name of a registered `0xF6` expectation file that carries no `MR14` binding
/// (YELLOW-2c: an unbound expectation is no registered pin).
pub const NAME_F6_EXPECT_UNBOUND: &str =
    "0xF6 expectation carries no registered MR14 binding";

/// Refusal name of a registered `0xF6` expectation whose `MR14` binding differs from the
/// `--registered-mr14` file (a different registration, or a tampered `.mr14` or `.zkexp`).
pub const NAME_F6_EXPECT_MR14_MISMATCH: &str =
    "0xF6 expectation MR14 binding differs from the registered MR14 file";

/// The `0xF6` screen of `zkml_verify_file`: the expectation's `MR14` binding must be present
/// and byte-equal to the first 53 B of the `--registered-mr14` file. Pure, before any decode.
pub fn check_expect_binding(bound: Option<&[u8; 53]>, file_mr14: &[u8; 53]) -> Result<(), &'static str> {
    match bound {
        None => Err(NAME_F6_EXPECT_UNBOUND),
        Some(b) if b != file_mr14 => Err(NAME_F6_EXPECT_MR14_MISMATCH),
        Some(_) => Ok(()),
    }
}

/// Parsed `.mr14` file: 53 B `MR14`, optional 14 B `REG14`, optional 104 B `RT14`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mr14File {
    pub mr14: [u8; 53],
    pub reg14: Option<[u8; 14]>,
    pub rt14: Option<[u8; 104]>,
}

/// Parse a `.mr14` file (`53` B bare `MR14`, `67` B `MR14 ++ REG14`, or `171` B `MR14 ++ REG14 ++ RT14`).
/// Refuses all other lengths, a `REG14` magic other than `"FASRRG14"`, a `REG14` `rv` other than
/// the `MR14` `rv` byte (`mr14[9]`), out-of-lemma `REG14` fields, or a malformed `RT14` tail
/// (magic other than `"FASRRT14"` or any all-zero root), with [`NAME_REG_MR14_FILE`].
pub fn parse_mr14_file(b: &[u8]) -> Result<Mr14File, &'static str> {
    if !matches!(b.len(), 53 | 67 | 171) {
        return Err(NAME_REG_MR14_FILE);
    }
    let mut mr14 = [0u8; 53];
    mr14.copy_from_slice(&b[..53]);
    let reg14 = if b.len() >= 67 {
        let mut r = [0u8; 14];
        r.copy_from_slice(&b[53..67]);
        if &r[..8] != b"FASRRG14" {
            return Err(NAME_REG_MR14_FILE);
        }
        let rv = r[8];
        let lp = r[9];
        let n_max = u32::from_le_bytes([r[10], r[11], r[12], r[13]]);
        if rv < 2 || rv != mr14[9] || lp != LP_V6 || n_max == 0 || u64::from(n_max) + U_REG > Q_TOT_MAX_V6 {
            return Err(NAME_REG_MR14_FILE);
        }
        Some(r)
    } else {
        None
    };
    let rt14 = if b.len() == 171 {
        let mut t = [0u8; 104];
        t.copy_from_slice(&b[67..171]);
        if &t[..8] != RT14_MAGIC
            || t[8..40] == [0u8; 32]
            || t[40..72] == [0u8; 32]
            || t[72..104] == [0u8; 32]
        {
            return Err(NAME_REG_MR14_FILE);
        }
        Some(t)
    } else {
        None
    };
    Ok(Mr14File { mr14, reg14, rt14 })
}

/// `tree_domain` base of oracle 5 (`DOMAIN_MODEL`, 11.4 (d)).
const DOMAIN_MODEL: u32 = 0xC200_0005;

impl Accepted {
    pub fn registration(&self) -> &RegistrationV6 {
        &self.reg
    }

    /// The 53 B `MR14` record of E-16 (2): `"FASRMR14" ++ u32 (0xC2000005 OR rv << 8)
    /// ++ R_R ++ u32 log_n ++ u32 log_m ++ u8 7`. `(log_n, log_m)` are the layout
    /// of the model oracle for the file's `L`, derived by the caller, never read
    /// from the file.
    pub fn mr14_bytes(&self, log_n: u32, log_m: u32) -> [u8; 53] {
        let mut b = Vec::with_capacity(53);
        b.extend_from_slice(b"FASRMR14");
        b.extend_from_slice(&(DOMAIN_MODEL | (u32::from(self.reg.rv) << 8)).to_le_bytes());
        b.extend_from_slice(&self.reg.r_r);
        b.extend_from_slice(&log_n.to_le_bytes());
        b.extend_from_slice(&log_m.to_le_bytes());
        b.push(7);
        b.try_into().expect("53 bytes")
    }

    /// The roots `[R_A, R_H, R_Z]` the accepted body read, `None` for a verifier that returns none.
    pub fn roots(&self) -> Option<&RegRoots> {
        self.roots.as_ref()
    }

    pub fn rt14_bytes(&self) -> Option<[u8; 104]> {
        let r = self.roots?;
        let z = r.r_z?;
        let mut b = Vec::with_capacity(104);
        b.extend_from_slice(RT14_MAGIC);
        b.extend_from_slice(&r.r_a);
        b.extend_from_slice(&r.r_h);
        b.extend_from_slice(&z);
        b.try_into().ok()
    }

    pub fn check_rt14(&self, rt14: &[u8]) -> Result<(), Refusal> {
        let want = self.rt14_bytes().ok_or_else(|| {
            Refusal::new(NAME_RZ_MISMATCH, "Registration", "the accepted body read no R_Z (no RT14 record exists)")
        })?;
        if rt14 != &want[..] {
            let at = rt14.iter().zip(want.iter()).position(|(a, b)| a != b);
            return Err(Refusal::new(
                NAME_RZ_MISMATCH,
                "Registration",
                format!("RT14 record of {} B differs from the accepted file (first difference at byte {at:?})", rt14.len()),
            ));
        }
        Ok(())
    }

    pub fn mr14_file_bytes(&self, log_n: u32, log_m: u32) -> Vec<u8> {
        let mut out = self.mr14_bytes(log_n, log_m).to_vec();
        out.extend_from_slice(&self.reg14_bytes());
        if let Some(rt) = self.rt14_bytes() {
            out.extend_from_slice(&rt);
        }
        out
    }

    /// The 14 B `REG14` record: `"FASRRG14" ++ u8 rv ++ u8 lp ++ u32 N_max`.
    pub fn reg14_bytes(&self) -> [u8; 14] {
        reg14_header(self.reg.rv, self.reg.lp, self.reg.n_max)
    }
}

/// **The 2 exact arms of the expectation writer (`zkml_expect_from_model.rs`, spec 2.2).** The
/// unchanged version-4 block (`SB14` record, design, pins) runs at the 3 bytes `0x04`, `0xF4`, `0xF5`;
/// the registration block (`MR14`, `REG14`, `RT14`, the C2' opening of `[R_R, R_A, R_H, R_Z]`) runs at
/// `0xF6` only. Every other byte takes neither arm. Keyed on the exact byte: `base_version` collapses
/// all 4 DEV bytes to version 4 and must not key this choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpectArm {
    V4Pins,
    V6Registration,
    Other,
}

pub fn expect_arm(stmt: u8) -> ExpectArm {
    match stmt {
        STMT_V4 | STMT_DEV | STMT_DEV_C1B => ExpectArm::V4Pins,
        STMT_DEV_V6ZK | STMT_DEV_V7ZK => ExpectArm::V6Registration,
        _ => ExpectArm::Other,
    }
}

/// TEST ONLY (`BASEVER_376_MUTANT_WRITES`): the old key of `zkml_expect_from_model.rs:376`
/// (`base_version(stmt) == 4`) as it behaves once `base_version` also collapses `0xF6` (the S0b-Z
/// byte core does that): it takes the version-4 arm at `0xF6` and so writes a version-4 block for a
/// version-6 byte. Today `base_version(0xF6)` is `0xF6`; the mutant adds the collapse on purpose.
#[doc(hidden)]
pub fn expect_arm_by_base_version(stmt: u8) -> ExpectArm {
    if base_version(stmt) == STMT_V4 || is_v6zk(stmt) {
        ExpectArm::V4Pins
    } else {
        ExpectArm::Other
    }
}

/// `Some(name)` when a RECORD build meets a DEV byte (`0xF4`, `0xF5`, `0xF6`, `0xF7`).
/// `dev_build` is a parameter so a sweep can run both builds in 1 binary.
pub fn dev_refusal_for(stmt: u8, dev_build: bool) -> Option<&'static str> {
    if dev_build {
        return None;
    }
    match stmt {
        STMT_DEV => Some("statement version 0xF4 is DEV, not of record"),
        STMT_DEV_C1B => Some("statement version 0xF5 is DEV, not of record"),
        STMT_DEV_V6ZK => Some(NAME_DEV_V6ZK_NOT_OF_RECORD),
        STMT_DEV_V7ZK => Some(NAME_DEV_V7ZK_NOT_OF_RECORD),
        _ => None,
    }
}

/// **R-W2 admit door**, keyed on the EXACT byte `0xF6` and a DEV build.
///
/// Order: (1) record build at a DEV byte: the DEV-not-of-record name; (2) any
/// byte but `0xF6`: R-W2 (a version-6 file at `0x04`, `0xF4`, `0xF5`, `0x06`);
/// (3) at `0xF6` a version-1 or version-2 file: R-W2 (the reverse trap `P1-V1`);
/// (4) decode with the version-6 decoder; (5) `rv`; (6) `lp`; (7) `N_max`;
/// (8) R-W1; (9) R-W3; (10) RA14 vocabulary variables (CC-66), the shape check, (11) the R-WRANGE verifier. A refusal at any step has no
/// side effect: nothing is written and no budget is charged.
pub fn admit(stmt: u8, dev_build: bool, buf: &[u8], verifier: &dyn RangeVerifier) -> Result<Accepted, Refusal> {
    admit_keyed(stmt, dev_build, buf, verifier, &is_v6zk)
}

/// [`admit`] with the byte predicate as a parameter. It exists as the mutation
/// seam of `T-MX94-1`: a control passes a `base_version`-keyed predicate and the
/// sweep must catch it. Production code calls [`admit`] only.
#[doc(hidden)]
pub fn admit_keyed(
    stmt: u8,
    dev_build: bool,
    buf: &[u8],
    verifier: &dyn RangeVerifier,
    byte_ok: &dyn Fn(u8) -> bool,
) -> Result<Accepted, Refusal> {
    if let Some(name) = dev_refusal_for(stmt, dev_build) {
        return Err(Refusal::new(name, "Statement", format!("byte {stmt:#04x}")));
    }
    if !byte_ok(stmt) {
        return Err(r_w2(stmt, "a version-6 registration is admitted at the DEV bytes 0xF6/0xF7 only"));
    }
    match peek_registration_version(buf) {
        Ok(REG_VERSION_V6ZK) => {}
        Ok(v @ (REG_VERSION_V1 | REG_VERSION_V2)) => {
            return Err(r_w2(stmt, &format!("registration version {v} is a fitted-frac file with no range proof")));
        }
        Ok(v) => return Err(malformed(format!("registration version {v}"))),
        Err(e) => return Err(malformed(format!("{e:?}"))),
    }
    let reg = RegistrationV6::from_bytes(buf)?;
    if reg.rv < 2 {
        return Err(Refusal::new(NAME_RV_RANGE, "Registration", format!("rv {}", reg.rv)));
    }
    if reg.lp != LP_V6 {
        return Err(Refusal::new(NAME_LP_NOT_19, "Registration", format!("lp {}", reg.lp)));
    }
    if reg.n_max == 0 || u64::from(reg.n_max) + U_REG > Q_TOT_MAX_V6 {
        return Err(Refusal::new(
            NAME_PAD_BUDGET,
            "Registration",
            format!("N_max {} outside [1, {N_MAX_V6}] at lp {LP_V6}", reg.n_max),
        ));
    }
    let Some(proof) = reg.range_proof.as_ref().filter(|p| !p.body.is_empty()) else {
        return Err(Refusal::new(NAME_R_W1, "Registration", "field absent, tag None or 0 bytes"));
    };
    if proof.absorbed_root != reg.r_r {
        return Err(Refusal::new(NAME_R_W3, "Registration", "the range proof absorbed another root than R_R"));
    }
    check_vocab_shape(reg.shape.n_vocab_vars)?;
    verifier.check_shape(&reg)?;
    let roots = verifier.verify_reg(&reg, proof)?;
    Ok(Accepted { reg, roots })
}

fn r_w2(stmt: u8, why: &str) -> Refusal {
    Refusal::new(NAME_R_W2, "Registration", format!("statement byte {stmt:#04x}: {why}"))
}

/// What the expectation tool does with a registration file at statement byte `stmt`.
#[derive(Debug, PartialEq)]
pub enum Mr14Route {
    /// `0x04`, `0xF4`, `0xF5` and every other byte: the version-1 path runs as
    /// before, byte for byte. Nothing of version 6 is admitted here.
    Legacy,
    /// `0xF6`: the only route that may write `MR14`, from this accepted file.
    V6Accepted(Accepted),
}

/// **The `P1-V1` gate.** Keyed on the exact byte, never on `base_version`.
/// `0xF6` goes to [`admit`] only. Every other byte refuses a version-6 file by
/// R-W2 and leaves a version-1 file to the old path.
pub fn mr14_route(
    stmt: u8,
    dev_build: bool,
    reg_bytes: &[u8],
    verifier: &dyn RangeVerifier,
) -> Result<Mr14Route, Refusal> {
    if is_v6zk(stmt) {
        return admit(stmt, dev_build, reg_bytes, verifier).map(Mr14Route::V6Accepted);
    }
    match peek_registration_version(reg_bytes) {
        Ok(REG_VERSION_V6ZK) => Err(r_w2(stmt, "a version-6 file is admitted at the DEV bytes 0xF6/0xF7 only")),
        _ => Ok(Mr14Route::Legacy),
    }
}

/// The owner arm (`--register`) writes a version-1 fitted-frac file. At `0xF6`
/// that file is a downgrade, so the writer refuses by R-W2 (reverse `P1-V1`).
pub fn owner_writer_gate(stmt: u8) -> Result<(), Refusal> {
    if is_v6zk(stmt) {
        return Err(r_w2(stmt, "the version-1 owner writer makes a fitted-frac file with no range proof"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// the registration unit and the opening budget (CC-03, CC-05, ST-08, FP-R32)
// ---------------------------------------------------------------------------

/// The 2 directories of E-16 R3-3 (c): the high-water file of a root sits in the
/// key directory, the ledger in the ledger directory. Both files are named by
/// `R_R` in hex, so the budget follows the root and not the directory path.
#[derive(Clone, Debug)]
pub struct ModelDirs {
    pub hw_dir: PathBuf,
    pub ledger_dir: PathBuf,
}

fn hex32(r: &Root) -> String {
    r.iter().map(|b| format!("{b:02x}")).collect()
}

impl ModelDirs {
    pub fn hw_path(&self, r_r: &Root) -> PathBuf {
        self.hw_dir.join(format!("{}.hw", hex32(r_r)))
    }
    pub fn ledger_path(&self, r_r: &Root) -> PathBuf {
        self.ledger_dir.join(hex32(r_r))
    }
    /// The 14 B `REG14` record of the root, beside its `.hw` file (P2-5). The opening
    /// budget `N_max` is read from here and from no caller argument.
    pub fn reg14_path(&self, r_r: &Root) -> PathBuf {
        self.hw_dir.join(format!("{}.reg14", hex32(r_r)))
    }
    fn check_absolute(&self) -> Result<(), Refusal> {
        if !self.ledger_dir.is_absolute() {
            return Err(Refusal::new(
                NAME_LEDGER_NOT_ABSOLUTE,
                "Ledger",
                format!("{:?}", self.ledger_dir),
            ));
        }
        Ok(())
    }
}

fn io_refusal(name: &'static str, e: std::io::Error) -> Refusal {
    Refusal::new(name, "Ledger", e.to_string())
}

fn read_hw(path: &Path) -> Result<u64, Refusal> {
    let mut f = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(Refusal::new(NAME_HW_MISSING, "Ledger", format!("{path:?}")));
        }
        Err(e) => return Err(io_refusal(NAME_HW_UNREADABLE, e)),
    };
    let mut b = Vec::new();
    f.read_to_end(&mut b).map_err(|e| io_refusal(NAME_HW_UNREADABLE, e))?;
    let a: [u8; 8] = b
        .as_slice()
        .try_into()
        .map_err(|_| Refusal::new(NAME_HW_UNREADABLE, "Ledger", format!("{} bytes, want 8", b.len())))?;
    Ok(u64::from_le_bytes(a))
}

fn ledger_len(path: &Path) -> Result<u64, Refusal> {
    match std::fs::metadata(path) {
        Ok(m) => Ok(m.len()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(io_refusal(NAME_HW_UNREADABLE, e)),
    }
}

/// Read and check the `REG14` record of `R_R` (P2-5). Returns `(rv, lp, N_max)`.
/// A missing file, a wrong length or magic, `rv < 2`, `lp != 19` or `N_max`
/// outside `[1, 340]` refuses; nothing is trusted from the caller.
fn read_reg14(path: &Path) -> Result<(u8, u8, u32), Refusal> {
    let b = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(Refusal::new(NAME_REG14_MISSING, "Ledger", format!("{path:?}")));
        }
        Err(e) => return Err(io_refusal(NAME_REG14_UNREADABLE, e)),
    };
    let bad = |why: String| Refusal::new(NAME_REG14_UNREADABLE, "Ledger", why);
    let a: [u8; 14] = b.as_slice().try_into().map_err(|_| bad(format!("{} bytes, want 14", b.len())))?;
    if &a[..8] != b"FASRRG14" {
        return Err(bad("magic".into()));
    }
    let (rv, lp, n_max) = (a[8], a[9], u32::from_le_bytes([a[10], a[11], a[12], a[13]]));
    if rv < 2 || lp != LP_V6 || n_max == 0 || u64::from(n_max) + U_REG > Q_TOT_MAX_V6 {
        return Err(bad(format!("rv {rv}, lp {lp}, N_max {n_max} outside the lemma")));
    }
    Ok((rv, lp, n_max))
}

/// Read-only snapshot of a registered model's ledger state (no writes or mutations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LedgerStatus {
    pub hw: u64,
    pub ledger_len: u64,
    pub rv: u8,
    pub lp: u8,
    pub n_max: u32,
}

/// Read the `.hw`, ledger length and `.reg14` of `r_r` without modifying any file.
pub fn ledger_status(dirs: &ModelDirs, r_r: &Root) -> Result<LedgerStatus, Refusal> {
    dirs.check_absolute()?;
    let hw = read_hw(&dirs.hw_path(r_r))?;
    let len = ledger_len(&dirs.ledger_path(r_r))?;
    let (rv, lp, n_max) = read_reg14(&dirs.reg14_path(r_r))?;
    Ok(LedgerStatus { hw, ledger_len: len, rv, lp, n_max })
}

fn sync_dir(d: &Path) {
    if let Ok(f) = std::fs::File::open(d) {
        let _ = f.sync_all();
    }
}

/// **Charge the registration unit** of an accepted file: `.hw = u_reg = 1` and a
/// ledger of length 1, both keyed by `R_R`.
///
/// CC-03: a 2nd registration of 1 `R_R` (either file present) is refused by
/// [`NAME_REG_TWICE`]. CC-05: the `.hw` file is read back and must be exactly 1,
/// else both files are removed and [`NAME_HW_NOT_ONE`] refuses. Files are made
/// with `create_new`, so 2 racing tools cannot both succeed.
pub fn charge_registration_unit(dirs: &ModelDirs, acc: &Accepted) -> Result<(), Refusal> {
    dirs.check_absolute()?;
    let r_r = &acc.reg.r_r;
    let (hw, led, rg) = (dirs.hw_path(r_r), dirs.ledger_path(r_r), dirs.reg14_path(r_r));
    if hw.exists() || rg.exists() || ledger_len(&led)? > 0 {
        return Err(Refusal::new(NAME_REG_TWICE, "Ledger", format!("R_R {}", &hex32(r_r)[..12])));
    }
    std::fs::create_dir_all(&dirs.hw_dir).map_err(|e| io_refusal(NAME_HW_UNREADABLE, e))?;
    std::fs::create_dir_all(&dirs.ledger_dir).map_err(|e| io_refusal(NAME_HW_UNREADABLE, e))?;
    let undo = |rg: &Path, hw: &Path, led: &Path| {
        let _ = std::fs::remove_file(rg);
        let _ = std::fs::remove_file(hw);
        let _ = std::fs::remove_file(led);
    };
    // The REG14 record goes first: a root with a budget file and no record
    // would have no N_max to read (P2-5).
    let reg14 = acc.reg14_bytes();
    let write_rg = || -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&rg)?;
        f.write_all(&reg14)?;
        f.sync_all()
    };
    if let Err(e) = write_rg() {
        let name = if e.kind() == std::io::ErrorKind::AlreadyExists { NAME_REG_TWICE } else { NAME_REG14_UNREADABLE };
        return Err(io_refusal(name, e));
    }
    let write_hw = || -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&hw)?;
        f.write_all(&U_REG.to_le_bytes())?;
        f.sync_all()
    };
    if let Err(e) = write_hw() {
        let _ = std::fs::remove_file(&rg);
        let name = if e.kind() == std::io::ErrorKind::AlreadyExists { NAME_REG_TWICE } else { NAME_HW_UNREADABLE };
        return Err(io_refusal(name, e));
    }
    let write_led = || -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new().append(true).create_new(true).open(&led)?;
        f.write_all(b".")?;
        f.sync_all()
    };
    if let Err(e) = write_led() {
        let _ = std::fs::remove_file(&rg);
        let _ = std::fs::remove_file(&hw);
        let name = if e.kind() == std::io::ErrorKind::AlreadyExists { NAME_REG_TWICE } else { NAME_HW_UNREADABLE };
        return Err(io_refusal(name, e));
    }
    sync_dir(&dirs.hw_dir);
    sync_dir(&dirs.ledger_dir);
    let back = verify_registration_unit(dirs, r_r).and_then(|()| {
        // The record on disk is the record of the accepted file, byte for byte.
        if std::fs::read(&rg).map_err(|e| io_refusal(NAME_REG14_UNREADABLE, e))? != reg14 {
            return Err(Refusal::new(NAME_REG14_UNREADABLE, "Ledger", "read-back differs from the accepted REG14"));
        }
        Ok(())
    });
    match back {
        Ok(()) => Ok(()),
        Err(e) => {
            undo(&rg, &hw, &led);
            Err(e)
        }
    }
}

/// **CC-05 read-back.** Right after registration the high-water file of `R_R`
/// reads exactly `u_reg = 1` and the ledger has length 1; anything else refuses
/// by [`NAME_HW_NOT_ONE`] (a missing file by its own name first).
pub fn verify_registration_unit(dirs: &ModelDirs, r_r: &Root) -> Result<(), Refusal> {
    let hw = read_hw(&dirs.hw_path(r_r))?;
    let len = ledger_len(&dirs.ledger_path(r_r))?;
    if hw != U_REG || len != U_REG {
        return Err(Refusal::new(NAME_HW_NOT_ONE, "Ledger", format!(".hw = {hw}, ledger length {len}, want {U_REG} and {U_REG}")));
    }
    read_reg14(&dirs.reg14_path(r_r)).map(|_| ())
}

/// The budget checks of [`charge_open`] with no append: a fail-fast before any weight
/// load (R14 of the C28 freeze). Returns the openings left. [`charge_open`] still decides.
pub fn check_open_budget(dirs: &ModelDirs, r_r: &Root) -> Result<u64, Refusal> {
    dirs.check_absolute()?;
    let hw = read_hw(&dirs.hw_path(r_r))?;
    let len = ledger_len(&dirs.ledger_path(r_r))?;
    if len < hw {
        return Err(Refusal::new(NAME_LEDGER_WENT_BACK, "Ledger", format!("ledger {len} < high-water {hw}")));
    }
    let (_, _, n_max) = read_reg14(&dirs.reg14_path(r_r))?;
    let limit = u64::from(n_max) + U_REG;
    if len >= limit || limit > Q_TOT_MAX_V6 {
        return Err(Refusal::new(NAME_BUDGET_EXHAUSTED, "Ledger", format!("length {len} passes N_max + u_reg = {limit}")));
    }
    Ok(limit - len)
}

pub fn charge_open(dirs: &ModelDirs, r_r: &Root) -> Result<u64, Refusal> {
    dirs.check_absolute()?;
    let (hw_p, led_p) = (dirs.hw_path(r_r), dirs.ledger_path(r_r));
    let hw = read_hw(&hw_p)?;
    let len = ledger_len(&led_p)?;
    if len < hw {
        return Err(Refusal::new(NAME_LEDGER_WENT_BACK, "Ledger", format!("ledger {len} < high-water {hw}")));
    }
    let (_, _, n_max) = read_reg14(&dirs.reg14_path(r_r))?;
    let limit = u64::from(n_max) + U_REG;
    let exhausted = |len: u64| {
        Refusal::new(NAME_BUDGET_EXHAUSTED, "Ledger", format!("length {len} passes N_max + u_reg = {limit}"))
    };
    if len >= limit || limit > Q_TOT_MAX_V6 {
        return Err(exhausted(len));
    }
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(&led_p)
        .map_err(|e| io_refusal(NAME_LEDGER_WENT_BACK, e))?;
    f.write_all(b".").map_err(|e| io_refusal(NAME_HW_UNREADABLE, e))?;
    f.sync_all().map_err(|e| io_refusal(NAME_HW_UNREADABLE, e))?;
    let new_len = ledger_len(&led_p)?;
    if new_len > limit {
        return Err(exhausted(new_len));
    }
    let mut h = std::fs::OpenOptions::new().write(true).open(&hw_p).map_err(|e| io_refusal(NAME_HW_UNREADABLE, e))?;
    h.write_all(&new_len.max(hw).to_le_bytes()).map_err(|e| io_refusal(NAME_HW_UNREADABLE, e))?;
    h.sync_all().map_err(|e| io_refusal(NAME_HW_UNREADABLE, e))?;
    Ok(new_len)
}

// ---------------------------------------------------------------------------
// MN-03: destroy a failed registration's output, with zeros and a read-back
// ---------------------------------------------------------------------------

pub fn overwrite_zero(path: &Path, len: u64) -> std::io::Result<()> {
    let mut f = std::fs::OpenOptions::new().write(true).open(path)?;
    let z = vec![0u8; 4096];
    let mut left = len;
    while left > 0 {
        let n = left.min(z.len() as u64) as usize;
        f.write_all(&z[..n])?;
        left -= n as u64;
    }
    f.sync_all()
}

/// Is every byte of the file zero? (The read-back of the scrub.)
pub fn is_all_zero(path: &Path) -> std::io::Result<bool> {
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 4096];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(true);
        }
        if buf[..n].iter().any(|&b| b != 0) {
            return Ok(false);
        }
    }
}

/// Destroy `path`: overwrite with zeros, read back (all zero), remove, check it
/// is gone. A missing file is already destroyed. If the read-back finds a
/// nonzero byte, the file is still removed and [`NAME_SCRUB_FAILED`] refuses.
pub fn scrub_and_remove(path: &Path) -> Result<(), Refusal> {
    scrub_and_remove_with(path, &overwrite_zero)
}

#[doc(hidden)]
pub fn scrub_and_remove_with(
    path: &Path,
    overwrite: &dyn Fn(&Path, u64) -> std::io::Result<()>,
) -> Result<(), Refusal> {
    let fail = |why: String| Refusal::new(NAME_SCRUB_FAILED, "Output", why);
    let len = match std::fs::metadata(path) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(fail(e.to_string())),
    };
    let written = overwrite(path, len);
    let zero = is_all_zero(path);
    let removed = std::fs::remove_file(path);
    if let Err(e) = written {
        return Err(fail(format!("overwrite: {e}")));
    }
    match zero {
        Ok(true) => {}
        Ok(false) => return Err(fail("read-back found a nonzero byte".into())),
        Err(e) => return Err(fail(format!("read-back: {e}"))),
    }
    if let Err(e) = removed {
        return Err(fail(format!("remove: {e}")));
    }
    if path.exists() {
        return Err(fail("the file is still there".into()));
    }
    Ok(())
}

/// **Finish a registration the tool has written to `out`.** Admit (R-W2 door and
/// every refusal), then charge the registration unit. On ANY refusal the output
/// file is destroyed by [`scrub_and_remove`] (MN-03); on a refusal before the
/// charge no budget is touched, and the charge rolls itself back on a fault. An
/// `Ok` is the only value from which `MR14` can be written.
pub fn finalize_registration(
    out: &Path,
    stmt: u8,
    dev_build: bool,
    verifier: &dyn RangeVerifier,
    dirs: &ModelDirs,
) -> Result<Accepted, Refusal> {
    let run = || -> Result<Accepted, Refusal> {
        let bytes = std::fs::read(out).map_err(|e| malformed(format!("read {out:?}: {e}")))?;
        let acc = admit(stmt, dev_build, &bytes, verifier)?;
        charge_registration_unit(dirs, &acc)?;
        Ok(acc)
    };
    match run() {
        Ok(acc) => Ok(acc),
        Err(e) => {
            if let Err(mut s) = scrub_and_remove(out) {
                s.detail = format!("{}; the registration was refused first: {e}", s.detail);
                return Err(s);
            }
            Err(e)
        }
    }
}

// ---------------------------------------------------------------------------
// E-16 (8) KAT ids: the strings are pinned, each id owes 1 refusal vector
// ---------------------------------------------------------------------------

/// The names of E-16 (8) and E-25 (1)(f) (vi) that the registration verifier and
/// ledger give, each with its KAT id. `tests/registration_v6zk_tests.rs` pins the
/// literal text, the uniqueness, and 1 refusal vector per id.
pub const E16_8_KAT: [(&str, &str); 26] = [
    ("E16-8-RV", NAME_RV_RANGE),
    ("E16-8-PADBUDGET", NAME_PAD_BUDGET),
    ("E25-LP19", NAME_LP_NOT_19),
    ("E25-RW1", NAME_R_W1),
    ("E25-RW2", NAME_R_W2),
    ("E25-RW3", NAME_R_W3),
    ("E25-RANGE", NAME_WEIGHT_RANGE),
    ("E16-R3-14-MALFORMED", NAME_REG_MALFORMED),
    ("E16-R3-3-HWMISSING", NAME_HW_MISSING),
    ("E16-R3-3-HWUNREADABLE", NAME_HW_UNREADABLE),
    ("E16-R3-3-WENTBACK", NAME_LEDGER_WENT_BACK),
    ("E16-7C-EXHAUSTED", NAME_BUDGET_EXHAUSTED),
    ("E16-8-LEDGERABS", NAME_LEDGER_NOT_ABSOLUTE),
    ("Z3A1-CC03", NAME_REG_TWICE),
    ("Z3A1-CC05", NAME_HW_NOT_ONE),
    ("Z3A1-MN03", NAME_SCRUB_FAILED),
    ("Z3A2-REG14MISSING", NAME_REG14_MISSING),
    ("Z3A2-REG14UNREADABLE", NAME_REG14_UNREADABLE),
    ("Z3A2-JOINTOPEN", NAME_JOINT_OPENING_NOT_BUILT),
    ("Z3A2-PCSKIND", NAME_PCS_KIND),
    ("Z3A3-RQ6VOCAB", NAME_RQ6_VOCAB),
    ("Z3A3-RQ6IDOVER", NAME_RQ6_ID_OVER_VOCAB),
    ("Z3A3-ARGMAXRANGE", NAME_V6_ARGMAX_RANGE),
    ("Z3A3-PADSLOT", NAME_REG_PAD_SLOT),
    ("Z2A-C2POPEN", NAME_C2P_OPENING),
    ("Z2A-RZMISMATCH", NAME_RZ_MISMATCH),
];

#[cfg(test)]
mod thm_gv1_bound_tests {
    use super::*;

    /// Thm G-V1 whole-cube bound (`65,473 <= 65,536`, exact `63` base-field dims slack at `lp = 19`):
    /// verifies `q_tot_fits`, `q_tot_max`, overflow-safety on large `u64`, and a planted failing control
    /// separating the corrected `+4` whole-cube bound from the stale `+1` bound.
    #[test]
    fn thm_gv1_whole_cube_bound_65473_and_slack_63() {
        let cost_341 = 189u64 * 341 + 3 * 340 + 4;
        let cost_342 = 189u64 * 342 + 3 * 341 + 4;
        assert_eq!(cost_341, 65_473);
        assert_eq!(a_prime(19), 65_536);
        assert_eq!(a_prime(19) - cost_341, 63, "exact base-field dims slack at lp=19");
        assert_eq!(cost_342, 65_665);
        assert!(q_tot_fits(341, 19));
        assert!(!q_tot_fits(342, 19));
        assert!(!q_tot_fits(0, 19));
        assert_eq!((q_tot_max(19), Q_TOT_MAX_V6, N_MAX_V6), (341, 341, 340));

        // Exact equivalence between `q_tot_max` and `q_tot_fits` across all valid `lp`.
        for lp in M_SPLIT_V6..=23u32 {
            let q = q_tot_max(lp);
            assert!(q == 0 || q_tot_fits(q, lp), "lp={lp} q={q}");
            assert!(!q_tot_fits(q + 1, lp), "lp={lp} q+1={}", q + 1);
            assert!(!q_tot_fits(0, lp), "lp={lp} q=0");
        }

        // Overflow safety control: `u64::MAX / 4 + 1 = 2^62` previously wrapped `189*q + 3*(q-1) + 4`
        // modulo 2^64 to `1 <= 65,536`! Must remain strictly `false`.
        assert!(!q_tot_fits(u64::MAX / 4 + 1, 19));
        assert!(!q_tot_fits(u64::MAX, 19));

        // Planted failing control: the stale `+1` formula gave 65,470, accepting a hypothetical
        // `a_prime_hyp = 65_472`, whereas the corrected `+4` whole-cube bound (65,473) refuses it.
        let stale_plus_1 = 189u64 * 341 + 3 * 340 + 1;
        let a_prime_hyp = 65_472u64;
        assert_eq!(stale_plus_1, 65_470);
        assert!(stale_plus_1 <= a_prime_hyp, "planted control: stale +1 would falsely accept 65,472");
        assert!(cost_341 > a_prime_hyp, "corrected +4 whole-cube bound refuses 65,472");
    }
}
