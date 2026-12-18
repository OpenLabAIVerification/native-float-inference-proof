//! **THE v1.3 STATEMENT ON THE PORT'S TRANSCRIPT** (spec v1.3 10.1, 10.10-10.12).
//!
//! Version 2 (the default) changes nothing. Version 3: the auditor's
//! [`StatementBlock13`] is screened against the public config it names, then
//! its bytes go in ONE `absorb_bytes`, first after `Transcript::new(label)`.
//! The block is never read from the proof wire.

use crate::goldilocks::Goldilocks;
use crate::rope::{RopeConfig, RopeSpec, RopeTableFormat};
use crate::transcript::Transcript;
use ark_ff::{BigInteger, PrimeField};
use zkml_verifier::sound_inference as st;
pub use zkml_verifier::statement_v13::{
    STMT_V13, STMT_V125, StatementBlock13, first_absorb,
};

/// Public-table kinds of the digest (spec 9.2 row 10 uses `0x01` for TabExp).
pub const KIND_ROPE: u8 = 0x02;
pub const KIND_SILU: u8 = 0x03;

/// `derive_key(public table, u8 kind || u32 count || entries as u64 LE)`.
pub fn public_table_digest(kind: u8, entries: &[Goldilocks]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key(crate::fasr_next::fs::CTX_PUBLIC_TABLE);
    h.update(&[kind]);
    h.update(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        h.update(&canon(e).to_le_bytes());
    }
    *h.finalize().as_bytes()
}

fn canon(e: &Goldilocks) -> u64 {
    let b = e.into_bigint().to_bytes_le();
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[..8]);
    u64::from_le_bytes(a)
}

/// RoPE digest: the cos matrix then the sin matrix, row-major, as in the proof.
pub fn rope_digest(spec: &RopeSpec) -> [u8; 32] {
    let mut v = spec.cos.clone();
    v.extend_from_slice(&spec.sin);
    public_table_digest(KIND_ROPE, &v)
}

/// SiLU digest: the 1 public table every layer shares.
pub fn silu_digest(table: &[Goldilocks]) -> [u8; 32] {
    public_table_digest(KIND_SILU, table)
}

/// Is this a correctly rounded RoPE table format (legal only at version 3)?
pub fn rope_format_is_cr(f: RopeTableFormat) -> bool {
    matches!(f, RopeTableFormat::Fp8Cr | RopeTableFormat::Bf16Cr)
}

/// The auditor's screen of a version-3 block against the statement it seeds:
/// RoPE values equal the statement's, table format is correctly rounded, both
/// table digests equal the tables the auditor derives. At version 2 the
/// statement must not use a version-3 table format.
pub fn screen(
    sb: Option<&StatementBlock13>,
    rope: &st::RopeStatement,
    rope_cfg: &RopeConfig,
    rope_spec: &RopeSpec,
    silu_tables: &[Vec<Goldilocks>],
) -> Result<Option<Vec<u8>>, &'static str> {
    if rope_spec.cr_unproven > 0 {
        return Err("a RoPE table entry has no correct-rounding margin");
    }
    use crate::fp8::{Fp8Grid, grid};
    let want = match sb.map(|b| b.fp8_grid) {
        None | Some(zkml_verifier::statement_v13::GRID_PIERRE480) => Fp8Grid::Pierre480,
        Some(_) => Fp8Grid::Ocp448,
    };
    if grid() != want {
        return Err("the process fp8 grid differs from the statement's grid");
    }
    let Some(sb) = sb else {
        return if rope_format_is_cr(rope_cfg.table_format) {
            Err("a correctly rounded RoPE table needs statement version 3")
        } else {
            Ok(None)
        };
    };
    if !rope_format_is_cr(rope_cfg.table_format) {
        return Err("statement version 3 needs a correctly rounded RoPE table");
    }
    if sb.rope_theta.to_bits() != rope.theta_base.to_bits() {
        return Err("SB13 rope_theta differs from the statement");
    }
    let l3 = rope.llama3_scaling.map(|(f, lo, hi, omp)| (f, lo, hi, omp as u32));
    let same = match (sb.llama3, l3) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.0.to_bits() == b.0.to_bits()
                && a.1.to_bits() == b.1.to_bits()
                && a.2.to_bits() == b.2.to_bits()
                && a.3 == b.3
                && rope.llama3_scaling.is_some_and(|s| s.3 == a.3 as usize)
        }
        _ => false,
    };
    if !same {
        return Err("SB13 rope scaling differs from the statement");
    }
    if sb.rope_table_digest != rope_digest(rope_spec) {
        return Err("SB13 RoPE table digest differs from the derived table");
    }
    let Some(first) = silu_tables.first() else {
        return Err("no layer, no SiLU table");
    };
    if silu_tables.iter().any(|t| t != first) {
        return Err("statement version 3 needs 1 SiLU table for every layer");
    }
    if sb.silu_table_digest != silu_digest(first) {
        return Err("SB13 SiLU table digest differs from the derived table");
    }
    first_absorb(STMT_V13, Some(sb)).map_err(|_| "SB13 fails its registry screen")
}

/// Spec v1.3.2 RED-P1: Design L's top row admits `|w|` up to `T + HB`, so the
/// committed operand fracs at `mlp.normed`, `mlp.h` are pinned only from below.
/// At statement version 3 the port refuses any Design L fp8 arm by this name,
/// before the first challenge, until a top-row bound lands.
pub const RED_P1_REFUSAL: &str = "REFUSED RED-P1: statement version 3 refuses the port's Design L cast \
     (ZKML_COMMITTED_CAST >= 1): its top row admits |w| up to T + HB; use the reveal arms";

/// [`RED_P1_REFUSAL`] when the statement is version 3 and Design L is on.
pub fn design_l_refusal(stmt_v3: bool) -> Option<&'static str> {
    (stmt_v3 && crate::cast::committed_cast_version() >= 1).then_some(RED_P1_REFUSAL)
}

/// Is this process at port statement version 3? On the port that is exactly
/// the OCP448 fp8 grid (spec 10.15), set once from the version or from SB13.
pub fn port_stmt_v3() -> bool {
    crate::fp8::grid() == crate::fp8::Fp8Grid::Ocp448
}

/// The one first event: `absorb_bytes(SB13)` at version 3, nothing at 2.
pub fn absorb_first(t: &mut Transcript, sb13: Option<&[u8]>) {
    if let Some(b) = sb13 {
        crate::fasr_next::v6_guards::absorb_ew_digest_first(t, b.get(8).copied().unwrap_or(0));
        t.absorb_bytes(b);
    }
}

/// `MR14` or `BR14` (spec v1.4.1 11.1): 1 `absorb_bytes` on `t`; the magic
/// is the separator. `MR14` comes right after `SB14`, `BR14` first in P2.
pub fn absorb_root_record(t: &mut Transcript, rec: &zkml_verifier::statement_v14::RootRecord) {
    t.absorb_bytes(&rec.bytes());
}
