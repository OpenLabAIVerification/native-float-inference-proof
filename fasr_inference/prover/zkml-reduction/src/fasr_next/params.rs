//! The parameter digest bytes `PD` of spec v1.2.1 9.2, field by field.

use super::fs::{CTX_PARAMS, FsChain, SPEC_MAJOR, SPEC_MINOR};

pub const STMT_V125: u8 = 2;
pub const STMT_V13: u8 = 3;
pub const STMT_V14: u8 = 4;

/// One quantizer registry entry (9.2 rows 5 and 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Registry {
    pub ty: u8,
    pub grid: u8,
    pub tie: u8,
    pub zero: u8,
    pub sat_m: u32,
    pub sat_k: i32,
    /// `i32::MIN` = no FTZ edge.
    pub ftz: i32,
    pub f_min: u32,
    pub f_max: u32,
    /// `0x01` = "f + r", `0x02` = fixed.
    pub r_kind: u8,
    pub r: u32,
}

impl Registry {
    fn put(&self, b: &mut Vec<u8>) {
        b.extend_from_slice(&[self.ty, self.grid, self.tie, self.zero]);
        b.extend_from_slice(&self.sat_m.to_le_bytes());
        b.extend_from_slice(&self.sat_k.to_le_bytes());
        b.extend_from_slice(&self.ftz.to_le_bytes());
        b.extend_from_slice(&self.f_min.to_le_bytes());
        b.extend_from_slice(&self.f_max.to_le_bytes());
        b.push(self.r_kind);
        b.extend_from_slice(&self.r.to_le_bytes());
    }
}

/// The v1 registries: fp8 (PIERRE480, AWAY, Z1), bf16 (PIERRE_BF16, AWAY, Z1).
pub const FP8_V3: Registry = Registry {
    ty: 0x01,
    grid: 0x01,
    tie: 0x01,
    zero: 0x01,
    sat_m: 15,
    sat_k: 5,
    ftz: i32::MIN,
    f_min: 10,
    f_max: 53,
    r_kind: 0x01,
    r: 6,
};
/// OCP E4M3 (max 448, ties to even, NaN codes empty): legal only at `STMT_V13`.
pub const FP8_OCP448: Registry = Registry {
    ty: 0x01,
    grid: 0x02,
    tie: 0x02,
    zero: 0x01,
    sat_m: 7,
    sat_k: 6,
    ftz: i32::MIN,
    f_min: 10,
    f_max: 53,
    r_kind: 0x01,
    r: 6,
};
pub const BF16_V3: Registry = Registry {
    ty: 0x02,
    grid: 0x03,
    tie: 0x01,
    zero: 0x01,
    sat_m: 255,
    sat_k: 120,
    ftz: -14,
    f_min: 10,
    f_max: 53,
    r_kind: 0x02,
    r: 55,
};

/// Every field of `PD`, in order.
#[derive(Clone, Debug)]
pub struct ProofParams {
    /// `L, S, d, H, KV, d_h, d_ff`.
    pub dims: [u32; 7],
    /// `T, K, RT, reps, cast version, NMIN`.
    pub pcs: [u32; 6],
    pub fp8: Registry,
    pub bf16: Registry,
    pub wb: u32,
    pub req_dmb: u32,
    pub req_qb: u32,
    pub req_form: u8,
    /// `LB, HB, digit_bits, num_digits, frac_bits, out_frac_bits`.
    pub exp: [u32; 6],
    pub tab_exp_digest: [u8; 32],
    pub causal_block_depth: u32,
    pub pow_bits: u32,
    pub flags: u32,
    /// `STMT_V125` or `STMT_V13`; it is the `spec_minor` of `PD` and of init.
    pub stmt_version: u8,
}

impl ProofParams {
    pub fn pd_bytes(&self) -> Vec<u8> {
        let mut b = b"FASRPD".to_vec();
        b.extend_from_slice(&SPEC_MAJOR.to_le_bytes());
        b.extend_from_slice(&spec_minor(self.stmt_version).to_le_bytes());
        for v in self.dims.iter().chain(&self.pcs) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.fp8.put(&mut b);
        self.bf16.put(&mut b);
        b.extend_from_slice(&self.wb.to_le_bytes());
        b.extend_from_slice(&self.req_dmb.to_le_bytes());
        b.extend_from_slice(&self.req_qb.to_le_bytes());
        b.push(self.req_form);
        for v in &self.exp {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&self.tab_exp_digest);
        b.extend_from_slice(&self.causal_block_depth.to_le_bytes());
        b.extend_from_slice(&self.pow_bits.to_le_bytes());
        b.extend_from_slice(&self.flags.to_le_bytes());
        b
    }

    /// `param_digest = derive_key(params, PD)`.
    pub fn digest(&self) -> [u8; 32] {
        blake3::derive_key(CTX_PARAMS, &self.pd_bytes())
    }
}

/// The init and `PD` minor of a statement version; panics on any other value.
pub fn spec_minor(stmt_version: u8) -> u32 {
    match stmt_version {
        STMT_V125 => SPEC_MINOR,
        STMT_V13 => 3,
        STMT_V14 => 4,
        zkml_verifier::fasr_next::STMT_DEV => zkml_verifier::fasr_next::STMT_DEV as u32,
        zkml_verifier::fasr_next::STMT_DEV_C1B => zkml_verifier::fasr_next::STMT_DEV_C1B as u32,
        zkml_verifier::fasr_next::STMT_DEV_V6ZK => zkml_verifier::fasr_next::STMT_DEV_V6ZK as u32,
        zkml_verifier::fasr_next::STMT_DEV_V7ZK => zkml_verifier::fasr_next::STMT_DEV_V7ZK as u32,
        v => panic!("statement version {v} is not 2 (v1.2.5), 3 (v1.3) or 4 (v1.4)"),
    }
}

/// Is `field_id` legal for the new arguments under this statement version?
pub fn field_allowed(stmt_version: u8, field_id: u32) -> bool {
    match stmt_version {
        STMT_V125 => field_id == 0x474C0207,
        STMT_V13 => field_id == 0x474C0207 || field_id == 0x474C0307,
        STMT_V14 => field_id == 0x474C0307,
        zkml_verifier::fasr_next::STMT_DEV
        | zkml_verifier::fasr_next::STMT_DEV_C1B
        | zkml_verifier::fasr_next::STMT_DEV_V6ZK
        | zkml_verifier::fasr_next::STMT_DEV_V7ZK => {
            field_id == 0x474C0307
        }
        _ => false,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StatementV13 {
    pub fp8: Registry,
    pub rope_theta: f64,
    /// `factor, low_freq_factor, high_freq_factor, original_max_position`; `None` = plain RoPE.
    pub llama3: Option<(f64, f64, f64, u32)>,
    pub weights_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
    pub chat_template_sha256: [u8; 32],
    pub date_string: Vec<u8>,
    pub rope_table_digest: [u8; 32],
    pub silu_table_digest: [u8; 32],
}

impl StatementV13 {
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = b"FASRSB13".to_vec();
        b.extend_from_slice(&[STMT_V13, self.fp8.grid, self.fp8.tie]);
        b.extend_from_slice(&self.rope_theta.to_bits().to_le_bytes());
        match self.llama3 {
            None => b.extend_from_slice(&[0u8; 29]),
            Some((f, lo, hi, omp)) => {
                b.push(0x01);
                for x in [f, lo, hi] {
                    b.extend_from_slice(&x.to_bits().to_le_bytes());
                }
                b.extend_from_slice(&omp.to_le_bytes());
            }
        }
        for d in [&self.weights_sha256, &self.tokenizer_sha256, &self.chat_template_sha256] {
            b.extend_from_slice(d);
        }
        b.extend_from_slice(&(self.date_string.len() as u64).to_le_bytes());
        b.extend_from_slice(&self.date_string);
        b.extend_from_slice(&self.rope_table_digest);
        b.extend_from_slice(&self.silu_table_digest);
        b
    }

    /// `SB14` (spec v1.4.1 11.1): magic `FASRSB14`, row 2 = 4, row 12 = the
    /// design byte `0x18` after row 11, row 13 = `n_g` (u16 LE; v1.4.3 pending).
    pub fn bytes14(&self, n_g: u16) -> Vec<u8> {
        self.bytes14_v(n_g, STMT_V14)
    }

    /// [`Self::bytes14`] with SB14 byte 8 = `ver` (4, or a DEV byte 0xF4, 0xF5 or 0xF6).
    pub fn bytes14_v(&self, n_g: u16, ver: u8) -> Vec<u8> {
        let mut b = self.bytes();
        b[..8].copy_from_slice(b"FASRSB14");
        b[8] = ver;
        b.push(0x18);
        b.extend_from_slice(&n_g.to_le_bytes());
        b
    }
}

/// The first event after init: nothing at `STMT_V125`, `global/statement` at
/// `STMT_V13` (`SB13`) and `STMT_V14` (`SB14`).
pub fn absorb_statement<F: FsChain>(ch: &mut F, stmt_version: u8, sb: Option<&StatementV13>) {
    // Version 4 binds `n_g`: a caller that forgets it must not absorb 1.
    assert!(zkml_verifier::fasr_next::base_version(stmt_version) != STMT_V14, "statement version 4 needs absorb_statement_ng (n_g is bound)");
    absorb_statement_ng(ch, stmt_version, sb, 1)
}

/// [`absorb_statement`] with the `SB14` row 13 `n_g` (read only at version 4).
pub fn absorb_statement_ng<F: FsChain>(ch: &mut F, stmt_version: u8, sb: Option<&StatementV13>, n_g: u16) {
    match (zkml_verifier::fasr_next::base_version(stmt_version), sb) {
        (STMT_V125, None) => {}
        (STMT_V13, Some(sb)) => ch.absorb(super::tags::GLOBAL_STATEMENT, &sb.bytes()),
        (STMT_V14, Some(sb)) => ch.absorb(super::tags::GLOBAL_STATEMENT, &sb.bytes14_v(n_g, stmt_version)),
        _ => panic!("statement version {stmt_version} with the wrong statement block"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StmtError {
    /// Not 2 (v1.2.5) or 3 (v1.3).
    Version(u8),
    /// `field_id` not legal at this version.
    Field(u8, u32),
    /// `SB13` present at 2 or missing at 3.
    Block(u8),
    /// The fp8 grid of `SB13` row 3 is not `PD` row 5, or OCP448 at 2.
    Fp8,
}

pub fn chain_for_statement(
    label: &[u8],
    hiding_policy: u8,
    field_id: u32,
    pp: &ProofParams,
    sb: Option<&StatementV13>,
) -> Result<super::fs::Blake3Chain, StmtError> {
    if zkml_verifier::fasr_next::base_version(pp.stmt_version) == STMT_V14 {
        // Version 4 binds `n_g`: use `chain_for_statement_ng`.
        return Err(StmtError::Block(STMT_V14));
    }
    chain_for_statement_ng(label, hiding_policy, field_id, pp, sb, 1)
}

/// [`chain_for_statement`] with the `SB14` row 13 `n_g` (version 4 only; 0 is refused).
pub fn chain_for_statement_ng(
    label: &[u8],
    hiding_policy: u8,
    field_id: u32,
    pp: &ProofParams,
    sb: Option<&StatementV13>,
    n_g: u16,
) -> Result<super::fs::Blake3Chain, StmtError> {
    if zkml_verifier::fasr_next::base_version(pp.stmt_version) == STMT_V14 && n_g == 0 {
        return Err(StmtError::Block(STMT_V14));
    }
    let v = pp.stmt_version;
    if v != STMT_V125 && v != STMT_V13 && zkml_verifier::fasr_next::base_version(v) != STMT_V14 {
        return Err(StmtError::Version(v));
    }
    if !field_allowed(v, field_id) {
        return Err(StmtError::Field(v, field_id));
    }
    match (zkml_verifier::fasr_next::base_version(v), sb) {
        (STMT_V125, None) if pp.fp8.grid == FP8_OCP448.grid => return Err(StmtError::Fp8),
        (STMT_V125, None) => {}
        (STMT_V13 | STMT_V14, Some(s)) if (s.fp8.grid, s.fp8.tie) != (pp.fp8.grid, pp.fp8.tie) => {
            return Err(StmtError::Fp8);
        }
        (STMT_V14, Some(s)) if s.fp8.grid != FP8_OCP448.grid => return Err(StmtError::Fp8),
        (STMT_V13 | STMT_V14, Some(_)) => {}
        _ => return Err(StmtError::Block(v)),
    }
    let mut ch = super::fs::Blake3Chain::new_versioned(spec_minor(v), label, hiding_policy, field_id, &pp.digest());
    absorb_statement_ng(&mut ch, v, sb, n_g);
    Ok(ch)
}
