/// `CastKind` (u8), P2 order.
pub mod cast_kind {
    pub const N1_WIDE: u8 = 0x01;
    pub const Q_ROPED: u8 = 0x02;
    pub const K: u8 = 0x03;
    pub const V: u8 = 0x04;
    pub const X2: u8 = 0x05;
    pub const NORMED: u8 = 0x06;
    pub const GATE: u8 = 0x07;
    pub const H: u8 = 0x08;
    pub const MLP_OUT: u8 = 0x09;
    pub const X3: u8 = 0x0A;
}

/// `CastType` (u8).
pub const TYPE_FP8: u8 = 0x01;
pub const TYPE_BF16: u8 = 0x02;

/// Grid id (u8).
pub const GRID_PIERRE480: u8 = 0x01;
/// OCP E4M3: the fp8 grid at statement version 3; refused at version 2.
pub const GRID_OCP448: u8 = 0x02;
pub const GRID_PIERRE_BF16: u8 = 0x03;

/// Tie rule (u8). `0x00` is refused.
pub const TIE_AWAY: u8 = 0x01;
/// The OCP448 tie rule (statement version 3).
pub const TIE_EVEN: u8 = 0x02;

/// Zero rule Z1 (u8). `0x00` is refused.
pub const ZERO_Z1: u8 = 0x01;

/// `WMode` (u8).
pub const WMODE_VIRTUAL: u8 = 0x01;
pub const WMODE_COMMITTED: u8 = 0x02;

/// The site frac domain for fp8 and bf16.
pub const CAST_FRAC_MIN: u32 = 10;
pub const CAST_FRAC_MAX: u32 = 53;
/// Largest element count of one cast domain, as log2.
pub const CAST_MAX_VARS: u32 = 2 * crate::sound_inference::MAX_LOG2_DIM as u32;

/// The quantizer of one cast site (the registry entry plus the site frac).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CastQuantizer {
    pub ty: u8,
    pub grid: u8,
    pub tie: u8,
    pub zero: u8,
    pub f: u32,
    pub saturable: u8,
}

impl CastQuantizer {
    /// Screen of the enumerations and the frac domain. Tests may use OCP448 and
    /// EVEN; [`Self::v3_ok`] is the production screen.
    pub fn shape_ok(&self) -> bool {
        let grid_ok = match self.ty {
            TYPE_FP8 => self.grid == GRID_PIERRE480 || self.grid == GRID_OCP448,
            TYPE_BF16 => self.grid == GRID_PIERRE_BF16,
            _ => false,
        };
        grid_ok
            && (self.tie == TIE_AWAY || self.tie == TIE_EVEN)
            && self.zero == ZERO_Z1
            && self.saturable <= 1
            && !(self.ty == TYPE_BF16 && self.saturable == 1)
            && (CAST_FRAC_MIN..=CAST_FRAC_MAX).contains(&self.f)
    }

    /// Cast version 3 registry: fp8 (PIERRE480, AWAY, Z1), bf16 (PIERRE_BF16,
    /// AWAY, Z1).
    pub fn v3_ok(&self) -> bool {
        self.shape_ok() && self.tie == TIE_AWAY && self.grid != GRID_OCP448
    }

    /// The cast version 3 registry at statement version `sv` (spec v1.3.5
    /// 9.3, 10.15): at 2 [`Self::v3_ok`]; at 3 fp8 is (OCP448, EVEN, Z1) and
    /// bf16 (PIERRE_BF16, AWAY, Z1). Any other version is refused.
    pub fn registry_ok(&self, sv: u8) -> bool {
        match base_version(sv) {
            STMT_V2 => self.v3_ok(),
            STMT_V3 | STMT_V4 => {
                self.shape_ok()
                    && match self.ty {
                        TYPE_FP8 => self.grid == GRID_OCP448 && self.tie == TIE_EVEN,
                        _ => self.tie == TIE_AWAY,
                    }
            }
            _ => false,
        }
    }
}

/// Statement versions (spec v1.3.5 10.1): 2 is v1.2.5, 3 is v1.3.
pub const STMT_V2: u8 = 2;
pub const STMT_V3: u8 = 3;
/// v1.4.4 (spec of record): statement version 4 (the 5 fp8 site kinds are
/// non-saturable, 11.1; the registry is version 3's).
pub const STMT_V4: u8 = 4;
/// DEV statement byte (SB14 byte 8) of the first masked rows (C1a); never of record.
pub const STMT_DEV: u8 = 0xF4;

pub const STMT_DEV_C1B: u8 = 0xF5;
/// DEV statement byte of the version-6 full-ZK profile (0xF6). Admitted by the statement
/// screen in a DEV build only (S0b-Z Z1); a record build refuses it by name.
pub const STMT_DEV_V6ZK: u8 = 0xF6;
/// DEV statement byte of the version-7 full-ZK profile (0xF7): inherits all v6-ZK invariants
/// and adopts CC-22 (34-bit 2-limb row-scale RTIE) and CC-39a (33-site exact unshifted Mode T v2).
/// Admitted by the statement screen in a DEV build only; a record build refuses it by name.
pub const STMT_DEV_V7ZK: u8 = 0xF7;
/// Refusal text of a record build at the C1a DEV byte (site Statement).
pub const NAME_DEV_NOT_OF_RECORD: &str = "statement version 0xF4 is DEV, not of record";
/// Refusal text of a record build at the C1b DEV byte (site Statement).
pub const NAME_DEV_C1B_NOT_OF_RECORD: &str = "statement version 0xF5 is DEV, not of record";
/// Refusal text of a record build at the version-6 DEV byte (site Statement). Same string as
/// `registration_v4::v6zk::NAME_DEV_V6ZK_NOT_OF_RECORD` (a test pins the equality).
pub const NAME_DEV_V6ZK_NOT_OF_RECORD: &str = "statement version 0xF6 is DEV, not of record";
/// Refusal text of a record build at the version-7 DEV byte (site Statement). Same string as
/// `registration_v4::v6zk::NAME_DEV_V7ZK_NOT_OF_RECORD` (a test pins the equality).
pub const NAME_DEV_V7ZK_NOT_OF_RECORD: &str = "statement version 0xF7 is DEV, not of record";
/// Is this a DEV build (feature `stmt_dev`)? A record build is not.
pub const DEV_BUILD: bool = cfg!(feature = "stmt_dev");
/// `Some(name)` when a record build meets a DEV byte (0xF4, 0xF5, 0xF6 or 0xF7, each by its own name).
pub const fn dev_refusal(stmt: u8) -> Option<&'static str> {
    if DEV_BUILD {
        return None;
    }
    match stmt {
        STMT_DEV => Some(NAME_DEV_NOT_OF_RECORD),
        STMT_DEV_C1B => Some(NAME_DEV_C1B_NOT_OF_RECORD),
        STMT_DEV_V6ZK => Some(NAME_DEV_V6ZK_NOT_OF_RECORD),
        STMT_DEV_V7ZK => Some(NAME_DEV_V7ZK_NOT_OF_RECORD),
        _ => None,
    }
}
/// The Record door line at the Statement site, before any proof byte is read.
pub fn dev_statement_refusal_line(stmt: u8) -> Option<String> {
    dev_refusal(stmt).map(|n| format!("REFUSED {n} (site Statement)"))
}
/// True at the 4 Part F DEV statement bytes, 0xF4 (C1a), 0xF5 (C1b), 0xF6 (v6-ZK) and 0xF7 (v7-ZK):
/// masked arms key on it. Never a key for a name that must fire at v6+ only (use [`is_v6zk`]).
pub const fn is_part_f(stmt: u8) -> bool {
    stmt == STMT_DEV || stmt == STMT_DEV_C1B || stmt == STMT_DEV_V6ZK || stmt == STMT_DEV_V7ZK
}

pub const fn is_c1a(stmt: u8) -> bool {
    stmt == STMT_DEV
}
/// True only at the C1b DEV byte 0xF5: its clear list is CLEAR_AT_C1B (one per Part F part).
pub const fn is_c1b(stmt: u8) -> bool {
    stmt == STMT_DEV_C1B
}
/// True at the v6+ full-ZK DEV bytes 0xF6 and 0xF7: all inherited v6-ZK invariants key on it
/// fail-closed. For legacy 0xF6-only arms use [`is_v6_exact`]; for 0xF7-only arms use [`is_v7zk`].
pub const fn is_v6zk(byte: u8) -> bool {
    byte == STMT_DEV_V6ZK || byte == STMT_DEV_V7ZK
}
/// True only at the legacy version-6 full-ZK DEV byte 0xF6 (never 0xF7).
pub const fn is_v6_exact(byte: u8) -> bool {
    byte == STMT_DEV_V6ZK
}
/// True only at the version-7 full-ZK DEV byte 0xF7 (never 0xF6).
pub const fn is_v7zk(byte: u8) -> bool {
    byte == STMT_DEV_V7ZK
}
/// True at 0xF5, 0xF6 and 0xF7: the key of the inherited C1b gates ONLY (`c1b_gate_byte`, the head
/// batch sites). The list read at each byte is `clear_at_byte`; a v6+ name keys on [`is_v6zk`].
pub const fn c1b_family(stmt: u8) -> bool {
    is_c1b(stmt) || is_v6zk(stmt)
}
/// Version-4 forms for a DEV byte; every other value is returned as is.
pub const fn base_version(stmt: u8) -> u8 {
    if is_part_f(stmt) { STMT_V4 } else { stmt }
}

/// The `mlp.normed` operand frac where the normed cast is committed (spec
/// 10.18 rule L6: `9`), and the most it can be on any arm. The value of a
/// layer is data-driven (10.18 (c0), v1.4.4): `revealed_frac` of
/// the edge, at most this; `OPERAND_F` is only the
/// committed-arm default.
pub const OPERAND_F: u32 = 9;
/// Variables of the `mlp.h` table under option (c) (spec 10.18 (c3)).
pub const MLPH_TABLE_BITS: u32 = 16;

/// One cast instance: the `cast/params` fields plus the domain size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CastParams {
    pub kind: u8,
    pub instance: u16,
    pub q: CastQuantizer,
    pub wide_frac: u32,
    pub w_mode: u8,
    /// log2 of the element count.
    pub n_vars: u32,
}

impl CastParams {
    /// Total screen. Every verifier entry runs it before any index or shift.
    pub fn shape_ok(&self) -> bool {
        (cast_kind::N1_WIDE..=cast_kind::X3).contains(&self.kind)
            && self.q.shape_ok()
            && (self.w_mode == WMODE_VIRTUAL || self.w_mode == WMODE_COMMITTED)
            && (1..=CAST_MAX_VARS).contains(&self.n_vars)
    }

    /// Cast version 3 site rules (spec 1.6.5): the v3 registry; `saturable`
    /// false for bf16 and at the exhibit sites `normed` and `h`, true at every
    /// other fp8 site; `w` committed at `n1_wide` and `normed` only.
    pub fn v3_site_ok(&self) -> bool {
        self.site_ok_at(STMT_V2)
    }

    /// [`Self::v3_site_ok`] with the registry of statement version `sv`.
    pub fn site_ok_at(&self, sv: u8) -> bool {
        let exhibit = self.kind == cast_kind::NORMED || self.kind == cast_kind::H;
        // version 4: no fp8 site is saturable (v1.4.4)
        let sat = crate::fasr_next::base_version(sv) != STMT_V4 && self.q.ty == TYPE_FP8 && !exhibit;
        let committed = self.kind == cast_kind::N1_WIDE || self.kind == cast_kind::NORMED;
        let w_mode = if committed {
            WMODE_COMMITTED
        } else {
            WMODE_VIRTUAL
        };
        self.shape_ok()
            && self.q.registry_ok(sv)
            && self.q.saturable == sat as u8
            && self.w_mode == w_mode
    }

    /// The 14-byte `cast/params` payload (spec 9.4).
    pub fn to_bytes(&self) -> [u8; 14] {
        let mut b = [0u8; 14];
        b[0] = self.kind;
        b[1..3].copy_from_slice(&self.instance.to_le_bytes());
        b[3] = self.q.ty;
        b[4..8].copy_from_slice(&self.q.f.to_le_bytes());
        b[8..12].copy_from_slice(&self.wide_frac.to_le_bytes());
        b[12] = self.q.saturable;
        b[13] = self.w_mode;
        b
    }
}

/// Requant order (u8): `avn = Some` or `avn = None`.
pub const REQ_ORDER_AVN: u8 = 0x01;
pub const REQ_ORDER_NONE: u8 = 0x02;
/// Requant form H (u8). `0x01` (form S) is refused.
pub const REQ_FORM_H: u8 = 0x02;
/// Production requant widths: `dmb` (denominator) and `qb` (quotient).
pub const REQ_DMB: u32 = 32;
pub const REQ_QB: u32 = 31;
/// Width of the requant low limbs (`m_lo`, `A'_lo`, `B'_lo`); equals `RT`.
pub const REQ_SPLIT: u32 = 24;

/// `(p - 1) / 2` for the Goldilocks prime.
const HALF_P: u128 = (0xFFFF_FFFF_0000_0001u128 - 1) / 2;

/// One requant head: the `req/params` fields (spec 1.7.2 Q0, 9.4). Both
/// sides derive every field from the parameter digest, the ledger and the
/// dims; none comes from the wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReqParams {
    pub head: u16,
    pub out_frac: u32,
    pub num_frac: u32,
    pub dmb: u32,
    pub qb: u32,
    /// log2 of the element count.
    pub n_vars: u32,
    pub order: u8,
    pub form: u8,
}

impl ReqParams {
    /// Enumerations and the domain size.
    pub fn shape_ok(&self) -> bool {
        (self.order == REQ_ORDER_AVN || self.order == REQ_ORDER_NONE)
            && self.form == REQ_FORM_H
            && (1..=CAST_MAX_VARS).contains(&self.n_vars)
    }

    /// [`Self::shape_ok`] at statement version `sv`: at version 4 and later
    /// (5, 6, DEV 0xF4, 0xF5) the requant domain is the head domain (`avn = Some`), so order NONE is
    /// refused (a U-domain requant is outside the v4 bounds).
    pub fn shape_ok_at(&self, sv: u8) -> bool {
        self.shape_ok() && (crate::fasr_next::base_version(sv) < STMT_V4 || self.order == REQ_ORDER_AVN)
    }

    /// Form H screen with low-limb width `split` (24 in production): refuse
    /// unless `split < qb`, `split < dmb <= 32`, each high limb fits one
    /// range check, and `(2^qb - 1) 2^dmb + 2^(dmb-1) <= (p - 1) / 2`.
    pub fn form_h_ok(&self, split: u32) -> bool {
        let (qb, dmb) = (self.qb, self.dmb);
        if !(split < qb && split < dmb && dmb <= 32 && qb <= 64) {
            return false;
        }
        if qb - split > split || dmb - split > split {
            return false;
        }
        let top = ((1u128 << qb) - 1) * (1u128 << dmb) + (1u128 << (dmb - 1));
        top <= HALF_P
    }

    /// The 24-byte `req/params` payload (spec 9.4).
    pub fn to_bytes(&self) -> [u8; 24] {
        let mut b = [0u8; 24];
        b[0..2].copy_from_slice(&self.head.to_le_bytes());
        b[2..6].copy_from_slice(&self.out_frac.to_le_bytes());
        b[6..10].copy_from_slice(&self.num_frac.to_le_bytes());
        b[10..14].copy_from_slice(&self.dmb.to_le_bytes());
        b[14..18].copy_from_slice(&self.qb.to_le_bytes());
        b[18..22].copy_from_slice(&self.n_vars.to_le_bytes());
        b[22] = self.order;
        b[23] = self.form;
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "stmt_dev"))]
    #[test]
    fn tdev9_record_build_refuses_0xf4_and_0xf5_at_the_statement_site_and_not_version_4() {
        assert!(!DEV_BUILD, "the shipped verifier has stmt_dev off");
        let l = dev_statement_refusal_line(STMT_DEV).expect("0xF4 refused");
        assert!(l.starts_with("REFUSED ") && l.ends_with("(site Statement)") && l.contains(NAME_DEV_NOT_OF_RECORD), "{l}");
        // Z2-A1: 0xF5 is refused by its own name, not by the 0xF4 name.
        let l5 = dev_statement_refusal_line(STMT_DEV_C1B).expect("0xF5 refused");
        assert!(l5.starts_with("REFUSED ") && l5.ends_with("(site Statement)") && l5.contains(NAME_DEV_C1B_NOT_OF_RECORD), "{l5}");
        assert!(l5.contains("0xF5") && !l5.contains("0xF4"), "{l5}");
        assert_ne!(NAME_DEV_NOT_OF_RECORD, NAME_DEV_C1B_NOT_OF_RECORD);
        // S0b-Z Z1: 0xF6 is refused by its own name (the door), never by the 0xF4 or 0xF5 name.
        let l6 = dev_statement_refusal_line(STMT_DEV_V6ZK).expect("0xF6 refused");
        assert!(l6.starts_with("REFUSED ") && l6.ends_with("(site Statement)") && l6.contains(NAME_DEV_V6ZK_NOT_OF_RECORD), "{l6}");
        assert!(l6.contains("0xF6") && !l6.contains("0xF4") && !l6.contains("0xF5"), "{l6}");
        assert!(NAME_DEV_V6ZK_NOT_OF_RECORD != NAME_DEV_NOT_OF_RECORD && NAME_DEV_V6ZK_NOT_OF_RECORD != NAME_DEV_C1B_NOT_OF_RECORD);
        // one string for the statement door and the registration door (Z2a owns the other copy)
        assert_eq!(NAME_DEV_V6ZK_NOT_OF_RECORD, crate::registration_v4::v6zk::NAME_DEV_V6ZK_NOT_OF_RECORD);
        // Stage 2a Tier 2: 0xF7 is refused by its own name, never by the 0xF4, 0xF5 or 0xF6 name.
        let l7 = dev_statement_refusal_line(STMT_DEV_V7ZK).expect("0xF7 refused");
        assert!(l7.starts_with("REFUSED ") && l7.ends_with("(site Statement)") && l7.contains(NAME_DEV_V7ZK_NOT_OF_RECORD), "{l7}");
        assert!(l7.contains("0xF7") && !l7.contains("0xF4") && !l7.contains("0xF5") && !l7.contains("0xF6"), "{l7}");
        assert!(
            NAME_DEV_V7ZK_NOT_OF_RECORD != NAME_DEV_NOT_OF_RECORD
                && NAME_DEV_V7ZK_NOT_OF_RECORD != NAME_DEV_C1B_NOT_OF_RECORD
                && NAME_DEV_V7ZK_NOT_OF_RECORD != NAME_DEV_V6ZK_NOT_OF_RECORD
        );
        assert_eq!(NAME_DEV_V7ZK_NOT_OF_RECORD, crate::registration_v4::v6zk::NAME_DEV_V7ZK_NOT_OF_RECORD);
        // every other byte is not a DEV door (0xF3 and 0xF8 included).
        for v in 0..=255u8 {
            if ![STMT_DEV, STMT_DEV_C1B, STMT_DEV_V6ZK, STMT_DEV_V7ZK].contains(&v) {
                assert!(dev_statement_refusal_line(v).is_none(), "{v:#x}");
            }
        }
    }

    /// Z2-A1 + S0b-Z Z1 + Tier 2: 0xF4, 0xF5, 0xF6 and 0xF7 are the 4 Part F DEV bytes (base
    /// version 4); 0xF3 and 0xF8 to 0xFF are not DEV. `is_v6zk` matches `0xF6 || 0xF7`;
    /// `is_v6_exact` matches `0xF6` only; `is_v7zk` matches `0xF7` only; `c1b_family` is `0xF5..=0xF7`.
    #[test]
    fn tc1b_byte_keys_split_the_two_dev_bytes() {
        assert_eq!((STMT_DEV, STMT_DEV_C1B, STMT_DEV_V6ZK, STMT_DEV_V7ZK), (0xF4, 0xF5, 0xF6, 0xF7));
        let (mut f, mut a, mut b, mut z, mut z6, mut z7, mut fam) = (0, 0, 0, 0, 0, 0, 0);
        for v in 0..=255u8 {
            f += is_part_f(v) as u32;
            a += is_c1a(v) as u32;
            b += is_c1b(v) as u32;
            z += is_v6zk(v) as u32;
            z6 += is_v6_exact(v) as u32;
            z7 += is_v7zk(v) as u32;
            fam += c1b_family(v) as u32;
            assert_eq!(is_part_f(v), matches!(v, 0xF4 | 0xF5 | 0xF6 | 0xF7), "{v:#x}");
            assert_eq!(is_v6zk(v), v == 0xF6 || v == 0xF7, "{v:#x}");
            assert_eq!(is_v6_exact(v), v == 0xF6, "{v:#x}");
            assert_eq!(is_v7zk(v), v == 0xF7, "{v:#x}");
            assert_eq!(is_v6zk(v), is_v6_exact(v) || is_v7zk(v), "{v:#x}");
            assert!(!(is_v6_exact(v) && is_v7zk(v)), "{v:#x}");
            assert_eq!(c1b_family(v), matches!(v, 0xF5 | 0xF6 | 0xF7), "{v:#x}");
            assert_eq!(base_version(v), if is_part_f(v) { STMT_V4 } else { v }, "{v:#x}");
            assert!(!(is_c1a(v) && is_c1b(v)) && !(is_c1a(v) && is_v6zk(v)) && !(is_c1b(v) && is_v6zk(v)), "{v:#x}");
            if is_part_f(v) {
                assert!(is_c1a(v) || is_c1b(v) || is_v6_exact(v) || is_v7zk(v), "{v:#x}");
            }
        }
        assert_eq!((f, a, b, z, z6, z7, fam), (4, 1, 1, 2, 1, 1, 3), "counts of Part F, C1a, C1b, v6zk, v6_exact, v7zk and C1b-family bytes over 256 values");
        assert!(is_c1a(0xF4) && !is_c1b(0xF4) && is_c1b(0xF5) && !is_c1a(0xF5));
        assert_eq!((base_version(0xF4), base_version(0xF5), base_version(0xF6), base_version(0xF7)), (4, 4, 4, 4));
        assert!(!is_c1a(0xF6) && !is_c1b(0xF6) && is_v6zk(0xF6) && is_v6_exact(0xF6) && !is_v7zk(0xF6) && is_part_f(0xF6) && c1b_family(0xF6) && !c1b_family(0xF4));
        assert!(!is_c1a(0xF7) && !is_c1b(0xF7) && is_v6zk(0xF7) && !is_v6_exact(0xF7) && is_v7zk(0xF7) && is_part_f(0xF7) && c1b_family(0xF7));
        for v in [0xF3u8, 0xF8, 0xFF] {
            assert!(!is_part_f(v) && !is_c1a(v) && !is_c1b(v) && !is_v6zk(v) && !is_v6_exact(v) && !is_v7zk(v) && !c1b_family(v) && base_version(v) == v, "{v:#x} is not a DEV byte");
        }
    }

    /// Z2-A1 + Tier 2: a DEV build never refuses any DEV byte as not of record.
    #[cfg(feature = "stmt_dev")]
    #[test]
    fn tc1b_dev_build_refuses_neither_dev_byte() {
        assert!(DEV_BUILD);
        for v in [STMT_DEV, STMT_DEV_C1B, STMT_DEV_V6ZK, STMT_DEV_V7ZK] {
            assert_eq!(dev_refusal(v), None, "{v:#x}");
            assert_eq!(dev_statement_refusal_line(v), None, "{v:#x}");
        }
    }

    fn req(qb: u32, dmb: u32) -> ReqParams {
        ReqParams {
            head: 3,
            out_frac: 22,
            num_frac: 24,
            dmb,
            qb,
            n_vars: 18,
            order: REQ_ORDER_AVN,
            form: REQ_FORM_H,
        }
    }

    #[test]
    fn the_form_h_screen_refuses_each_bound_at_the_production_split() {
        let s = REQ_SPLIT;
        assert!(req(REQ_QB, REQ_DMB).form_h_ok(s), "production (31, 32)");
        // No-wrap holds with equality at (31, 32).
        let top = ((1u128 << 31) - 1) * (1u128 << 32) + (1u128 << 31);
        assert_eq!(top, HALF_P);
        for (qb, dmb, why) in [
            (24, 32, "qb = 24: the m_hi width is 0"),
            (20, 32, "qb below the split"),
            (31, 24, "dmb = 24: the A'_hi width is 0"),
            (31, 33, "dmb above 32"),
            (32, 32, "no-wrap fails at qb = 32"),
            (49, 32, "qb = 49: m_hi wider than one range check"),
        ] {
            assert!(!req(qb, dmb).form_h_ok(s), "{why}");
        }
        assert!(req(25, 25).form_h_ok(s), "smallest legal widths");
        assert!(
            !req(31, 32).form_h_ok(31),
            "the split is part of the screen"
        );
        let bad = [
            ReqParams {
                order: 0,
                ..req(31, 32)
            },
            ReqParams {
                form: 0x01,
                ..req(31, 32)
            },
            ReqParams {
                n_vars: 0,
                ..req(31, 32)
            },
        ];
        for r in bad {
            assert!(!r.shape_ok(), "{r:?}");
        }
        assert!(req(31, 32).shape_ok());
        // v4 refuses order NONE; v2 and v3 keep it; honest v4 AVN accepted.
        let none = ReqParams { order: REQ_ORDER_NONE, ..req(31, 32) };
        assert!(none.shape_ok());
        assert!(!none.shape_ok_at(STMT_V4), "v4 + order NONE");
        assert!(none.shape_ok_at(STMT_V3) && none.shape_ok_at(STMT_V2));
        assert!(req(31, 32).shape_ok_at(STMT_V4), "honest v4 AVN");
        assert!(!ReqParams { order: 0, ..req(31, 32) }.shape_ok_at(STMT_V4));
        let b = req(31, 32).to_bytes();
        assert_eq!(&b[0..2], &3u16.to_le_bytes());
        assert_eq!(&b[10..14], &32u32.to_le_bytes());
        assert_eq!(&b[14..18], &31u32.to_le_bytes());
        assert_eq!((b[22], b[23]), (0x01, 0x02));
    }

    fn honest() -> CastParams {
        CastParams {
            kind: cast_kind::N1_WIDE,
            instance: 0,
            q: CastQuantizer {
                ty: TYPE_FP8,
                grid: GRID_PIERRE480,
                tie: TIE_AWAY,
                zero: ZERO_Z1,
                f: 22,
                saturable: 1,
            },
            wide_frac: 24,
            w_mode: WMODE_COMMITTED,
            n_vars: 20,
        }
    }

    #[test]
    fn the_cast_params_bytes_match_the_worked_example() {
        // Spec 9.6 "Frames", last row.
        let hex: String = honest()
            .to_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(hex, "0100000116000000180000000102");
    }

    #[test]
    fn the_screen_refuses_each_out_of_range_field() {
        assert!(honest().shape_ok() && honest().q.v3_ok());
        let q = honest().q;
        let bad = [
            CastParams {
                kind: 0,
                ..honest()
            },
            CastParams {
                kind: 0x0B,
                ..honest()
            },
            CastParams {
                w_mode: 0,
                ..honest()
            },
            CastParams {
                n_vars: 0,
                ..honest()
            },
            CastParams {
                n_vars: CAST_MAX_VARS + 1,
                ..honest()
            },
            CastParams {
                q: CastQuantizer { ty: 3, ..q },
                ..honest()
            },
            CastParams {
                q: CastQuantizer {
                    grid: GRID_PIERRE_BF16,
                    ..q
                },
                ..honest()
            },
            CastParams {
                q: CastQuantizer { tie: 0, ..q },
                ..honest()
            },
            CastParams {
                q: CastQuantizer { zero: 0, ..q },
                ..honest()
            },
            CastParams {
                q: CastQuantizer { saturable: 2, ..q },
                ..honest()
            },
            CastParams {
                q: CastQuantizer {
                    f: CAST_FRAC_MIN - 1,
                    ..q
                },
                ..honest()
            },
            CastParams {
                q: CastQuantizer {
                    f: CAST_FRAC_MAX + 1,
                    ..q
                },
                ..honest()
            },
            CastParams {
                q: CastQuantizer {
                    ty: TYPE_BF16,
                    grid: GRID_PIERRE_BF16,
                    saturable: 1,
                    ..q
                },
                ..honest()
            },
        ];
        for s in bad {
            assert!(!s.shape_ok(), "{s:?}");
        }
        assert!(honest().v3_site_ok());
        let h = CastParams {
            kind: cast_kind::H,
            w_mode: WMODE_VIRTUAL,
            ..honest()
        };
        assert!(!h.v3_site_ok(), "h is an exhibit site: saturable must be 0");
        assert!(
            CastParams {
                q: CastQuantizer { saturable: 0, ..q },
                ..h
            }
            .v3_site_ok()
        );
        assert!(
            !CastParams {
                w_mode: WMODE_VIRTUAL,
                ..honest()
            }
            .v3_site_ok(),
            "n1_wide commits w"
        );
        assert!(
            !CastParams {
                q: CastQuantizer { saturable: 0, ..q },
                ..honest()
            }
            .v3_site_ok()
        );
        assert!(!CastQuantizer { tie: TIE_EVEN, ..q }.v3_ok());
        assert!(
            !CastQuantizer {
                grid: GRID_OCP448,
                ..q
            }
            .v3_ok()
        );
    }

    #[test]
    fn statement_version_3_takes_the_ocp_registry_for_fp8_only() {
        let q = honest().q;
        let ocp = CastQuantizer {
            grid: GRID_OCP448,
            tie: TIE_EVEN,
            ..q
        };
        assert!(q.registry_ok(STMT_V2) && !q.registry_ok(STMT_V3));
        assert!(ocp.registry_ok(STMT_V3) && !ocp.registry_ok(STMT_V2));
        assert!(!CastQuantizer { tie: TIE_AWAY, ..ocp }.registry_ok(STMT_V3));
        let b = CastQuantizer {
            ty: TYPE_BF16,
            grid: GRID_PIERRE_BF16,
            saturable: 0,
            ..q
        };
        assert!(b.registry_ok(STMT_V2) && b.registry_ok(STMT_V3));
        assert!(!b.registry_ok(1) && !q.registry_ok(4));
        let h = CastParams {
            kind: cast_kind::H,
            w_mode: WMODE_VIRTUAL,
            q: CastQuantizer { saturable: 0, ..ocp },
            ..honest()
        };
        assert!(h.site_ok_at(STMT_V3) && !h.site_ok_at(STMT_V2));
        assert_eq!(honest().site_ok_at(STMT_V2), honest().v3_site_ok());
    }

    /// S0b-Z Z1: 0xF6 is a Part F DEV byte. A DEV build admits it at the statement screen (GF(p^3)
    /// only, with its SB14 block and `n_g`); a record build refuses it by the door name at every entry.
    #[test]
    fn v6zk_byte_is_admitted_in_dev_builds_only_and_refused_by_name_in_record_builds() {
        use crate::statement_v13::{
            field_allowed, StatementBlock13, StatementVersion, FIELD_BUILD, FIELD_GL2, FIELD_GL3,
        };
        assert_eq!(STMT_DEV_V6ZK, 0xF6);
        assert!(is_v6zk(STMT_DEV_V6ZK) && is_v6_exact(STMT_DEV_V6ZK) && !is_v7zk(STMT_DEV_V6ZK));
        for v in [0u8, 2, 3, 4, 5, 0xF3, 0xF4, 0xF5, 0xF8, 0xFF] {
            assert!(!is_v6zk(v), "unexpected is_v6zk({v:#x})");
        }
        for v in [0u8, 2, 3, 4, 5, 0xF3, 0xF4, 0xF5, 0xF7, 0xF8, 0xFF] {
            assert!(!is_v6_exact(v), "unexpected is_v6_exact({v:#x})");
        }
        assert!(is_part_f(STMT_DEV_V6ZK) && c1b_family(STMT_DEV_V6ZK));
        assert!(!is_c1a(STMT_DEV_V6ZK));
        assert!(!is_c1b(STMT_DEV_V6ZK));
        assert!(field_allowed(STMT_DEV_V6ZK, FIELD_GL3));
        assert!(!field_allowed(STMT_DEV_V6ZK, FIELD_GL2));
        assert_eq!(base_version(STMT_DEV_V6ZK), STMT_V4);

        let sb = StatementBlock13 {
            fp8_grid: GRID_OCP448,
            fp8_tie: TIE_EVEN,
            rope_theta: 500_000.0,
            llama3: Some((32.0, 1.0, 4.0, 8192)),
            weights_sha256: [0x11; 32],
            tokenizer_sha256: [0x22; 32],
            chat_template_sha256: [0x33; 32],
            date_string: b"2026-11-29".to_vec(),
            rope_table_digest: [0x44; 32],
            silu_table_digest: [0x55; 32],
        };
        let at = |fid, n_g| StatementVersion { stmt_version: STMT_DEV_V6ZK, field_id: fid, sb13: Some(sb.clone()), n_g };
        // GF(p^2) and a missing n_g are refused in every build.
        assert!(at(FIELD_GL2, Some(1)).screen().is_err());
        assert!(at(FIELD_GL3, None).screen().is_err());
        assert!(at(FIELD_GL2, None).port_ok().is_err());
        assert!(StatementVersion::from_bytes(&at(FIELD_GL2, None).bytes()).is_err());
        let good = at(FIELD_GL3, Some(1));
        if DEV_BUILD {
            assert_eq!(good.screen(), Ok(()), "a DEV build admits 0xF6 at GF(p^3) with n_g");
            assert_eq!(good.bytes()[8 + 1 + 4 + 1 + 8], STMT_DEV_V6ZK, "SB14 byte 8 carries 0xF6");
            assert_eq!(StatementVersion::from_bytes(&good.bytes()).unwrap(), good);
            assert_eq!(good.port_ok().is_ok(), FIELD_BUILD == FIELD_GL3);
        } else {
            // the door: screen, port_ok and the wire decoder all refuse by the 0xF6 name.
            assert_eq!(good.screen(), Err(NAME_DEV_V6ZK_NOT_OF_RECORD));
            assert_eq!(good.port_ok(), Err(NAME_DEV_V6ZK_NOT_OF_RECORD));
            assert!(StatementVersion::from_bytes(&good.bytes()).is_err());
        }

        // Positive control: statement version 4 with GF(p^3) and n_g = 1 passes screen().
        let sv4 = StatementVersion {
            stmt_version: STMT_V4,
            field_id: FIELD_GL3,
            sb13: Some(sb),
            n_g: Some(1),
        };
        assert!(sv4.screen().is_ok(), "positive control v4 must pass screen()");
    }

    /// Stage 2a Tier 2: 0xF7 is a Part F v6+ DEV byte. A DEV build admits it at the statement
    /// screen (GF(p^3) only, with its SB14 block and `n_g`); a record build refuses it by
    /// `NAME_DEV_V7ZK_NOT_OF_RECORD` at every entry.
    #[test]
    fn v7zk_byte_is_admitted_in_dev_builds_only_and_refused_by_name_in_record_builds() {
        use crate::statement_v13::{
            field_allowed, StatementBlock13, StatementVersion, FIELD_BUILD, FIELD_GL2, FIELD_GL3,
        };
        assert_eq!(STMT_DEV_V7ZK, 0xF7);
        assert!(is_v7zk(STMT_DEV_V7ZK) && is_v6zk(STMT_DEV_V7ZK) && !is_v6_exact(STMT_DEV_V7ZK));
        for v in [0u8, 2, 3, 4, 5, 0xF3, 0xF4, 0xF5, 0xF6, 0xF8, 0xFF] {
            assert!(!is_v7zk(v), "unexpected is_v7zk({v:#x})");
        }
        assert!(is_part_f(STMT_DEV_V7ZK) && c1b_family(STMT_DEV_V7ZK));
        assert!(!is_c1a(STMT_DEV_V7ZK) && !is_c1b(STMT_DEV_V7ZK));
        assert!(field_allowed(STMT_DEV_V7ZK, FIELD_GL3));
        assert!(!field_allowed(STMT_DEV_V7ZK, FIELD_GL2));
        assert_eq!(base_version(STMT_DEV_V7ZK), STMT_V4);

        let sb = StatementBlock13 {
            fp8_grid: GRID_OCP448,
            fp8_tie: TIE_EVEN,
            rope_theta: 500_000.0,
            llama3: Some((32.0, 1.0, 4.0, 8192)),
            weights_sha256: [0x11; 32],
            tokenizer_sha256: [0x22; 32],
            chat_template_sha256: [0x33; 32],
            date_string: b"2026-12-12".to_vec(),
            rope_table_digest: [0x44; 32],
            silu_table_digest: [0x55; 32],
        };
        let at = |fid, n_g| StatementVersion { stmt_version: STMT_DEV_V7ZK, field_id: fid, sb13: Some(sb.clone()), n_g };
        assert!(at(FIELD_GL2, Some(1)).screen().is_err());
        assert!(at(FIELD_GL3, None).screen().is_err());
        assert!(at(FIELD_GL2, None).port_ok().is_err());
        assert!(StatementVersion::from_bytes(&at(FIELD_GL2, None).bytes()).is_err());
        let good = at(FIELD_GL3, Some(1));
        if DEV_BUILD {
            assert_eq!(good.screen(), Ok(()), "a DEV build admits 0xF7 at GF(p^3) with n_g");
            assert_eq!(good.bytes()[8 + 1 + 4 + 1 + 8], STMT_DEV_V7ZK, "SB14 byte 8 carries 0xF7");
            assert_eq!(StatementVersion::from_bytes(&good.bytes()).unwrap(), good);
            assert_eq!(good.port_ok().is_ok(), FIELD_BUILD == FIELD_GL3);
        } else {
            assert_eq!(good.screen(), Err(NAME_DEV_V7ZK_NOT_OF_RECORD));
            assert_eq!(good.port_ok(), Err(NAME_DEV_V7ZK_NOT_OF_RECORD));
            assert!(StatementVersion::from_bytes(&good.bytes()).is_err());
        }
    }
}
