use crate::transcript::Transcript;
use crate::dyadic::{exp_neg, pow2f};
use crate::wide;
use ark_ff::PrimeField;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WideExpConfig {
    /// Bits per digit (table has 2^digit_bits entries per position).
    pub digit_bits: u32,
    /// Number of digit positions; num_digits * digit_bits must cover the
    /// largest possible delta integer.
    pub num_digits: u32,
    /// The scores' fixed-point fractional bits (their exact dyadic
    /// denominator, known from the upstream matmul's FP8 scales).
    pub frac_bits: u32,
    /// Fixed-point fractional bits of the exp table outputs.
    pub out_frac_bits: u32,
}

/// Fiat-Shamir domain tag for the wide-exp configuration.
pub const WIDE_EXP_CFG_TAG: &[u8] = b"zkml/wide-exp-cfg/v1";

pub const WIDE_EXP_MAX_TABLE_ENTRIES: u64 = 1 << 25;

impl WideExpConfig {

    pub fn is_admissible(&self) -> bool {
        self.digit_bits >= 1
            && self.digit_bits <= 63
            && self.num_digits >= 1
            && self.num_digits <= 64
            && self.frac_bits <= 62
            && self.out_frac_bits >= 1
            && self.out_frac_bits <= 62
            // In `u128` so the size computation cannot itself overflow: by the
            // clauses above the shift is at most 63 and the count at most 64.
            && (self.num_digits as u128) << self.digit_bits
                <= WIDE_EXP_MAX_TABLE_ENTRIES as u128
    }

    pub fn absorb(&self, transcript: &mut Transcript) {
        transcript.absorb_bytes(WIDE_EXP_CFG_TAG);
        let mut buf = [0u8; 16];
        buf[0..4].copy_from_slice(&self.digit_bits.to_le_bytes());
        buf[4..8].copy_from_slice(&self.num_digits.to_le_bytes());
        buf[8..12].copy_from_slice(&self.frac_bits.to_le_bytes());
        buf[12..16].copy_from_slice(&self.out_frac_bits.to_le_bytes());
        transcript.absorb_bytes(&buf);
    }
}

#[derive(Clone)]
pub struct WideExpTables<F: PrimeField> {
    pub cfg: WideExpConfig,

    pub int_tables: Vec<Vec<u64>>,
    /// Same entries embedded in the field.
    pub tables: Vec<Vec<F>>,
}

impl<F: PrimeField> WideExpTables<F> {
    /// Build the deterministic tables of `cfg`.
    ///
    /// **Refuses an inadmissible `cfg` in BOTH profiles** (see
    /// [`WideExpConfig::is_admissible`]) rather than computing a degenerate
    /// object in release and panicking on a shift in debug. Callers that hold a
    /// PROVER-supplied config must ask [`WideExpConfig::is_admissible`] first and
    /// return their own refusal: [`Self::matches_spec`] and
    /// `zkml_proto::train_boundary::verify_train_step_statement` both do.
    pub fn new(cfg: WideExpConfig) -> Self {
        assert!(
            cfg.is_admissible(),
            "inadmissible wide-exp config {cfg:?}: see `WideExpConfig::is_admissible` for the \
             ranges. A verifier holding a prover-supplied config must call that predicate and \
             refuse, not reach this constructor."
        );
        crate::profile::hist("f64.exp", 0, (cfg.num_digits as u128) << cfg.digit_bits);
        let out_scale = pow2f(cfg.out_frac_bits as i32);
        let int_tables: Vec<Vec<u64>> = (0..cfg.num_digits)
            .map(|j| {
                let position_scale = pow2f(j as i32 * cfg.digit_bits as i32 - cfg.frac_bits as i32);
                (0..(1u64 << cfg.digit_bits))
                    .map(|d| (exp_neg(d as f64 * position_scale) * out_scale).round() as u64)
                    .collect()
            })
            .collect();
        let tables = int_tables.iter().map(|t| t.iter().map(|e| F::from(*e)).collect()).collect();
        Self { cfg, int_tables, tables }
    }

    /// The blob the table digest is taken over: the CONFIG, then every entry of
    /// every digit table, little-endian, in table-then-index order.
    ///
    /// **What it must cover, and why each part is here.** `digit_bits` and
    /// `num_digits` fix the table SHAPE; `frac_bits` and `out_frac_bits` fix the
    /// VALUES; the entries are what the verifier actually evaluates
    /// `exp_fixed_from_delta` out of. Nothing else is an input to [`Self::new`],
    /// so this blob is a complete description of the tables: two table sets
    /// with the same digest are the same tables under the same config, and one
    /// entry apart is a different digest.
    ///
    /// The field mirror `tables` is deliberately NOT in the blob: it is
    /// `F::from` of `int_tables` entry for entry, and [`Self::matches_spec`]
    /// checks that identity directly.
    fn digest_bytes(&self) -> Vec<u8> {
        let entries: usize = self.int_tables.iter().map(|t| t.len()).sum();
        let mut buf = Vec::with_capacity(16 + 8 * entries);
        buf.extend_from_slice(&self.cfg.digit_bits.to_le_bytes());
        buf.extend_from_slice(&self.cfg.num_digits.to_le_bytes());
        buf.extend_from_slice(&self.cfg.frac_bits.to_le_bytes());
        buf.extend_from_slice(&self.cfg.out_frac_bits.to_le_bytes());
        for t in &self.int_tables {
            for e in t {
                buf.extend_from_slice(&e.to_le_bytes());
            }
        }
        buf
    }

    pub fn absorb(&self, transcript: &mut Transcript) {
        self.cfg.absorb(transcript);
        transcript.absorb_bulk_digest(&self.digest_bytes());
    }

    pub fn shape_ok(&self) -> bool {
        self.cfg.is_admissible()
            && self.int_tables.len() == self.cfg.num_digits as usize
            && self.tables.len() == self.cfg.num_digits as usize
            && self.int_tables.iter().all(|t| t.len() == 1usize << self.cfg.digit_bits)
            && self.tables.iter().all(|t| t.len() == 1usize << self.cfg.digit_bits)
    }

    pub fn matches_spec(&self) -> bool {
        if !self.cfg.is_admissible() {
            return false; // `new` would refuse; a verifier must fail closed.
        }
        let spec = Self::new(self.cfg);
        // Both representations: `exp_fixed_from_digits` reads `int_tables`,
        // `exp_from_digits` (curve family) reads `tables`.
        self.int_tables == spec.int_tables && self.tables == spec.tables
    }

    /// exp(-delta) at fixed point, from a digit row. Deterministic and
    /// public: prover and verifier call this identically.
    pub fn exp_from_digits(&self, digits: &[u64]) -> F {
        digits.iter().enumerate().map(|(j, d)| self.tables[j][*d as usize]).product()
    }

    pub fn exp_fixed_from_digits(&self, digits: &[u64]) -> u64 {
        let shift = self.cfg.out_frac_bits;
        let mut acc: u128 = 1u128 << shift; // 1.0 at out_frac
        for (j, d) in digits.iter().enumerate() {
            acc = (acc * self.int_tables[j][*d as usize] as u128) >> shift;
        }
        acc as u64
    }

    pub fn exp_fixed_from_delta(&self, delta: u64) -> u64 {
        let shift = self.cfg.out_frac_bits;
        let (db, mask) = (self.cfg.digit_bits, (1u64 << self.cfg.digit_bits) - 1);
        let mut acc: u128 = 1u128 << shift; // 1.0 at out_frac
        for j in 0..self.cfg.num_digits as usize {
            let sh = (j as u32) * db;
            let d = if sh >= 64 { 0 } else { (delta >> sh) & mask };
            acc = (acc * self.int_tables[j][d as usize] as u128) >> shift;
        }
        acc as u64
    }

    /// The same exp value as an f64 (value scale, not fixed-point scale).
    /// Deterministic across platforms: u64->f64 conversion and f64
    /// multiplication are IEEE correctly-rounded operations (unlike libm
    /// exp, which only ever runs at table-construction time and is baked
    /// into the public tables).
    pub fn exp_f64_from_digits(&self, digits: &[u64]) -> f64 {
        let scale = 2f64.powi(-(self.cfg.out_frac_bits as i32));
        digits
            .iter()
            .enumerate()
            .map(|(j, d)| self.int_tables[j][*d as usize] as f64 * scale)
            .product()
    }
}

pub fn score_deltas<F: PrimeField>(scores: &[F], cfg: &WideExpConfig) -> (F, Vec<u64>) {
    // Recover each score's signed integer form (exact dyadic at
    // frac_bits) to find the max and build delta integers.
    let ints: Vec<i128> = scores
        .iter()
        .map(|s| {
            let (sign, mag) = wide::decompose_exact_dyadic(*s, cfg.frac_bits, 64)
                .expect("score not an exact dyadic at the declared frac_bits");
            if sign { -(mag as i128) } else { mag as i128 }
        })
        .collect();
    let max_int = *ints.iter().max().expect("non-empty scores");
    let s_max: F = if max_int >= 0 {
        wide::fixed_point_to_field(false, max_int as u64, cfg.frac_bits)
    } else {
        wide::fixed_point_to_field(true, (-max_int) as u64, cfg.frac_bits)
    };

    let deltas: Vec<u64> = ints
        .iter()
        .map(|m| {
            let delta = (max_int - m) as u64; // >= 0 by construction
            assert!(
                cfg.num_digits * cfg.digit_bits >= 64 || delta < (1u64 << (cfg.num_digits * cfg.digit_bits)),
                "delta exceeds digit capacity; increase num_digits"
            );
            delta
        })
        .collect();
    (s_max, deltas)
}

/// [`score_deltas`] with each delta expanded into base-`2^digit_bits` digits ,
/// the witness-side form the `exp_fixed_from_digits` callers still want.
pub fn score_digits<F: PrimeField>(scores: &[F], cfg: &WideExpConfig) -> (F, Vec<Vec<u64>>) {
    let (s_max, deltas) = score_deltas(scores, cfg);
    let width = (cfg.num_digits * cfg.digit_bits) as usize;
    let digits =
        deltas.iter().map(|&d| wide::decompose_digits(d, width, cfg.digit_bits as usize)).collect();
    (s_max, digits)
}
