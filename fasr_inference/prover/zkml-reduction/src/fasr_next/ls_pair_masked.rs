use crate::fasr_next::c2p::pcs::ORACLE_CAST_Y;
use crate::fasr_next::d29_mask_p10_p6::r_s_scalar_term;
use crate::fasr_next::t39b_plan::pair_round_mask_terms_oracle1;
use crate::fasr_next::field::{ChallengeField, eq_eval, id_mle, interp_at};
use crate::fasr_next::fs::{FsChain, absorb_ext};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::range::table_mle as range_table_mle;
use crate::fasr_next::requant::pow2;
use crate::fasr_next::t39b_plan::{MaskedLsPairSlots, RP_G18_DEPTH};
use crate::fasr_next::t39b_wire::{
    MaskedLsDeepLevel, MaskedLsPairProof, MaskedLsRaggedLevel, MaskedLsSplitLevel,
    TAG_T39B_PAIR_DOMAIN,
};
use crate::fasr_next::tags::{
    FT_CHILDREN, FT_LAYER, FT_ROOTS, FT_STACK, FT_STACK_LAM, MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND,
};
use std::collections::BTreeMap;

/// Record (`1x4096x16`) Den range-tag pin: `Ul` = 24, `UTop` = 7, `C` = 1, `n_den` = 17.
pub const DEN_UL_BITS_RECORD: u32 = 24;
pub const DEN_UTOP_BITS_RECORD: u32 = 7;
pub const DEN_C_BITS_RECORD: u32 = 1;
pub const DEN_N_RECORD: usize = 17;
pub const DEN_TAGS_RECORD: [u32; 3] = [
    DEN_UL_BITS_RECORD,
    DEN_UTOP_BITS_RECORD,
    DEN_C_BITS_RECORD,
];

// Named fail-closed refusal strings.
pub const NAME_T39B_RANGE_IDENTITY: &str = "t39b masked RP range identity mismatch";
pub const NAME_T39B_CODE_IDENTITY: &str = "t39b masked CP code identity mismatch";
pub const NAME_T39B_PAIR_ZERO_DEN: &str = "t39b masked pair zero blinded denominator";
pub const NAME_T39B_PAIR_SHAPE: &str = "t39b masked pair proof or slot shape mismatch";
pub const NAME_T39B_SINK_SHAPE: &str = "t39b masked pair leaf sink or tree placement mismatch";
pub const NAME_T39B_PAIR_ZERO_Z: &str = "t39b masked pair zero z coordinate in round";
pub const NAME_T39B_PAIR_KAPPA_ZERO: &str = "t39b masked pair zero kappa at transcript point";
pub const NAME_T39B_PAIR_EPS_ZERO: &str = "t39b masked pair zero batch challenge eps";
pub const NAME_T39B_PAIR_MASK_TERM: &str = "t39b masked pair invalid mask slot or field degree";
pub const NAME_T39B_DEN_OUT_OF_RANGE: &str = "t39b Den value out of [1, 2^32] range";
pub const NAME_T39B_DEN_TAG_PIN: &str = "t39b Den tags or RangeTab widths violate record (24, 7, 1) pin";

/// Pair role for domain separation and exact identity refusal naming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PairRole {
    /// Range pair (`RangeTab`, `T = 25` at record).
    RangePair = 1,
    /// FP8 code pair (`YTab`, `T = 8`).
    CodePair8 = 2,
    /// BF16 code pair (`YTab`, `T = 16`, optional `beta_rho * Y_rho` on layer 15).
    CodePair16 = 3,
}

/// Named refusal returned by [`verify_masked_ls_pair`] and Den range helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LsPairRefusal {
    RangeIdentity,
    CodeIdentity,
    ZeroBlindedDen,
    Shape(String),
    SinkShape(String),
    ZeroRoundZ,
    ZeroKappa,
    EpsZero,
    MaskTerm(String),
    DenOutOfRange,
    DenTagPin(String),
}

impl LsPairRefusal {
    pub const fn name(&self) -> &'static str {
        match self {
            Self::RangeIdentity => NAME_T39B_RANGE_IDENTITY,
            Self::CodeIdentity => NAME_T39B_CODE_IDENTITY,
            Self::ZeroBlindedDen => NAME_T39B_PAIR_ZERO_DEN,
            Self::Shape(_) => NAME_T39B_PAIR_SHAPE,
            Self::SinkShape(_) => NAME_T39B_SINK_SHAPE,
            Self::ZeroRoundZ => NAME_T39B_PAIR_ZERO_Z,
            Self::ZeroKappa => NAME_T39B_PAIR_KAPPA_ZERO,
            Self::EpsZero => NAME_T39B_PAIR_EPS_ZERO,
            Self::MaskTerm(_) => NAME_T39B_PAIR_MASK_TERM,
            Self::DenOutOfRange => NAME_T39B_DEN_OUT_OF_RANGE,
            Self::DenTagPin(_) => NAME_T39B_DEN_TAG_PIN,
        }
    }
}

impl core::fmt::Display for LsPairRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape(m) | Self::SinkShape(m) | Self::MaskTerm(m) | Self::DenTagPin(m) => {
                write!(f, "{}: {m}", self.name())
            }
            _ => f.write_str(self.name()),
        }
    }
}

impl std::error::Error for LsPairRefusal {}

/// Evaluate `eq(z, idx)` with little-endian bit order (`z[0]` = bit 0).
pub fn eq_at_index<C: ChallengeField>(z: &[C], idx: usize) -> C {
    let mut acc = C::one();
    for (b, &zi) in z.iter().enumerate() {
        acc *= if (idx >> b) & 1 == 1 { zi } else { C::one() - zi };
    }
    acc
}

/// Public numerator evaluation rule on a single witness sub-tree of depth `sub_depth`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WitTreePMode<C> {
    /// Constant numerator `p(x) = 1` (RP: RangeWit, ReqWit, B1Limb, Den, N3).
    UnitOne,
    /// Point-weighted numerator `p(x) = sum_i beta_i * eq(point_i, x)` (CP8/CP16 CodeWit).
    PointWeighted(Vec<(C, Vec<C>)>),
}

/// Single committed column contribution `scale * col~(z_sub)` to a witness tree's denominator value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommittedColRef<C> {
    pub oracle: u32,
    pub offset: u64,
    pub log_size: u32,
    pub scale: C,
}

/// Source of the denominator value `val_tree(x)` inside `q(x) = q_const - val_tree(x)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WitTreeValSource<C> {
    /// Committed columns opened at `z_end[..sub_depth]`: `val_tree~(z_sub) = sum_i scale_i * col_i~(z_sub)`.
    CommittedCols(Vec<CommittedColRef<C>>),
    /// Consumer sum-check term (`RLD18` / `RLD23` / `GATE` / `B1` / `U_B`), plus optional committed-limb
    /// linear offset `K_tree(z_sub)` (for example `-2^(-RT*(k-1)) * sum 2^(RT*i) * l_i~(z_sub)`).
    Consumer {

        consumer_tag: usize,
        /// Optional committed-column linear part merged into `K(z_lo)`.
        committed_offset: Vec<CommittedColRef<C>>,
    },
}

/// Specification of one aligned sub-tree `[sub_offset .. sub_offset + 2^sub_depth)` inside a witness group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitTreeSpec<C> {
    pub sub_depth: usize,
    pub sub_offset: usize,
    /// Constant part of `q(x) = q_const - val(x)` (`gamma_r - mu * tag` for RP; `gamma_ls` for CP8/CP16).
    pub q_const: C,
    pub p_mode: WitTreePMode<C>,
    pub val_source: WitTreeValSource<C>,
}

/// Leaf sink mode for one witness group of a masked LogUp pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WitLeafSink {
    /// Committed columns only: emits both `L_num_g` and `L_den_g` directly into `out_claims`.
    Column,
    /// Hands masked `Q_hat`, `s_pub`, `m_q_terms`, `K(z_lo)`, and tree weights to a downstream consumer.
    Consumer,
}

/// Specification of one witness group of depth `total_depth`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitGroupSpec<C> {
    pub total_depth: usize,
    pub sink: WitLeafSink,
    pub trees: Vec<WitTreeSpec<C>>,
}

/// Output handed from a `WitLeafSink::Consumer` group to its single consumer (`RLD18`, `RLD23`,
/// `GATE`, `B1`, or Mode T `U_B`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedGroupConsumerOut<C> {
    pub group_idx: usize,
    pub total_depth: usize,
    /// Full leaf point `z_end` (length `total_depth + 1`; last entry is `zeta_tree`).
    pub z_end: Vec<C>,
    /// Masked leaf denominator `q_hat = Q_leaf(z_end) + m_q_terms`.
    pub q_hat: C,
    /// Public constant part `S_pub = zeta_tree + (1 - zeta_tree)*(1 - sum eq_t) + sum w_t * q_const_t`.
    pub s_pub: C,
    /// Two child `R-S` scalar masks `[(q_last[1], kap*(1-xi)), (q_last[3], kap*xi)]` read ONCE by consumer.
    pub m_q_terms: [(u32, C); 2],
    /// Committed-column linear terms `K(z_lo)` (committed limbs, B1 limbs, Den `U, Ul, C`) folded into `SIGMA`.
    pub column_terms: Vec<LinTerm<C>>,
    /// Exact weights `(consumer_tag, w_tree)` for each `Consumer` tree in this group.
    pub consumer_weights: Vec<(usize, C)>,
}

/// Committed table-multiplicity column term for `YTab` (CP8 / CP16).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YColSpec<C> {
    pub oracle: u32,
    pub offset: u64,
    pub beta: C,
}

/// Optional `beta_rho * Y_rho` 3-column extension-field term on `ORACLE_CAST_Y` offsets
/// `base_offset + (0..3 << 16)` (`26 << 16` at `0xF6` L15; `24 << 16` (`X2`) and `27 << 16` (`X3`)
/// on all layers at `0xF7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YTabRhoExtra<C> {
    pub beta_rho: C,
    /// `2^16`-aligned base offset on `ORACLE_CAST_Y` (`base_offset + {0, 1, 2} << 16`).
    pub base_offset: u64,
}

/// Table side specification for [`verify_masked_ls_pair`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TableSideSpec<C> {
    /// Range table `RangeTab` (`depth = rt + 1`; `25` at `rt = 24`).
    RangeTab {
        rt: u32,
        widths: Vec<u32>,
        gamma_r: C,
        mu: C,
        mr_oracle: u32,
        mr_offset: u64,
    },
    /// Identity code table `YTab` (`depth = 8` for CP8, `depth = 16` for CP16).
    YTab {
        depth: usize,
        gamma_ls: C,
        y_cols: Vec<YColSpec<C>>,
        /// Zero entries at `0xF6` L0..14 / CP8, 1 entry (`X3`) at `0xF6` L15 CP16,
        /// 2 entries (`[X2 (24 << 16), X3 (27 << 16)]`) on all layers at `0xF7` CP16.
        y_rho_extra: Vec<YTabRhoExtra<C>>,
    },
}

impl<C> TableSideSpec<C> {
    pub fn depth(&self) -> usize {
        match self {
            Self::RangeTab { rt, .. } => (*rt as usize) + 1,
            Self::YTab { depth, .. } => *depth,
        }
    }
}

/// Complete statement specification for verifying one W6-form masked LogUp pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedLsPairSpec<C> {
    pub role: PairRole,
    pub layer: u32,
    pub log_n: u32,
    pub wit_groups: Vec<WitGroupSpec<C>>,
    pub table: TableSideSpec<C>,
}

/// Verification output of [`verify_masked_ls_pair`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedLsPairOut<C> {
    /// All C2' closing `LinClaim`s emitted by this pair (masked internal rounds, blind ties,
    /// `Column` leaves, `L_num_g`, and table `L_T`/`L_TQ`).
    pub claims: Vec<LinClaim<C>>,
    /// Downstream consumer handoffs (one per `WitLeafSink::Consumer` group, in group order).
    pub consumer_outs: Vec<MaskedGroupConsumerOut<C>>,
    /// Table leaf evaluation point `z_end_t` (length `tab_depth + 1`).
    pub tab_z_end: Vec<C>,
}

// -----------------------------------------------------------------------------
// F-DEN-RANGE exact decomposition and G18 2-slot packing helpers
// -----------------------------------------------------------------------------

/// Exact `D` from Den limbs using `den_stack.rs:297-299, :377-379`:
/// `D - 1 = c + 2 * ul + 2^(ul_bits + 1) * utop` (at `ul_bits = 24`: `D - 1 = c + 2*ul + 2^25*utop`).
pub fn den_d_from_limbs(ul: u64, utop: u64, c: u64, ul_bits: u32) -> Option<u64> {
    if ul_bits >= 62 {
        return None;
    }
    let shift = ul_bits + 1;
    let term_utop = utop.checked_shl(shift)?;
    let term_ul = ul.checked_mul(2)?;
    let d_minus_1 = c.checked_add(term_ul)?.checked_add(term_utop)?;
    d_minus_1.checked_add(1)
}

/// Checked decomposition of `D in [1, 2^(ul_bits + utop_bits + 1)]` into `(ul, utop, c)` with
/// `ul in [0, 2^ul_bits)`, `utop in [0, 2^utop_bits)`, `c in {0, 1}`, satisfying
/// `D - 1 = c + 2 * ul + 2^(ul_bits + 1) * utop`.
/// At production `(ul_bits = 24, utop_bits = 7)`: accepts `D in [1, 2^32]`, refuses `D = 0` or `D >= 2^32 + 1`.
pub fn den_decompose_checked(
    d: u64,
    ul_bits: u32,
    utop_bits: u32,
) -> Result<(u64, u64, u64), LsPairRefusal> {
    let total_bits = ul_bits.checked_add(utop_bits).and_then(|s| s.checked_add(1));
    let Some(tb) = total_bits else {
        return Err(LsPairRefusal::DenOutOfRange);
    };
    if tb == 0 || tb >= 63 || d == 0 {
        return Err(LsPairRefusal::DenOutOfRange);
    }
    let max_d = 1u64 << tb;
    if d > max_d {
        return Err(LsPairRefusal::DenOutOfRange);
    }
    let dm1 = d - 1;
    let c = dm1 & 1;
    let u = dm1 >> 1;
    let ul_mask = (1u64 << ul_bits) - 1;
    let ul = u & ul_mask;
    let utop = u >> ul_bits;
    debug_assert!(utop < (1u64 << utop_bits));
    debug_assert_eq!(den_d_from_limbs(ul, utop, c, ul_bits), Some(d));
    Ok((ul, utop, c))
}

/// Specification of the 3 Den range trees (`DenTree::Ul`, `DenTree::UTop`, `DenTree::C`)
/// packed into 2 consecutive depth-`(n_den + 1)` slots of `G18`:
/// - `slot_ul_utop`: `[DenTree::Ul (tag = ul_bits) | DenTree::UTop (tag = utop_bits)]`
/// - `slot_c_pad`: `[DenTree::C (tag = 1) | pad (p = 0, q = 1)]`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenG18Spec {
    /// Log size of each Den column (`17` at record `1x4096x16`: `4096 * 32 = 2^17`).
    pub n_den: usize,
    /// Slot index `s` in `G18` holding `[ul | utop]` (`sub_offset = s << (n_den + 1)`).
    pub slot_ul_utop: usize,
    /// Slot index `s + 1` in `G18` holding `[c | pad]` (`sub_offset = (s + 1) << (n_den + 1)`).
    pub slot_c_pad: usize,
    /// Main oracle ID (`ORACLE_LAYER_MAIN_ID = 1`).
    pub oracle: u32,
    pub u_offset: u64,
    pub ul_offset: u64,
    pub c_offset: u64,
    /// Tag / bit width of `ul` (`24` at record `UL_BITS = 24`).
    pub ul_bits: u32,
    /// Tag / bit width of `utop` (`7` at record `31 - 24 = 7`).
    pub utop_bits: u32,
}

impl DenG18Spec {
    /// Enforce the record (`1x4096x16`) Den range-tag pin `(24, 7, 1)` (`D in [1, 2^32]`).
    pub fn check_record_tags(&self) -> Result<(), LsPairRefusal> {
        if self.ul_bits != DEN_UL_BITS_RECORD || self.utop_bits != DEN_UTOP_BITS_RECORD {
            return Err(LsPairRefusal::DenTagPin(format!(
                "record Den tags must be ({DEN_UL_BITS_RECORD}, {DEN_UTOP_BITS_RECORD}, {DEN_C_BITS_RECORD}), got ({}, {}, {DEN_C_BITS_RECORD})",
                self.ul_bits, self.utop_bits
            )));
        }
        Ok(())
    }
}

/// Record-pinned wrapper around [`den_g18_trees`] enforcing exact Den tags `(24, 7, 1)`.
pub fn den_g18_trees_record<C: ChallengeField>(
    spec: &DenG18Spec,
    group_total_depth: usize,
    gamma_r: C,
    mu: C,
) -> Result<[WitTreeSpec<C>; 3], LsPairRefusal> {
    spec.check_record_tags()?;
    den_g18_trees(spec, group_total_depth, gamma_r, mu)
}

/// Build the 3 canonical [`WitTreeSpec`] entries tying `Den` columns `(U, Ul, C)` into `G18`
/// (`F-DEN-RANGE`, exact `D - 1 = c + 2*ul + 2^(ul_bits+1)*utop` with `utop = 2^(-ul_bits)*(U - Ul)`).
/// Enforces exact record tags `(24, 7, 1)` at record `G18` geometry (`n_den == 17` or `group_total_depth == 27`).
pub fn den_g18_trees<C: ChallengeField>(
    spec: &DenG18Spec,
    group_total_depth: usize,
    gamma_r: C,
    mu: C,
) -> Result<[WitTreeSpec<C>; 3], LsPairRefusal> {
    if group_total_depth == RP_G18_DEPTH || spec.n_den == DEN_N_RECORD {
        spec.check_record_tags()?;
    }
    if spec.ul_bits == 0
        || spec.utop_bits == 0
        || spec.ul_bits >= 62
        || spec.n_den.checked_add(1).is_none_or(|d| d > group_total_depth)
        || spec.slot_ul_utop == spec.slot_c_pad
    {
        return Err(LsPairRefusal::SinkShape("invalid Den G18 slot geometry".into()));
    }
    let slot_stride = 1usize
        .checked_shl((spec.n_den + 1) as u32)
        .ok_or_else(|| LsPairRefusal::SinkShape("Den slot stride overflow".into()))?;
    let half_stride = 1usize << spec.n_den;
    let group_cap = 1usize
        .checked_shl(group_total_depth as u32)
        .ok_or_else(|| LsPairRefusal::SinkShape("G18 group capacity overflow".into()))?;

    let off_ul = spec
        .slot_ul_utop
        .checked_mul(slot_stride)
        .ok_or_else(|| LsPairRefusal::SinkShape("Den ul offset overflow".into()))?;
    let off_utop = off_ul + half_stride;
    let off_c = spec
        .slot_c_pad
        .checked_mul(slot_stride)
        .ok_or_else(|| LsPairRefusal::SinkShape("Den c offset overflow".into()))?;
    if off_utop + half_stride > group_cap || off_c + half_stride > group_cap {
        return Err(LsPairRefusal::SinkShape("Den G18 slots exceed group capacity".into()));
    }

    let inv_2_ul = pow2::<C>(-(spec.ul_bits as i64));
    let log_size = spec.n_den as u32;

    // 1. DenTree::Ul (tag = ul_bits): val = Ul
    let t_ul = WitTreeSpec {
        sub_depth: spec.n_den,
        sub_offset: off_ul,
        q_const: gamma_r - mu * C::from(spec.ul_bits as u64),
        p_mode: WitTreePMode::UnitOne,
        val_source: WitTreeValSource::CommittedCols(vec![CommittedColRef {
            oracle: spec.oracle,
            offset: spec.ul_offset,
            log_size,
            scale: C::one(),
        }]),
    };

    // 2. DenTree::UTop (tag = utop_bits): val = 2^(-ul_bits) * (U - Ul)
    let t_utop = WitTreeSpec {
        sub_depth: spec.n_den,
        sub_offset: off_utop,
        q_const: gamma_r - mu * C::from(spec.utop_bits as u64),
        p_mode: WitTreePMode::UnitOne,
        val_source: WitTreeValSource::CommittedCols(vec![
            CommittedColRef {
                oracle: spec.oracle,
                offset: spec.u_offset,
                log_size,
                scale: inv_2_ul,
            },
            CommittedColRef {
                oracle: spec.oracle,
                offset: spec.ul_offset,
                log_size,
                scale: -inv_2_ul,
            },
        ]),
    };

    // 3. DenTree::C (tag = 1): val = C (right half of slot_c_pad stays pad p=0, q=1)
    let t_c = WitTreeSpec {
        sub_depth: spec.n_den,
        sub_offset: off_c,
        q_const: gamma_r - mu * C::from(1u64),
        p_mode: WitTreePMode::UnitOne,
        val_source: WitTreeValSource::CommittedCols(vec![CommittedColRef {
            oracle: spec.oracle,
            offset: spec.c_offset,
            log_size,
            scale: C::one(),
        }]),
    };

    Ok([t_ul, t_utop, t_c])
}

// -----------------------------------------------------------------------------
// Internal W6 masked level verifiers
// -----------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn verify_ragged<C: ChallengeField, F: FsChain>(
    is_b: bool,
    z_in: C,
    p_in: C,
    q_in: C,
    prev_terms: &[(u32, C, bool)],
    rb_frame: u64,
    log_n: u32,
    lv: &MaskedLsRaggedLevel<C>,
    ch: &mut F,
    out_claims: &mut Vec<LinClaim<C>>,
) -> Result<(C, C, [C; 3]), LsPairRefusal> {
    let lam = C::challenge(ch, FT_STACK_LAM);
    absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
    let eps = C::challenge(ch, MSC_EPS);
    if eps.is_zero() {
        return Err(LsPairRefusal::EpsZero);
    }
    let chat0 = eps * (p_in + lam * q_in) + lv.mu_t;
    absorb_ext(ch, SC_ROUND, &lv.round);
    let inv_z = z_in.inverse().ok_or(LsPairRefusal::ZeroRoundZ)?;
    let g1 = (chat0 - (C::one() - z_in) * lv.round[0]) * inv_z;
    let rho = C::challenge(ch, SC_CH);
    let kap = rho * (C::one() - rho);
    if kap.is_zero() {
        return Err(LsPairRefusal::ZeroKappa);
    }
    let v = interp_at(&[lv.round[0], g1, lv.round[1], lv.round[2], lv.round[3]], rho)
        .ok_or_else(|| LsPairRefusal::Shape("ragged interpolation failed".into()))?;
    absorb_ext(ch, FT_CHILDREN, &lv.children);
    let [c0, c1, c2] = lv.children;
    let rel = if is_b { c0 + c2 * c1 + lam * c1 } else { (c0 + lam * c1) * c2 };
    let sigma = v - eps * rel;

    let mut terms = Vec::with_capacity(prev_terms.len() + 15);
    for &(pq, base_c, is_q) in prev_terms {
        let coef = eps * base_c * if is_q { lam } else { C::one() };
        terms.push(
            r_s_scalar_term(log_n, pq as u64, coef)
                .ok_or_else(|| LsPairRefusal::MaskTerm(format!("invalid R-S scalar group {pq}")))?,
        );
    }
    terms.extend(
        pair_round_mask_terms_oracle1(log_n, rb_frame, &[4], &[rho])
            .ok_or_else(|| LsPairRefusal::MaskTerm(format!("invalid R-B frame {rb_frame}")))?,
    );
    out_claims.push(LinClaim { terms, value: sigma });
    Ok((rho, kap, lv.children))
}

#[allow(clippy::too_many_arguments)]
fn verify_split<C: ChallengeField, F: FsChain>(
    z_in: C,
    p_in: C,
    q_in: C,
    prev_terms: &[(u32, C, bool)],
    rb_frame: u64,
    log_n: u32,
    lv: &MaskedLsSplitLevel<C>,
    ch: &mut F,
    out_claims: &mut Vec<LinClaim<C>>,
) -> Result<(C, C, [C; 4]), LsPairRefusal> {
    let lam = C::challenge(ch, FT_STACK_LAM);
    absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
    let eps = C::challenge(ch, MSC_EPS);
    if eps.is_zero() {
        return Err(LsPairRefusal::EpsZero);
    }
    let chat0 = eps * (p_in + lam * q_in) + lv.mu_t;
    absorb_ext(ch, SC_ROUND, &lv.round);
    let inv_z = z_in.inverse().ok_or(LsPairRefusal::ZeroRoundZ)?;
    let g1 = (chat0 - (C::one() - z_in) * lv.round[0]) * inv_z;
    let r = C::challenge(ch, SC_CH);
    let kap = r * (C::one() - r);
    if kap.is_zero() {
        return Err(LsPairRefusal::ZeroKappa);
    }
    let v = interp_at(&[lv.round[0], g1, lv.round[1], lv.round[2], lv.round[3]], r)
        .ok_or_else(|| LsPairRefusal::Shape("split interpolation failed".into()))?;
    absorb_ext(ch, FT_CHILDREN, &lv.children);
    let [a0, b0, a1, b1] = lv.children;
    let rel = a0 * b1 + a1 * b0 + lam * b0 * b1;
    let sigma = v - eps * rel;

    let mut terms = Vec::with_capacity(prev_terms.len() + 15);
    for &(pq, base_c, is_q) in prev_terms {
        let coef = eps * base_c * if is_q { lam } else { C::one() };
        terms.push(
            r_s_scalar_term(log_n, pq as u64, coef)
                .ok_or_else(|| LsPairRefusal::MaskTerm(format!("invalid R-S scalar group {pq}")))?,
        );
    }
    terms.extend(
        pair_round_mask_terms_oracle1(log_n, rb_frame, &[4], &[r])
            .ok_or_else(|| LsPairRefusal::MaskTerm(format!("invalid R-B frame {rb_frame}")))?,
    );
    out_claims.push(LinClaim { terms, value: sigma });
    Ok((r, kap, lv.children))
}

#[allow(clippy::too_many_arguments)]
fn verify_deep_subtree<C: ChallengeField, F: FsChain>(
    depth: usize,
    z_init: C,
    p_init: C,
    q_init: C,
    prev_init: Vec<(u32, C, bool)>,
    levels: &[MaskedLsDeepLevel<C>],
    rb_starts: &[u64],
    qs: &[[u32; 4]],
    log_n: u32,
    ch: &mut F,
    out_claims: &mut Vec<LinClaim<C>>,
) -> Result<(Vec<C>, C, C, C, C, [u32; 4]), LsPairRefusal> {
    if depth == 0 || levels.len() != depth || rb_starts.len() != depth || qs.len() != depth {
        return Err(LsPairRefusal::Shape("deep subtree depth mismatch".into()));
    }
    let mut z = vec![z_init];
    let mut p = p_init;
    let mut q = q_init;
    let mut prev_terms = prev_init;
    let mut xi_last = C::zero();
    let mut kap_last = C::zero();
    let mut q_last = [0u32; 4];

    for (idx, lv) in levels.iter().enumerate() {
        let j = idx + 1;
        if lv.rounds_mid.len() != idx {
            return Err(LsPairRefusal::Shape(format!(
                "deep level {idx}: rounds_mid len {} != {idx}",
                lv.rounds_mid.len()
            )));
        }
        let lam = C::challenge(ch, FT_STACK_LAM);
        absorb_ext(ch, MSC_MU_T, &[lv.mu_t]);
        let eps = C::challenge(ch, MSC_EPS);
        if eps.is_zero() {
            return Err(LsPairRefusal::EpsZero);
        }
        let mut chat = eps * (p + lam * q) + lv.mu_t;
        let mut y = Vec::with_capacity(j);

        for (i, rp) in lv.rounds_mid.iter().enumerate() {
            absorb_ext(ch, SC_ROUND, rp);
            let zi = z[i];
            let inv_zi = zi.inverse().ok_or(LsPairRefusal::ZeroRoundZ)?;
            let g1 = (chat - (C::one() - zi) * rp[0]) * inv_zi;
            let r = C::challenge(ch, SC_CH);
            chat = interp_at(&[rp[0], g1, rp[1], rp[2]], r)
                .ok_or_else(|| LsPairRefusal::Shape("deep mid interpolation failed".into()))?;
            y.push(r);
        }

        absorb_ext(ch, SC_ROUND, &lv.round_last);
        let z_last = z[j - 1];
        let inv_zl = z_last.inverse().ok_or(LsPairRefusal::ZeroRoundZ)?;
        let g1_last = (chat - (C::one() - z_last) * lv.round_last[0]) * inv_zl;
        let r_last = C::challenge(ch, SC_CH);
        let kap = r_last * (C::one() - r_last);
        if kap.is_zero() {
            return Err(LsPairRefusal::ZeroKappa);
        }
        let v = interp_at(
            &[lv.round_last[0], g1_last, lv.round_last[1], lv.round_last[2], lv.round_last[3]],
            r_last,
        )
        .ok_or_else(|| LsPairRefusal::Shape("deep last interpolation failed".into()))?;
        y.push(r_last);

        absorb_ext(ch, FT_CHILDREN, &lv.children);
        let [a0, b0, a1, b1] = lv.children;
        let rel = a0 * b1 + a1 * b0 + lam * b0 * b1;
        let sigma = v - eps * rel;

        let mut degs = vec![3usize; j];
        degs[j - 1] = 4;
        let mut terms = Vec::with_capacity(prev_terms.len() + 12 * idx + 15);
        for &(pq, base_c, is_q) in &prev_terms {
            let coef = eps * base_c * if is_q { lam } else { C::one() };
            terms.push(
                r_s_scalar_term(log_n, pq as u64, coef)
                    .ok_or_else(|| LsPairRefusal::MaskTerm(format!("invalid R-S scalar group {pq}")))?,
            );
        }
        terms.extend(
            pair_round_mask_terms_oracle1(log_n, rb_starts[idx], &degs, &y).ok_or_else(|| {
                LsPairRefusal::MaskTerm(format!("invalid deep R-B start {}", rb_starts[idx]))
            })?,
        );
        out_claims.push(LinClaim { terms, value: sigma });

        let xi = C::challenge(ch, FT_LAYER);
        p = a0 + xi * (a1 - a0);
        q = b0 + xi * (b1 - b0);
        let mut zn = Vec::with_capacity(j + 1);
        zn.push(xi);
        zn.extend_from_slice(&y);
        z = zn;

        let [q0, q1, q2, q3] = qs[idx];
        prev_terms = vec![
            (q0, kap * (C::one() - xi), false),
            (q1, kap * (C::one() - xi), true),
            (q2, kap * xi, false),
            (q3, kap * xi, true),
        ];
        xi_last = xi;
        kap_last = kap;
        q_last = [q0, q1, q2, q3];
    }

    Ok((z, p, q, xi_last, kap_last, q_last))
}

/// Validate alignment, bounds, and pairwise disjointness of all witness trees inside one group.
fn validate_group_trees<C>(wg: &WitGroupSpec<C>) -> Result<(), LsPairRefusal> {
    if wg.total_depth == 0 || wg.total_depth > 32 {
        return Err(LsPairRefusal::SinkShape(format!(
            "group total_depth {} outside 1..=32",
            wg.total_depth
        )));
    }
    let cap = 1u64 << wg.total_depth;
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(wg.trees.len());
    for (ti, t) in wg.trees.iter().enumerate() {
        if t.sub_depth > wg.total_depth {
            return Err(LsPairRefusal::SinkShape(format!(
                "tree {ti} sub_depth {} > total_depth {}",
                t.sub_depth, wg.total_depth
            )));
        }
        let len = 1u64 << t.sub_depth;
        let start = t.sub_offset as u64;
        if start % len != 0 || start.checked_add(len).map_or(true, |e| e > cap) {
            return Err(LsPairRefusal::SinkShape(format!(
                "tree {ti} [{start}..+{len}) unaligned or exceeds 2^{}",
                wg.total_depth
            )));
        }
        if wg.sink == WitLeafSink::Column && matches!(t.val_source, WitTreeValSource::Consumer { .. }) {
            return Err(LsPairRefusal::SinkShape(format!(
                "Column group contains Consumer tree {ti}"
            )));
        }
        if let WitTreePMode::PointWeighted(ref pts) = t.p_mode {
            for (_, pt) in pts {
                if pt.len() != t.sub_depth {
                    return Err(LsPairRefusal::SinkShape(format!(
                        "tree {ti} PointWeighted point len {} != sub_depth {}",
                        pt.len(),
                        t.sub_depth
                    )));
                }
            }
        }
        intervals.push((start, start + len));
    }
    intervals.sort_unstable();
    for w in intervals.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(LsPairRefusal::SinkShape(format!(
                "overlapping witness trees [{}..{}) and [{}..{})",
                w[0].0, w[0].1, w[1].0, w[1].1
            )));
        }
    }
    Ok(())
}

/// Merge linear terms sharing identical `(oracle, offset, log_size, point)` so columns like
/// Den `Ul` (referenced by both `DenTree::Ul` and `DenTree::UTop`) emit one canonical term.
fn push_merged_term<C: ChallengeField>(terms: &mut Vec<LinTerm<C>>, candidate: LinTerm<C>) {
    if candidate.coef.is_zero() {
        return;
    }
    if let Some(pos) = terms.iter().position(|existing| {
        existing.oracle == candidate.oracle
            && existing.offset == candidate.offset
            && existing.log_size == candidate.log_size
            && existing.point == candidate.point
    }) {
        terms[pos].coef += candidate.coef;
        if terms[pos].coef.is_zero() {
            terms.remove(pos);
        }
        return;
    }
    terms.push(candidate);
}

// -----------------------------------------------------------------------------
// Public verifier entry point
// -----------------------------------------------------------------------------

/// Verify one `W6`-form masked LogUp pair (`RP`, `CP8`, or `CP16`), enforcing rational equality
/// `P_W / Q_W == P_T / Q_T` via blinded unit roots `[(P + c Q) d, Q d]`, emitting masked C2'
/// closing `LinClaim`s, and returning typed consumer handoffs for every `WitLeafSink::Consumer`
/// group.
pub fn verify_masked_ls_pair<C: ChallengeField, F: FsChain>(
    spec: &MaskedLsPairSpec<C>,
    slots: &MaskedLsPairSlots,
    proof: &MaskedLsPairProof<C>,
    ch: &mut F,
) -> Result<MaskedLsPairOut<C>, LsPairRefusal> {
    // 0. Screen field degree, proof, spec, and slot shapes before touching the transcript.
    if C::DEGREE != 3 {
        return Err(LsPairRefusal::MaskTerm(
            "masked pair requires GF(p^3) (C::DEGREE == 3)".into(),
        ));
    }
    proof
        .check_shape()
        .map_err(|e| LsPairRefusal::Shape(e.name().to_string()))?;

    let g_cnt = spec.wit_groups.len();
    let tab_depth = spec.table.depth();
    if g_cnt == 0
        || proof.wit_group_depths.len() != g_cnt
        || proof.table_depth as usize != tab_depth
        || slots.w_split_rb.len() != g_cnt - 1
        || slots.w_split_q.len() != g_cnt - 1
        || slots.w_group_rb.len() != g_cnt
        || slots.w_group_q.len() != g_cnt
        || slots.t_deep_rb.len() != tab_depth
        || slots.t_deep_q.len() != tab_depth
    {
        return Err(LsPairRefusal::Shape("pair proof/spec/slots count mismatch".into()));
    }
    for (g, wg) in spec.wit_groups.iter().enumerate() {
        validate_group_trees(wg)?;
        if proof.wit_group_depths[g] as usize != wg.total_depth
            || slots.w_group_rb[g].len() != wg.total_depth
            || slots.w_group_q[g].len() != wg.total_depth
        {
            return Err(LsPairRefusal::Shape(format!("witness group {g} depth mismatch")));
        }
    }
    slots
        .insert_expected_reads(&mut BTreeMap::new())
        .map_err(|e| LsPairRefusal::MaskTerm(format!("slot uniqueness: {e}")))?;
    match (spec.role, &spec.table) {
        (PairRole::RangePair, TableSideSpec::RangeTab { rt, widths, .. }) => {
            if *rt == 0 || widths.is_empty() || widths.iter().any(|&w| w == 0 || w > *rt) {
                return Err(LsPairRefusal::SinkShape(format!(
                    "RangeTab widths {:?} invalid for rt={rt}",
                    widths
                )));
            }
            if *rt == DEN_UL_BITS_RECORD && spec.wit_groups[0].total_depth == RP_G18_DEPTH {
                for &tag in &DEN_TAGS_RECORD {
                    if !widths.contains(&tag) {
                        return Err(LsPairRefusal::DenTagPin(format!(
                            "record RangeTab widths {:?} missing Den tag {tag}",
                            widths
                        )));
                    }
                }
            }
        }
        (PairRole::CodePair8, TableSideSpec::YTab { depth: 8, y_rho_extra, .. }) if y_rho_extra.is_empty() => {}
        (PairRole::CodePair16, TableSideSpec::YTab { depth: 16, y_rho_extra, .. }) => {
            for (idx, extra) in y_rho_extra.iter().enumerate() {
                if extra.base_offset % (1u64 << 16) != 0 {
                    return Err(LsPairRefusal::SinkShape(format!(
                        "YTab y_rho_extra[{idx}] base_offset {} not 2^16-aligned",
                        extra.base_offset
                    )));
                }
                for prev in &y_rho_extra[..idx] {
                    if prev.base_offset == extra.base_offset {
                        return Err(LsPairRefusal::SinkShape(format!(
                            "YTab duplicate y_rho_extra base_offset {}",
                            extra.base_offset
                        )));
                    }
                }
            }
        }
        (PairRole::CodePair8, TableSideSpec::YTab { y_rho_extra, .. }) if !y_rho_extra.is_empty() => {
            return Err(LsPairRefusal::SinkShape("YTab y_rho_extra requires depth 16".into()));
        }
        _ => {
            return Err(LsPairRefusal::SinkShape(format!(
                "pair role {:?} mismatches table side",
                spec.role
            )));
        }
    }

    // Domain separation for this pair instance.
    let mut dom = [0u8; 8];
    dom[0] = spec.role as u8;
    dom[1] = g_cnt as u8;
    dom[2] = tab_depth as u8;
    dom[4..8].copy_from_slice(&spec.layer.to_le_bytes());
    ch.absorb(TAG_T39B_PAIR_DOMAIN, &dom);

    // 1. Check non-zero blinded denominators and blinded root rational equality.
    if proof.w_unit_root[1].is_zero() || proof.t_unit_root[1].is_zero() {
        return Err(LsPairRefusal::ZeroBlindedDen);
    }
    if proof.w_unit_root[0] * proof.t_unit_root[1] != proof.t_unit_root[0] * proof.w_unit_root[1] {
        return Err(match spec.role {
            PairRole::RangePair => LsPairRefusal::RangeIdentity,
            PairRole::CodePair8 | PairRole::CodePair16 => LsPairRefusal::CodeIdentity,
        });
    }

    let mut out_claims: Vec<LinClaim<C>> = Vec::new();
    let mut consumer_outs: Vec<MaskedGroupConsumerOut<C>> = Vec::new();

    // 2. Witness side W: unit_root -> rag_a -> rag_b -> (G - 1) splits -> G deep subtrees.
    absorb_ext(ch, FT_ROOTS, &proof.w_unit_root);
    let zeta0_w = C::challenge(ch, FT_STACK);
    let u_num_w = (C::one() - zeta0_w) * proof.w_unit_root[0];
    let u_den_w = (C::one() - zeta0_w) * proof.w_unit_root[1] + zeta0_w;
    let (rho_a_w, kap_a_w, ch_a_w) = verify_ragged(
        false,
        zeta0_w,
        u_num_w,
        u_den_w,
        &[],
        slots.w_rag_a_rb,
        spec.log_n,
        &proof.w_rag_a,
        ch,
        &mut out_claims,
    )?;
    // L_blind_d_W: (1 - rho_a_w) [d_W] + kap_a_w [u_a2] = ch_a_w[2] - rho_a_w.
    out_claims.push(LinClaim {
        terms: vec![
            r_s_scalar_term(spec.log_n, slots.q_dw as u64, C::one() - rho_a_w)
                .ok_or_else(|| LsPairRefusal::MaskTerm("q_dw".into()))?,
            r_s_scalar_term(spec.log_n, slots.w_rag_a_q[2] as u64, kap_a_w)
                .ok_or_else(|| LsPairRefusal::MaskTerm("w_rag_a_q[2]".into()))?,
        ],
        value: ch_a_w[2] - rho_a_w,
    });

    let rag_b_w_prev = [(slots.w_rag_a_q[0], kap_a_w, false), (slots.w_rag_a_q[1], kap_a_w, true)];
    let (rho_b_w, kap_b_w, ch_b_w) = verify_ragged(
        true,
        rho_a_w,
        ch_a_w[0],
        ch_a_w[1],
        &rag_b_w_prev,
        slots.w_rag_b_rb,
        spec.log_n,
        &proof.w_rag_b,
        ch,
        &mut out_claims,
    )?;

    out_claims.push(LinClaim {
        terms: vec![
            r_s_scalar_term(spec.log_n, slots.q_c as u64, C::one() - rho_b_w)
                .ok_or_else(|| LsPairRefusal::MaskTerm("q_c".into()))?,
            r_s_scalar_term(spec.log_n, slots.w_rag_b_q[2] as u64, kap_b_w)
                .ok_or_else(|| LsPairRefusal::MaskTerm("w_rag_b_q[2]".into()))?,
        ],
        value: ch_b_w[2],
    });

    let mut cur_z = rho_b_w;
    let mut cur_p = ch_b_w[0];
    let mut cur_q = ch_b_w[1];
    let mut cur_prev = vec![
        (slots.w_rag_b_q[0], kap_b_w, false),
        (slots.w_rag_b_q[1], kap_b_w, true),
    ];

    for (g, wg) in spec.wit_groups.iter().enumerate() {
        let (gz, gp, gq, gprev) = if g + 1 < g_cnt {
            let (r_s, kap_s, [a0, b0, a1, b1]) = verify_split(
                cur_z,
                cur_p,
                cur_q,
                &cur_prev,
                slots.w_split_rb[g],
                spec.log_n,
                &proof.w_splits[g],
                ch,
                &mut out_claims,
            )?;
            let qs = slots.w_split_q[g];
            cur_z = r_s;
            cur_p = a1;
            cur_q = b1;
            cur_prev = vec![(qs[2], kap_s, false), (qs[3], kap_s, true)];
            (r_s, a0, b0, vec![(qs[0], kap_s, false), (qs[1], kap_s, true)])
        } else {
            (cur_z, cur_p, cur_q, core::mem::take(&mut cur_prev))
        };

        let (z_end, p_end, q_end, xi_last, kap_last, q_last) = verify_deep_subtree(
            wg.total_depth,
            gz,
            gp,
            gq,
            gprev,
            &proof.w_groups[g],
            &slots.w_group_rb[g],
            &slots.w_group_q[g],
            spec.log_n,
            ch,
            &mut out_claims,
        )?;

        let zeta_tree = z_end[wg.total_depth];
        let one_m_tree = C::one() - zeta_tree;

        let mut pub_p = C::zero();
        let mut sum_eq_active = C::zero();
        let mut sum_w_qconst = C::zero();
        let mut col_terms: Vec<LinTerm<C>> = Vec::new();
        let mut consumer_weights: Vec<(usize, C)> = Vec::new();

        for tree in &wg.trees {
            let eq_t = eq_at_index(&z_end[tree.sub_depth..wg.total_depth], tree.sub_offset >> tree.sub_depth);
            sum_eq_active += eq_t;
            let w_tree = one_m_tree * eq_t;
            sum_w_qconst += w_tree * tree.q_const;

            let z_sub = &z_end[..tree.sub_depth];
            let p_tree = match &tree.p_mode {
                WitTreePMode::UnitOne => C::one(),
                WitTreePMode::PointWeighted(terms) => {
                    let mut acc = C::zero();
                    for (beta, pt) in terms {
                        let ev = eq_eval(pt, z_sub)
                            .ok_or_else(|| LsPairRefusal::SinkShape("eq_eval length mismatch".into()))?;
                        acc += *beta * ev;
                    }
                    acc
                }
            };
            pub_p += w_tree * p_tree;

            match &tree.val_source {
                WitTreeValSource::CommittedCols(cols) => {
                    for c in cols {
                        if c.log_size as usize != tree.sub_depth {
                            return Err(LsPairRefusal::SinkShape(format!(
                                "committed column log_size {} != sub_depth {}",
                                c.log_size, tree.sub_depth
                            )));
                        }
                        push_merged_term(
                            &mut col_terms,
                            LinTerm {
                                oracle: c.oracle,
                                offset: c.offset,
                                log_size: c.log_size,
                                point: z_sub.to_vec(),
                                coef: w_tree * c.scale,
                            },
                        );
                    }
                }
                WitTreeValSource::Consumer { consumer_tag, committed_offset } => {
                    consumer_weights.push((*consumer_tag, w_tree));
                    for c in committed_offset {
                        if c.log_size as usize != tree.sub_depth {
                            return Err(LsPairRefusal::SinkShape(format!(
                                "consumer offset column log_size {} != sub_depth {}",
                                c.log_size, tree.sub_depth
                            )));
                        }
                        push_merged_term(
                            &mut col_terms,
                            LinTerm {
                                oracle: c.oracle,
                                offset: c.offset,
                                log_size: c.log_size,
                                point: z_sub.to_vec(),
                                coef: w_tree * c.scale,
                            },
                        );
                    }
                }
            }
        }

        // L_num_g: kap_last*(1-xi)*[q_last[0]] + kap_last*xi*[q_last[2]] = p_end - pub_p.
        out_claims.push(LinClaim {
            terms: vec![
                r_s_scalar_term(spec.log_n, q_last[0] as u64, kap_last * (C::one() - xi_last))
                    .ok_or_else(|| LsPairRefusal::MaskTerm("q_last[0]".into()))?,
                r_s_scalar_term(spec.log_n, q_last[2] as u64, kap_last * xi_last)
                    .ok_or_else(|| LsPairRefusal::MaskTerm("q_last[2]".into()))?,
            ],
            value: p_end - pub_p,
        });

        let w_pad = C::one() - sum_eq_active;
        let s_pub = zeta_tree + one_m_tree * w_pad + sum_w_qconst;
        let m_q_terms = [
            (q_last[1], kap_last * (C::one() - xi_last)),
            (q_last[3], kap_last * xi_last),
        ];

        match wg.sink {
            WitLeafSink::Column => {
                // L_den_g: sum w_tree * col_tree~(z_sub) - kap_last*((1-xi)[q1] + xi[q3]) = s_pub - q_end.
                let mut den_terms = col_terms;
                den_terms.push(
                    r_s_scalar_term(spec.log_n, m_q_terms[0].0 as u64, -m_q_terms[0].1)
                        .ok_or_else(|| LsPairRefusal::MaskTerm("q_last[1]".into()))?,
                );
                den_terms.push(
                    r_s_scalar_term(spec.log_n, m_q_terms[1].0 as u64, -m_q_terms[1].1)
                        .ok_or_else(|| LsPairRefusal::MaskTerm("q_last[3]".into()))?,
                );
                out_claims.push(LinClaim { terms: den_terms, value: s_pub - q_end });
            }
            WitLeafSink::Consumer => {
                consumer_outs.push(MaskedGroupConsumerOut {
                    group_idx: g,
                    total_depth: wg.total_depth,
                    z_end,
                    q_hat: q_end,
                    s_pub,
                    m_q_terms,
                    column_terms: col_terms,
                    consumer_weights,
                });
            }
        }
    }

    // 3. Table side T: unit_root -> rag_a -> rag_b -> tab_depth deep levels -> L_T + L_TQ.
    absorb_ext(ch, FT_ROOTS, &proof.t_unit_root);
    let zeta0_t = C::challenge(ch, FT_STACK);
    let u_num_t = (C::one() - zeta0_t) * proof.t_unit_root[0];
    let u_den_t = (C::one() - zeta0_t) * proof.t_unit_root[1] + zeta0_t;
    let (rho_a_t, kap_a_t, ch_a_t) = verify_ragged(
        false,
        zeta0_t,
        u_num_t,
        u_den_t,
        &[],
        slots.t_rag_a_rb,
        spec.log_n,
        &proof.t_rag_a,
        ch,
        &mut out_claims,
    )?;
    // L_blind_d_T: (1 - rho_a_t) [d_T] + kap_a_t [u_a2] = ch_a_t[2] - rho_a_t.
    out_claims.push(LinClaim {
        terms: vec![
            r_s_scalar_term(spec.log_n, slots.q_dt as u64, C::one() - rho_a_t)
                .ok_or_else(|| LsPairRefusal::MaskTerm("q_dt".into()))?,
            r_s_scalar_term(spec.log_n, slots.t_rag_a_q[2] as u64, kap_a_t)
                .ok_or_else(|| LsPairRefusal::MaskTerm("t_rag_a_q[2]".into()))?,
        ],
        value: ch_a_t[2] - rho_a_t,
    });

    let rag_b_t_prev = [(slots.t_rag_a_q[0], kap_a_t, false), (slots.t_rag_a_q[1], kap_a_t, true)];
    let (rho_b_t, kap_b_t, ch_b_t) = verify_ragged(
        true,
        rho_a_t,
        ch_a_t[0],
        ch_a_t[1],
        &rag_b_t_prev,
        slots.t_rag_b_rb,
        spec.log_n,
        &proof.t_rag_b,
        ch,
        &mut out_claims,
    )?;

    out_claims.push(LinClaim {
        terms: vec![
            r_s_scalar_term(spec.log_n, slots.q_c as u64, C::one() - rho_b_t)
                .ok_or_else(|| LsPairRefusal::MaskTerm("q_c".into()))?,
            r_s_scalar_term(spec.log_n, slots.t_rag_b_q[2] as u64, kap_b_t)
                .ok_or_else(|| LsPairRefusal::MaskTerm("t_rag_b_q[2]".into()))?,
        ],
        value: ch_b_t[2],
    });

    let (z_end_t, p_end_t, q_end_t, xi_t, kap_t, q_last_t) = verify_deep_subtree(
        tab_depth,
        rho_b_t,
        ch_b_t[0],
        ch_b_t[1],
        vec![
            (slots.t_rag_b_q[0], kap_b_t, false),
            (slots.t_rag_b_q[1], kap_b_t, true),
        ],
        &proof.t_deep,
        &slots.t_deep_rb,
        &slots.t_deep_q,
        spec.log_n,
        ch,
        &mut out_claims,
    )?;

    let zeta_leaf_t = &z_end_t[..tab_depth];
    let zeta_tree_t = z_end_t[tab_depth];
    let one_m_tree_t = C::one() - zeta_tree_t;

    let (q_tab_pub, mut t_num_terms) = match &spec.table {
        TableSideSpec::RangeTab { rt, widths, gamma_r, mu, mr_oracle, mr_offset } => {
            let tab_mle = range_table_mle(*rt, widths, *mu, zeta_leaf_t)
                .ok_or_else(|| LsPairRefusal::SinkShape("range::table_mle refused".into()))?;
            let q_pub = zeta_tree_t + one_m_tree_t * (*gamma_r - tab_mle);
            let terms = vec![LinTerm {
                oracle: *mr_oracle,
                offset: *mr_offset,
                log_size: tab_depth as u32,
                point: zeta_leaf_t.to_vec(),
                coef: one_m_tree_t,
            }];
            (q_pub, terms)
        }
        TableSideSpec::YTab { depth, gamma_ls, y_cols, y_rho_extra } => {
            let q_pub = zeta_tree_t + one_m_tree_t * (*gamma_ls - id_mle(zeta_leaf_t));
            let mut terms = Vec::with_capacity(y_cols.len() + 3 * y_rho_extra.len() + 2);
            for yc in y_cols {
                push_merged_term(
                    &mut terms,
                    LinTerm {
                        oracle: yc.oracle,
                        offset: yc.offset,
                        log_size: *depth as u32,
                        point: zeta_leaf_t.to_vec(),
                        coef: one_m_tree_t * yc.beta,
                    },
                );
            }
            for extra in y_rho_extra {
                for c in 0..3usize {
                    push_merged_term(
                        &mut terms,
                        LinTerm {
                            oracle: ORACLE_CAST_Y,
                            offset: extra.base_offset + ((c as u64) << 16),
                            log_size: 16,
                            point: zeta_leaf_t.to_vec(),
                            coef: one_m_tree_t * extra.beta_rho * C::basis(c),
                        },
                    );
                }
            }
            (q_pub, terms)
        }
    };

    // L_T: table numerator terms + kap_t*((1-xi_t)[q0] + xi_t[q2]) = p_end_t.
    t_num_terms.push(
        r_s_scalar_term(spec.log_n, q_last_t[0] as u64, kap_t * (C::one() - xi_t))
            .ok_or_else(|| LsPairRefusal::MaskTerm("q_last_t[0]".into()))?,
    );
    t_num_terms.push(
        r_s_scalar_term(spec.log_n, q_last_t[2] as u64, kap_t * xi_t)
            .ok_or_else(|| LsPairRefusal::MaskTerm("q_last_t[2]".into()))?,
    );
    out_claims.push(LinClaim { terms: t_num_terms, value: p_end_t });

    // L_TQ: kap_t*((1-xi_t)[q1] + xi_t[q3]) = q_end_t - q_tab_pub.
    out_claims.push(LinClaim {
        terms: vec![
            r_s_scalar_term(spec.log_n, q_last_t[1] as u64, kap_t * (C::one() - xi_t))
                .ok_or_else(|| LsPairRefusal::MaskTerm("q_last_t[1]".into()))?,
            r_s_scalar_term(spec.log_n, q_last_t[3] as u64, kap_t * xi_t)
                .ok_or_else(|| LsPairRefusal::MaskTerm("q_last_t[3]".into()))?,
        ],
        value: q_end_t - q_tab_pub,
    });

    Ok(MaskedLsPairOut { claims: out_claims, consumer_outs, tab_z_end: z_end_t })
}
