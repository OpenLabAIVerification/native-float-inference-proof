use crate::fasr_next::b1;
use crate::fasr_next::c2p::pcs::ORACLE_CAST_Y;
use crate::fasr_next::cast_exact::legs_of;
use crate::fasr_next::cast_table;
use crate::fasr_next::d29_mask_p10_p6::r_s_scalar_term;
use crate::fasr_next::exp::e3_round_mask_terms_oracle1;
use crate::fasr_next::field::{B, ChallengeField, eq_eval, interp_at, table_mle};
use crate::fasr_next::fs::{FsChain, absorb_ext};
use crate::fasr_next::ls_pair_masked::MaskedGroupConsumerOut;
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::n3_slot0::mode_t::{ModeTParams, ModeTTable, NCODES};
use crate::fasr_next::requant::{pow2, req_legs};
use crate::fasr_next::t39b_wire::{
    MAX_RLD_DEG, RldBatchProof, RldKind, SINK_G_ROUNDS, SinkGMaskedIpProof, TAG_T39B_RLD_DOMAIN,
    TAG_T39B_SINKG_CH, TAG_T39B_SINKG_DOMAIN, TAG_T39B_SINKG_EPS, TAG_T39B_SINKG_HAT,
    TAG_T39B_SINKG_MU_T, TAG_T39B_SINKG_ROUND, TAG_T39B_WO_DOMAIN, TAG_T39B_WO_FINALS,
    WO_HEAD_FINALS, WoRaisedFinalsProof,
};
use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_FINALS, SC_ROUND};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use zkml_verifier::fasr_next::{CastQuantizer, GRID_PIERRE_BF16, TIE_AWAY, TYPE_BF16, ZERO_Z1};

/// Canonical `ORACLE_CAST_Y` base offset for `Y_rho` (`26..28 << 16`, 3 base columns = 1 `GF(p^3)` column).
pub const SINK_G_Y_RHO_BASE_OFFSET: u64 = 26 << 16;

// Named fail-closed refusal strings.
pub const NAME_T39B_RLD_KIND: &str = "t39b RLD consumer kind mismatch";
pub const NAME_T39B_RLD_SHAPE: &str = "t39b RLD proof or spec shape mismatch";
pub const NAME_T39B_RLD_ROUND_LEN: &str = "t39b RLD round message length mismatch";
pub const NAME_T39B_RLD_ROUND_SUM: &str = "t39b RLD round sumcheck mismatch";
pub const NAME_T39B_RLD_EPS_ZERO: &str = "t39b RLD zero batch challenge eps";
pub const NAME_T39B_RLD_KAPPA_ZERO: &str = "t39b RLD zero kappa at tail coordinate";
pub const NAME_T39B_RLD_DUP_MASK: &str = "t39b RLD duplicate single-reader atom mask";
pub const NAME_T39B_RLD_MASK_TERM: &str = "t39b RLD invalid mask slot or field degree";
pub const NAME_T39B_RLD_COORD_SLICE: &str = "t39b RLD committed-column coordinate slice mismatch";
pub const NAME_T39B_RLD_CONTRACT: &str = "t39b RLD canonical atom contract mismatch";
pub const NAME_T39B_REQ_FRAC_ORDER: &str = "t39b requant out_frac below num_frac";
pub const NAME_T39B_WO_SHAPE: &str = "t39b F-1 wo raised finals shape mismatch";
pub const NAME_T39B_WO_KAPPA_ZERO: &str = "t39b F-1 wo raised finals zero kappa";
pub const NAME_T39B_WO_DUP_MASK: &str = "t39b F-1 wo raised finals duplicate R-S group";
pub const NAME_T39B_SINKG_SHAPE: &str = "t39b SinkG masked IP statement or table shape mismatch";
pub const NAME_T39B_SINKG_ROUND_SUM: &str = "t39b SinkG masked IP round sumcheck mismatch";
pub const NAME_T39B_SINKG_KAPPA_ZERO: &str = "t39b SinkG masked IP zero kappa";
pub const NAME_T39B_SINKG_EPS_ZERO: &str = "t39b SinkG masked IP zero eps";
pub const NAME_T39B_SINKG_DUP_MASK: &str = "t39b SinkG masked IP duplicate mask group (m_G == m_y)";

// S4 reader refusals (`S4_WA`: S4-01 split passthrough, S4-04 `O_end` homing, S4-05 `HeadXHand`).
pub const NAME_S4_SPLIT_SITE: &str = "s4 split receiver called on the wrong C6 site";
pub const NAME_S4_SPLIT_STMT: &str = "s4 split receiver outside exact 0xF6";
pub const NAME_S4_SPLIT_LAYER: &str = "s4 split receiver layer outside 0..16";
pub const NAME_S4_HEAD_COUNT: &str = "s4 head_ats count is not 32";
pub const NAME_S4_HEAD_SUM: &str = "s4 head_ats do not sum to attn_at";
pub const NAME_S4_LEGACY_OEND: &str = "s4 legacy R-S receiver door refuses an O_end site";
pub const NAME_S4_READ_ORACLE: &str = "s4 receiver read by a consumer in the wrong oracle";
pub const NAME_S4_READ_TWICE: &str = "s4 receiver mask read twice";
pub const NAME_S4_READ_UNSTAGED: &str = "s4 receiver read without a staged receiver";
pub const NAME_S4_READ_UNREAD: &str = "s4 staged receiver never read";
pub const NAME_S4_STAGE_DUP: &str = "s4 two receivers stage the same mask home";
pub const NAME_S4_STAGE_LAYER: &str = "s4 receiver staged on another layer";
/// `S4-05`: the `HeadXHand` claim differs from the claim layer 15 was handed.
pub const NAME_S4_HEADX_CLAIM: &str = "s4 head x hand differs from the layer 15 x3 claim";
/// `S4-05`: the `HeadXHand` is for a layer outside `0..16`.
pub const NAME_S4_HEADX_LAYER: &str = "s4 head x hand is for a layer outside 0..16";
/// `S4-05`: layer 15 at `0xF6` got no `HeadXHand`.
pub const NAME_S4_HEADX_MISSING: &str = "s4 layer 15 has no head x hand at exact 0xF6";
pub const NAME_S4_KAPPA_ZERO: &str = "s4 receiver with zero kappa carries no mask";

/// Named refusal returned by RLD, F-1 `wo`, and SinkG masked IP verifiers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RldRefusal {
    /// S4 reader refusal: a fixed name plus the context.
    S4 { name: &'static str, why: String },
    KindMismatch { expected: RldKind, got: RldKind },
    Shape(String),
    RoundLen { round: usize, expected: usize, got: usize },
    RoundSum { round: usize },
    EpsZero,
    KappaZero { atom_idx: usize },
    DuplicateAtomMask { rs_group: u32 },
    MaskTerm(String),
    CoordSlice(String),
    Contract(String),
    ReqFracOrder { head: usize },
    WoShape(String),
    WoKappaZero { head: usize, slot: usize },
    WoDuplicateMask { rs_group: u32 },
    SinkGShape(String),
    SinkGRoundSum { round: usize },
    SinkGKappaZero,
    SinkGEpsZero,
    SinkGDuplicateMask { rs_group: u32 },
}

impl RldRefusal {
    pub const fn name(&self) -> &'static str {
        match self {
            Self::S4 { name, .. } => name,
            Self::KindMismatch { .. } => NAME_T39B_RLD_KIND,
            Self::Shape(_) => NAME_T39B_RLD_SHAPE,
            Self::RoundLen { .. } => NAME_T39B_RLD_ROUND_LEN,
            Self::RoundSum { .. } => NAME_T39B_RLD_ROUND_SUM,
            Self::EpsZero => NAME_T39B_RLD_EPS_ZERO,
            Self::KappaZero { .. } => NAME_T39B_RLD_KAPPA_ZERO,
            Self::DuplicateAtomMask { .. } => NAME_T39B_RLD_DUP_MASK,
            Self::MaskTerm(_) => NAME_T39B_RLD_MASK_TERM,
            Self::CoordSlice(_) => NAME_T39B_RLD_COORD_SLICE,
            Self::Contract(_) => NAME_T39B_RLD_CONTRACT,
            Self::ReqFracOrder { .. } => NAME_T39B_REQ_FRAC_ORDER,
            Self::WoShape(_) => NAME_T39B_WO_SHAPE,
            Self::WoKappaZero { .. } => NAME_T39B_WO_KAPPA_ZERO,
            Self::WoDuplicateMask { .. } => NAME_T39B_WO_DUP_MASK,
            Self::SinkGShape(_) => NAME_T39B_SINKG_SHAPE,
            Self::SinkGRoundSum { .. } => NAME_T39B_SINKG_ROUND_SUM,
            Self::SinkGKappaZero => NAME_T39B_SINKG_KAPPA_ZERO,
            Self::SinkGEpsZero => NAME_T39B_SINKG_EPS_ZERO,
            Self::SinkGDuplicateMask { .. } => NAME_T39B_SINKG_DUP_MASK,
        }
    }
}

impl core::fmt::Display for RldRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape(m)
            | Self::MaskTerm(m)
            | Self::CoordSlice(m)
            | Self::Contract(m)
            | Self::WoShape(m)
            | Self::SinkGShape(m) => {
                write!(f, "{}: {m}", self.name())
            }
            Self::S4 { name, why } => write!(f, "{name}: {why}"),
            Self::RoundSum { round } | Self::SinkGRoundSum { round } => {
                write!(f, "{} (round {round})", self.name())
            }
            Self::DuplicateAtomMask { rs_group }
            | Self::WoDuplicateMask { rs_group }
            | Self::SinkGDuplicateMask { rs_group } => {
                write!(f, "{} (q={rs_group})", self.name())
            }
            _ => f.write_str(self.name()),
        }
    }
}

impl std::error::Error for RldRefusal {}

// -----------------------------------------------------------------------------
// Typed C6 masked-incoming receiver and X7 masked receiver contracts
// -----------------------------------------------------------------------------

/// Live C6 upstream consumer families, including RLD18 requant `z -> av_mm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum C6ConsumerSite {
    /// `X3` cast `w` -> `verify_split_sum_claim` -> `x2_batch` ONLY (never `m_c_claim`).
    X3SplitToX2Batch,
    /// `MLP_OUT` cast `w` -> `down` weight DS.
    MlpOutToDownDs,
    /// `H` (`B1`) cast `w` -> `swiglu`.
    HToSwiglu,
    /// `GATE` cast `w` -> `gate` weight DS.
    GateToGateDs,
    /// `NORMED` cast `w` -> `normed_wide_join` / `mlp_norm`.
    NormedToNormedJoinOrNorm,
    /// `X2` cast `w` -> `verify_split_sum_claim` -> `x_batch` ONLY (never `attn`).
    X2SplitToXBatch,
    /// RLD18 `Req(h)` raised `z` final -> `av_mm(h)`.
    ReqWoZToAvMm(usize),
    /// `Q_ROPED(h)` cast `w` -> `q_rope(h)`.
    QToQRope(usize),
    /// `K(g)` cast `w` -> `k_rope(g)`.
    KToKRope(usize),
    /// `V(g)` cast `w` -> `wv_mm[g]` (`V4Site::Wv`, `attn/sound.rs:1470-1486`): `v_batch(g)` runs
    /// BEFORE `v_cast(V, g)`, and `v_cast(V, g)` hands `v_pre_claim` to the weight DS of `wv_mm[g]`
    /// that closes in `O_end`. Renamed from `VToVBatch` (S4_W0, `S4-04`).
    VToWvDs(usize),
    /// `N1_WIDE` cast `w` -> `n1_norm`.
    N1ToN1Norm,
    /// `S4-01` (`X3` split, branch `m_at`): the `M_c` branch of the `X3` cast -> the layer `X7` BF16 IP DS
    /// (`O_l`). Its mask `m_{X3, m_c}` is the layer `R-S` group `Q_S401_MAT_RS` (1 reader).
    X3SplitToMlpOutX7,
    /// `S4-01` (`X2` split, branch `head_ats[h]`): the head-`h` branch of the `X2` cast -> `wo_mm[h]`
    /// (`O_end`). Its mask `m_{X2, h}` is `"splits"` `q = 32 l + h` (1 reader).
    X2SplitToWoDs(usize),
    /// `S4-05` (`HeadXHand`): the masked `A_x` claim of `head_norm` -> the layer 15 `X7` BF16 IP DS (`O_l`).
    /// Its mask `m_x` is the layer `R-S` group `Q_HEAD_X_L15` (1 reader); `Q_M_X_NORM` stays unread at `0xF6`.
    HeadXToL15X7,
}

/// Oracle that closes the consumer of a C6 site (and so homes the single-reader mask `m_w`).
/// `Z-GKR E-1`: RLD never reads its own `m_w`, so the home is the consumer's oracle (`S4-04`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C6Home {
    /// `ORACLE_LAYER_MAIN` (1): the mask is a Layer `R-S` scalar group.
    LayerMain,
    /// `ORACLE_BOUNDARY` (6): a Class-C weight DS closing in `O_end`; the mask is an `O_end` scalar group.
    OEnd,
}

impl C6ConsumerSite {
    /// Where the consumer of this site closes: `MlpOutToDownDs` (`down`), `GateToGateDs`
    /// (`gate_mm`) and `VToWvDs(g)` (`wv_mm[g]`) close in `O_end`; every other site in `O_l`.
    pub const fn home(self) -> C6Home {
        match self {
            Self::MlpOutToDownDs | Self::GateToGateDs | Self::VToWvDs(_) | Self::X2SplitToWoDs(_) => C6Home::OEnd,
            _ => C6Home::LayerMain,
        }
    }

    /// `O_end` scalar group `q` of the mask of this site on `layer` at `0xF6`
    /// (`mask_slot.rs`: `"splits"` `q = 512 + l` and `q = 32 l + h`, tail band `q = 1409 + l` and `q = 1425 + 8 l + g`).
    /// `None` for `O_l`-homed sites and for `layer >= 16` or `g >= 8`.
    pub const fn o_end_q(self, layer: u32) -> Option<u64> {
        use crate::skel::mask_slot::{
            OEND_T39B_HEADS, OEND_T39B_KV_HEADS, OEND_T39B_LAYERS, q_splits_head_at, q_splits_mlp_out_to_down,
            q_v6_gate_to_gate, q_v6_v_to_wv,
        };
        if layer as u64 >= OEND_T39B_LAYERS {
            return None;
        }
        match self {
            Self::MlpOutToDownDs => Some(q_splits_mlp_out_to_down(layer as u64)),
            Self::GateToGateDs => Some(q_v6_gate_to_gate(layer as u64)),
            Self::VToWvDs(g) if (g as u64) < OEND_T39B_KV_HEADS => Some(q_v6_v_to_wv(layer as u64, g as u64)),
            Self::X2SplitToWoDs(h) if (h as u64) < OEND_T39B_HEADS => Some(q_splits_head_at(layer as u64, h as u64)),
            _ => None,
        }
    }
}

/// `O_end` (oracle 6) scalar-group home term at exact `0xF6` for `O_end` group `q` (`"splits"`
/// `q = 0..=527` or the tail band `q = 1409..=1552`): 4-cell group at `MSC_SLOT_OFFSET + rel`,
/// `log_size = 2`, point `[z1, z2]`, coefficient `coef * (1 + X)(1 + X^2)`. The oracle-6 twin of
/// [`r_s_scalar_term`]. `None` for any other statement byte, a `q` outside the `0xF6` space, or a
/// non-invertible point.
pub fn o_end_scalar_term<C: ChallengeField>(stmt: u8, q: u64, coef: C) -> Option<LinTerm<C>> {
    let rel = crate::skel::mask_slot::oend_v6_scal_rel_cell(stmt, q, 0).ok()?;
    let one = C::one();
    let x = C::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse()?;
    let z2 = x2 * (one + x2).inverse()?;
    let tail = (one + x) * (one + x2);
    Some(LinTerm {
        oracle: crate::fasr_next::msc::ORACLE_BOUNDARY,
        offset: crate::fasr_next::c2p::msc::MSC_SLOT_OFFSET + rel,
        log_size: 2,
        point: vec![z1, z2],
        coef: coef * tail,
    })
}

/// Typed masked-incoming receiver claim handed from S3 (`RLD18`,
/// `RLD23`, `GATE`, or `B1`) to one live C6 upstream consumer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct C6MaskedReceiver<C> {
    pub layer: u32,
    pub site: C6ConsumerSite,
    pub cast_idx: usize,
    /// Evaluation point `rho` of the producing consumer.
    pub point: Vec<C>,
    /// Masked value `w~(rho) + kappa * m_w` (never clear `w~(rho)`).
    pub w_hat: C,
    /// Non-zero raising coefficient `kappa` (with any linear scale folded in).
    pub kappa: C,
    /// Single-reader `R-S` scalar group `q` holding `m_w`.
    pub mask_rs_group: u32,
}

impl<C: ChallengeField> C6MaskedReceiver<C> {
    /// Build the single-reader `R-S` closing term for a masked consumer running `n_consumer`
    /// rounds with batch challenge `eps_consumer` and linear claim weight `weight`.
    ///
    /// Adds `(eps_consumer * 2^(-n_consumer) * weight * self.kappa) * [m_w]` to the consumer's `SIGMA`.
    ///
    /// LEGACY door (oracle 1, Layer `R-S` group `mask_rs_group`). A site that closes in `O_end` (see
    /// [`C6ConsumerSite::home`]) is REFUSED by name ([`NAME_S4_LEGACY_OEND`], `S4_WA`): its mask has no
    /// `R-S` group, so a read through this door is the cross-oracle bug of `T39B_W1_VERIFIER`. Use
    /// [`Self::sigma_receiver_term_oracle`].
    pub fn sigma_receiver_term(
        &self,
        log_n: u32,
        eps_consumer: C,
        n_consumer: usize,
        weight: C,
    ) -> Result<LinTerm<C>, RldRefusal> {
        if self.site.home() == C6Home::OEnd {
            return Err(RldRefusal::S4 {
                name: NAME_S4_LEGACY_OEND,
                why: format!("{:?} layer {}", self.site, self.layer),
            });
        }
        let coef = eps_consumer * pow2::<C>(-(n_consumer as i64)) * weight * self.kappa;
        r_s_scalar_term(log_n, self.mask_rs_group as u64, coef)
            .ok_or_else(|| RldRefusal::MaskTerm(format!("C6 receiver q={}", self.mask_rs_group)))
    }

    /// Oracle-aware single-reader closing term (`S4_W0`): `O_l` sites read the Layer `R-S` group
    /// `mask_rs_group` (as [`Self::sigma_receiver_term`]); `O_end` sites read the `O_end` group
    /// [`C6ConsumerSite::o_end_q`] of `(site, layer)` at exact `0xF6` (`stmt`).
    pub fn sigma_receiver_term_oracle(
        &self,
        stmt: u8,
        log_n: u32,
        eps_consumer: C,
        n_consumer: usize,
        weight: C,
    ) -> Result<LinTerm<C>, RldRefusal> {
        let coef = eps_consumer * pow2::<C>(-(n_consumer as i64)) * weight * self.kappa;
        match self.site.home() {
            C6Home::LayerMain => r_s_scalar_term(log_n, self.mask_rs_group as u64, coef)
                .ok_or_else(|| RldRefusal::MaskTerm(format!("C6 receiver q={}", self.mask_rs_group))),
            C6Home::OEnd => {
                let q = self.site.o_end_q(self.layer).ok_or_else(|| {
                    RldRefusal::MaskTerm(format!("C6 receiver {:?} layer {}: no O_end home", self.site, self.layer))
                })?;
                o_end_scalar_term(stmt, q, coef).ok_or_else(|| {
                    RldRefusal::MaskTerm(format!("C6 receiver {:?} O_end q={q} outside exact 0xF6", self.site))
                })
            }
        }
    }

    /// Residual branch of a split sum: given the masked incoming `w_hat = (a + b) + kappa * m_w` and the
    /// wire branch `other_val` (`m_at` or `attn_at`, which carries its OWN mask, see [`Self::split_x3`] and
    /// [`Self::split_x2`]), forwards `b_hat = w_hat - other_val` to the residual consumer. It is correct only
    /// when `other_val` is masked by the part of `m_w` the other consumers read; a clear `other_val` leaves
    /// the full `m_w` in `b_hat` and the consumer closing fails. Use the 2 split fns, not this one.
    pub fn split_sum_passthrough(&self, other_branch_val: C) -> Self {
        Self {
            layer: self.layer,
            site: self.site,
            cast_idx: self.cast_idx,
            point: self.point.clone(),
            w_hat: self.w_hat - other_branch_val,
            kappa: self.kappa,
            mask_rs_group: self.mask_rs_group,
        }
    }
}

impl<C: ChallengeField> C6MaskedReceiver<C> {
    /// The `(oracle, q)` mask home this receiver reads: `O_l` sites read the Layer `R-S` group
    /// `mask_rs_group` (oracle 1); `O_end` sites read [`C6ConsumerSite::o_end_q`] (oracle 6).
    pub fn home_key(&self) -> Result<(u32, u64), RldRefusal> {
        match self.site.home() {
            C6Home::LayerMain => Ok((crate::den_stack::ORACLE_LAYER_MAIN_ID, u64::from(self.mask_rs_group))),
            C6Home::OEnd => self
                .site
                .o_end_q(self.layer)
                .map(|q| (crate::fasr_next::msc::ORACLE_BOUNDARY, q))
                .ok_or_else(|| {
                    RldRefusal::MaskTerm(format!("C6 receiver {:?} layer {}: no O_end home", self.site, self.layer))
                }),
        }
    }

    /// `S4-01` `X3` split at exact `0xF6` (`Z-GKR E-1`, 0 added wire bytes). `self` is the `RLD23` `X3`
    /// receiver `w_hat = (X2 + M_c)(rho) + kappa (m_{X3,x2} + m_{X3,m_c})`, `m_at_hat` the wire `m_at =
    /// M_c(rho) + kappa m_{X3,m_c}`. Returns `(x2_branch, mc_branch)`:
    /// - `x2_branch`: site `X3SplitToX2Batch`, `w_hat - m_at_hat = X2(rho) + kappa m_{X3,x2}`, mask
    ///   `m_{X3,x2}` = the atom's own `R-S` group (read once by `x2_batch`);
    /// - `mc_branch`: site `X3SplitToMlpOutX7`, `m_at_hat`, mask `m_{X3,m_c}` = `Q_S401_MAT_RS` of the
    ///   layer (read once by the layer's `X7` BF16 IP DS).
    pub fn split_x3(&self, stmt: u8, m_at_hat: C) -> Result<(Self, Self), RldRefusal> {
        self.split_gate(stmt, C6ConsumerSite::X3SplitToX2Batch)?;
        if self.layer >= 16 {
            return Err(s4_err(NAME_S4_SPLIT_LAYER, format!("layer {}", self.layer)));
        }
        let q_mat = crate::fasr_next::t39b_plan::q_s401_mat_rs_at(stmt, self.layer as usize);
        let x2 = self.split_sum_passthrough(m_at_hat);
        let mc = Self {
            layer: self.layer,
            site: C6ConsumerSite::X3SplitToMlpOutX7,
            cast_idx: self.cast_idx,
            point: self.point.clone(),
            w_hat: m_at_hat,
            kappa: self.kappa,
            mask_rs_group: q_mat,
        };
        Ok((x2, mc))
    }

    /// `S4-01` `X2` split at exact `0xF6`. `self` is the `RLD23` `X2` receiver (`w_hat = (X + sum_h Attn_h)
    /// (rho) + kappa (m_{X2,O_l} + sum_h m_{X2,h})`), `attn_at_hat` the wire `attn_at`, `head_ats` the 32 wire
    /// `head_ats[h] = Attn_h(rho) + kappa m_{X2,h}`. Refuses a head count other than 32 and `sum_h
    /// head_ats[h] != attn_at_hat` by name (the `verify_split_sum_n` rule, kept here so the reader never sees a
    /// split that does not add up). Returns `(x_branch, heads)`:
    /// - `x_branch`: site `X2SplitToXBatch`, `w_hat - attn_at_hat`, mask `m_{X2,O_l}` (`R-S`, read once by `x_batch`);
    /// - `heads[h]`: site `X2SplitToWoDs(h)`, `head_ats[h]`, mask `m_{X2,h}` at `"splits"` `q = 32 l + h` (`O_end`,
    ///   read once by `wo_mm[h]`).
    pub fn split_x2(&self, stmt: u8, attn_at_hat: C, head_ats: &[C]) -> Result<(Self, Vec<Self>), RldRefusal> {
        self.split_gate(stmt, C6ConsumerSite::X2SplitToXBatch)?;
        if self.layer >= 16 {
            return Err(s4_err(NAME_S4_SPLIT_LAYER, format!("layer {}", self.layer)));
        }
        if head_ats.len() != crate::skel::mask_slot::OEND_T39B_HEADS as usize {
            return Err(s4_err(NAME_S4_HEAD_COUNT, format!("{} head_ats", head_ats.len())));
        }
        if head_ats.iter().fold(C::zero(), |a, &v| a + v) != attn_at_hat {
            return Err(s4_err(NAME_S4_HEAD_SUM, format!("layer {}", self.layer)));
        }
        let x = self.split_sum_passthrough(attn_at_hat);
        let heads = head_ats
            .iter()
            .enumerate()
            .map(|(h, &v)| Self {
                layer: self.layer,
                site: C6ConsumerSite::X2SplitToWoDs(h),
                cast_idx: self.cast_idx,
                point: self.point.clone(),
                w_hat: v,
                kappa: self.kappa,
                // informational: the home of an `O_end` site is `o_end_q`, never an `R-S` group.
                mask_rs_group: crate::skel::mask_slot::q_splits_head_at(u64::from(self.layer), h as u64) as u32,
            })
            .collect();
        Ok((x, heads))
    }

    fn split_gate(&self, stmt: u8, want: C6ConsumerSite) -> Result<(), RldRefusal> {
        if !zkml_verifier::fasr_next::is_v6zk(stmt) {
            return Err(s4_err(NAME_S4_SPLIT_STMT, format!("stmt {stmt:#04x}")));
        }
        if self.site != want {
            return Err(s4_err(NAME_S4_SPLIT_SITE, format!("{:?}, want {want:?}", self.site)));
        }
        if self.kappa.is_zero() {
            return Err(s4_err(NAME_S4_KAPPA_ZERO, format!("{:?} layer {}", self.site, self.layer)));
        }
        Ok(())
    }
}

fn s4_err(name: &'static str, why: String) -> RldRefusal {
    RldRefusal::S4 { name, why }
}

/// Per-layer reader ledger (`S4_WA`): every staged receiver is read exactly ONCE, by a consumer that
/// closes in the oracle that homes its mask. The test and production readers both go through it, so
/// the ZM-7 1-reader rule and the 0-cross-oracle rule of `S4-01` / `S4-04` / `S4-05` are checked at the
/// reader, not only by the planner census.
#[derive(Clone, Debug)]
pub struct ReaderLedger {
    stmt: u8,
    layer: u32,
    homes: BTreeMap<(u32, u64), (C6ConsumerSite, usize)>,
}

impl ReaderLedger {
    pub fn new(stmt: u8, layer: u32) -> Self {
        Self { stmt, layer, homes: BTreeMap::new() }
    }

    /// Register a receiver. Refuses another layer, a zero `kappa` and a home another receiver already took.
    pub fn stage<C: ChallengeField>(&mut self, r: &C6MaskedReceiver<C>) -> Result<(), RldRefusal> {
        if r.layer != self.layer {
            return Err(s4_err(NAME_S4_STAGE_LAYER, format!("receiver layer {}, ledger layer {}", r.layer, self.layer)));
        }
        if r.kappa.is_zero() {
            return Err(s4_err(NAME_S4_KAPPA_ZERO, format!("{:?}", r.site)));
        }
        let key = r.home_key()?;
        if self.homes.insert(key, (r.site, 0)).is_some() {
            return Err(s4_err(NAME_S4_STAGE_DUP, format!("oracle {} q {} ({:?})", key.0, key.1, r.site)));
        }
        Ok(())
    }

    /// The read: `consumer` is the oracle where the consumer closes. Refuses an unstaged receiver, a
    /// consumer in the other oracle, and a second read, all by name; else returns the closing term.
    pub fn read<C: ChallengeField>(
        &mut self,
        r: &C6MaskedReceiver<C>,
        consumer: C6Home,
        log_n: u32,
        eps_consumer: C,
        n_consumer: usize,
        weight: C,
    ) -> Result<LinTerm<C>, RldRefusal> {
        let key = r.home_key()?;
        let Some(entry) = self.homes.get_mut(&key) else {
            return Err(s4_err(NAME_S4_READ_UNSTAGED, format!("{:?} oracle {} q {}", r.site, key.0, key.1)));
        };
        if entry.0 != r.site {
            return Err(s4_err(NAME_S4_READ_UNSTAGED, format!("{:?} is not the staged {:?}", r.site, entry.0)));
        }
        if consumer != r.site.home() {
            return Err(s4_err(
                NAME_S4_READ_ORACLE,
                format!("{:?} homes in {:?}, consumer closes in {consumer:?}", r.site, r.site.home()),
            ));
        }
        if entry.1 >= 1 {
            return Err(s4_err(NAME_S4_READ_TWICE, format!("{:?} oracle {} q {}", r.site, key.0, key.1)));
        }
        entry.1 += 1;
        r.sigma_receiver_term_oracle(self.stmt, log_n, eps_consumer, n_consumer, weight)
    }

    /// Every staged receiver was read exactly once.
    pub fn finish(&self) -> Result<(), RldRefusal> {
        for (&(o, q), &(site, n)) in &self.homes {
            if n != 1 {
                return Err(s4_err(NAME_S4_READ_UNREAD, format!("{site:?} oracle {o} q {q} read {n} times")));
            }
        }
        Ok(())
    }

    /// `(oracle, q) -> reads`, for census tests.
    pub fn reads(&self) -> impl Iterator<Item = ((u32, u64), usize)> + '_ {
        self.homes.iter().map(|(&k, &(_, n))| (k, n))
    }
}

pub type S4Recv = C6MaskedReceiver<crate::goldilocks::Ext>;

pub const NAME_S4_NOT_STAGED: &str = "s4 exact 0xF6: a split, batch or weight DS site has no staged receiver";
/// Exact `0xF6` with the strict switch armed: a split or weight DS hook has no current layer.
pub const NAME_S4_NO_LAYER: &str = "s4 exact 0xF6: a split or weight DS hook has no current layer";

thread_local! {
    static S4_STRICT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Arm or clear the fail-closed switch of the S4 seams (the verifier scope sets it at exact `0xF6`).
pub fn s4_set_strict(on: bool) {
    S4_STRICT.with(|c| c.set(on));
}

/// Is the fail-closed switch armed on this thread?
pub fn s4_strict() -> bool {
    S4_STRICT.with(|c| c.get())
}

/// The fail-closed rule of every "nothing staged" seam: `Ok` unless the switch is armed AND `stmt` is exact
/// `0xF6`, where it is [`NAME_S4_NOT_STAGED`]. `what` names the seam in the refusal text.
pub fn s4_unstaged(stmt: u8, what: &str) -> Result<(), RldRefusal> {
    if s4_strict() && zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Err(s4_err(NAME_S4_NOT_STAGED, what.to_string()));
    }
    Ok(())
}

/// The fail-closed rule of a hook with no current layer: `Some(layer)` as given, `None` is `Ok(None)` (inert)
/// unless the switch is armed AND `stmt` is exact `0xF6` ([`NAME_S4_NO_LAYER`]).
pub fn s4_layer_or_refuse(stmt: u8, layer: Option<u32>, what: &str) -> Result<Option<u32>, RldRefusal> {
    if layer.is_none() && s4_strict() && zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Err(s4_err(NAME_S4_NO_LAYER, what.to_string()));
    }
    Ok(layer)
}

thread_local! {
    static S4_STAGE: std::cell::RefCell<BTreeMap<(u32, C6ConsumerSite), S4Recv>> =
        const { std::cell::RefCell::new(BTreeMap::new()) };
}

/// Production seam: the T39b section verifier stages every C6 receiver the RLD verifiers produced for a
/// layer; the consumers ([`s4_take_receiver`]) take each exactly once. Inert unless a caller stages.
pub fn s4_stage_receiver(r: S4Recv) -> Result<(), RldRefusal> {
    S4_STAGE.with(|m| {
        let mut m = m.borrow_mut();
        let key = (r.layer, r.site);
        if m.contains_key(&key) {
            return Err(s4_err(NAME_S4_STAGE_DUP, format!("{:?} layer {}", r.site, r.layer)));
        }
        if r.kappa == <crate::goldilocks::Ext as ark_ff::Zero>::zero() {
            return Err(s4_err(NAME_S4_KAPPA_ZERO, format!("{:?} layer {}", r.site, r.layer)));
        }
        m.insert(key, r);
        S4_COUNTS.with(|c| c.set((c.get().0 + 1, c.get().1)));
        Ok(())
    })
}

/// Take (and so read once) the staged receiver of `(layer, site)`. `None` when nothing was staged.
pub fn s4_take_receiver(layer: u32, site: C6ConsumerSite) -> Option<S4Recv> {
    let r = S4_STAGE.with(|m| m.borrow_mut().remove(&(layer, site)));
    if r.is_some() {
        S4_COUNTS.with(|c| c.set((c.get().0, c.get().1 + 1)));
    }
    r
}

/// Strict exact `0xF6` end: the proof staged no C6 receiver (the T39b section never ran).
pub const NAME_S4_STAGED_ZERO: &str = "s4 exact 0xF6: no C6 receiver was staged";
/// Strict exact `0xF6` end: the staged and taken receiver counts differ.
pub const NAME_S4_COUNT_MISMATCH: &str = "s4 exact 0xF6: staged and taken receiver counts differ";
/// A consumer took a staged receiver whose value is not the consumer's own claim value.
pub const NAME_S4_CLAIM_VALUE: &str = "s4 staged receiver value differs from the consumer claim";

thread_local! {
    /// `(staged, taken)` receivers since the last [`s4_reset`] or [`s4_end_check`].
    static S4_COUNTS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// `(staged, taken)` receiver counts of this thread since the last reset or end check.
pub fn s4_counts() -> (u64, u64) {
    S4_COUNTS.with(|c| c.get())
}

/// End of proof: a staged receiver no consumer took is refused by name. With the switch armed
/// (exact `0xF6`) it also needs `staged > 0` and `staged == taken`. Resets the stage and counts.
pub fn s4_end_check() -> Result<(), RldRefusal> {
    S4_BATCH.with(|b| b.borrow_mut().clear());
    let (staged, taken) = S4_COUNTS.with(|c| c.replace((0, 0)));
    S4_STAGE.with(|m| {
        let mut m = m.borrow_mut();
        let left: Vec<_> = m.keys().copied().collect();
        m.clear();
        match left.first() {
            None => Ok(()),
            Some(&(l, site)) => Err(s4_err(NAME_S4_READ_UNREAD, format!("{} receivers left, first {site:?} layer {l}", left.len()))),
        }
    })?;
    if s4_strict() {
        eprintln!("[S4_COUNTERS] staged={staged} taken={taken}");
        if staged == 0 {
            return Err(s4_err(NAME_S4_STAGED_ZERO, format!("staged={staged} taken={taken}")));
        }
        if staged != taken {
            return Err(s4_err(NAME_S4_COUNT_MISMATCH, format!("staged={staged} taken={taken}")));
        }
    }
    Ok(())
}

/// Consumer read of the staged receiver of `(layer, site)` by the value of the consumer's own claim.
/// `Ok(None)` when nothing is staged and [`s4_unstaged`] is inert; refused by name when nothing is
/// staged under the armed switch at exact `0xF6`, and when the value differs (a missing or wrong `s`).
pub fn s4_take_checked(
    stmt: u8,
    layer: u32,
    site: C6ConsumerSite,
    claim_value: crate::goldilocks::Ext,
) -> Result<Option<S4Recv>, RldRefusal> {
    let Some(r) = s4_take_receiver(layer, site) else {
        s4_unstaged(stmt, &format!("{site:?} layer {layer}"))?;
        return Ok(None);
    };
    if r.w_hat != claim_value {
        return Err(s4_err(NAME_S4_CLAIM_VALUE, format!("{site:?} layer {layer}")));
    }
    Ok(Some(r))
}

/// Clear the batch ledger only (a verifier scope entering: the receiver stage is kept).
pub fn s4_clear_batch() {
    S4_BATCH.with(|b| b.borrow_mut().clear());
}

/// Number of receivers staged on this thread (tests, scope leftovers).
pub fn s4_staged_len() -> usize {
    S4_STAGE.with(|m| m.borrow().len())
}

/// Drop every staged receiver (new proof, tests).
pub fn s4_reset() {
    S4_BATCH.with(|b| b.borrow_mut().clear());
    S4_STAGE.with(|m| m.borrow_mut().clear());
    S4_COUNTS.with(|c| c.set((0, 0)));
}

/// A staged receiver of a batch unit (`x2_batch`, `x_batch`) names a value and point that no input of the unit has.
pub const NAME_S4_BATCH_UNMATCHED: &str = "s4 staged receiver matches no input of its batch unit";

thread_local! {
    /// `(layer, place) -> [(receiver, alpha^i)]` of the batch closings that read a staged `O_l` receiver
    /// (`E1`, public values only: no Secret). Cleared by [`s4_reset`] and [`s4_end_check`].
    static S4_BATCH: std::cell::RefCell<BTreeMap<(u32, usize), Vec<(S4Recv, crate::goldilocks::Ext)>>> =
        const { std::cell::RefCell::new(BTreeMap::new()) };
}

/// The C6 site whose masked branch the batch unit `site` (a `batch_at` call name) reads, if any.
pub fn s4_batch_site(site: &str) -> Option<C6ConsumerSite> {
    match site {
        "x2_batch" => Some(C6ConsumerSite::X3SplitToX2Batch),
        "x_batch" => Some(C6ConsumerSite::X2SplitToXBatch),
        _ => None,
    }
}

pub fn s4_note_batch(
    stmt: u8,
    site: &str,
    layer: u32,
    place: usize,
    claims: &[crate::matmul::EvalClaim<crate::goldilocks::Ext>],
    ins: &[(crate::goldilocks::Ext, crate::goldilocks::Ext)],
) -> Result<(), RldRefusal> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(());
    }
    let Some(cs) = s4_batch_site(site) else { return Ok(()) };
    let Some(r) = s4_take_receiver(layer, cs) else {
        return s4_unstaged(stmt, &format!("{cs:?} layer {layer} (batch {site})"));
    };
    if claims.len() != ins.len() {
        return Err(s4_err(NAME_S4_BATCH_UNMATCHED, format!("{cs:?} layer {layer}: {} claims, {} inputs", claims.len(), ins.len())));
    }
    let hit = (0..claims.len()).find(|&i| ins[i].0 == r.w_hat && claims[i].point == r.point);
    let Some(i) = hit else {
        return Err(s4_err(NAME_S4_BATCH_UNMATCHED, format!("{cs:?} layer {layer} place {place}")));
    };
    let w = ins[i].1;
    S4_BATCH.with(|b| b.borrow_mut().entry((layer, place)).or_default().push((r, w)));
    Ok(())
}

/// The C6 site the port unit `unit` reads; `idx` is its head (or kv group) index among the units of
/// that name in the layer. The 2 batch units read through [`s4_note_batch`].
pub fn s4_unit_site(unit: &str, idx: usize) -> Option<C6ConsumerSite> {
    use C6ConsumerSite as S;
    match unit {
        "n1_norm" => Some(S::N1ToN1Norm),
        "normed_wide_join" | "mlp_norm" => Some(S::NormedToNormedJoinOrNorm),
        "swiglu" => Some(S::HToSwiglu),
        "q_rope" if idx < RLD18_REQS => Some(S::QToQRope(idx)),
        "k_rope" if idx < 8 => Some(S::KToKRope(idx)),
        "av_mm" if idx < RLD18_REQS => Some(S::ReqWoZToAvMm(idx)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn s4_note_unit(
    stmt: u8,
    unit: &str,
    idx: usize,
    layer: u32,
    place: usize,
    claims: &[crate::matmul::EvalClaim<crate::goldilocks::Ext>],
    ins: &[(crate::goldilocks::Ext, crate::goldilocks::Ext)],
) -> Result<usize, RldRefusal> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(0);
    }
    let Some(cs) = s4_unit_site(unit, idx) else { return Ok(0) };
    let either = cs == C6ConsumerSite::NormedToNormedJoinOrNorm;
    let Some(r) = S4_STAGE.with(|m| m.borrow().get(&(layer, cs)).cloned()) else {
        if either {
            return Ok(0);
        }
        s4_unstaged(stmt, &format!("{cs:?} layer {layer} (unit {unit})"))?;
        return Ok(0);
    };
    if claims.len() != ins.len() {
        return Err(s4_err(NAME_S4_BATCH_UNMATCHED, format!("{cs:?} layer {layer}: {} claims, {} inputs", claims.len(), ins.len())));
    }
    let Some(i) = (0..claims.len()).find(|&i| ins[i].0 == r.w_hat && claims[i].point == r.point) else {
        if either {
            return Ok(0);
        }
        return Err(s4_err(NAME_S4_BATCH_UNMATCHED, format!("{cs:?} layer {layer} unit {unit} place {place}")));
    };
    let r = s4_take_receiver(layer, cs).ok_or_else(|| s4_err(NAME_S4_READ_UNSTAGED, format!("{cs:?} layer {layer}")))?;
    let w = ins[i].1;
    S4_BATCH.with(|b| b.borrow_mut().entry((layer, place)).or_default().push((r, w)));
    Ok(1)
}

/// The receivers read by the batch closing at `(layer, place)`, with `alpha^i`. Empty when none.
pub fn s4_batch_terms(layer: u32, place: usize) -> Vec<(S4Recv, crate::goldilocks::Ext)> {
    S4_BATCH.with(|b| b.borrow().get(&(layer, place)).cloned().unwrap_or_default())
}

/// Every `(place, [(receiver, weight)])` of `layer` in the batch ledger, in place order.
pub fn s4_batch_places(layer: u32) -> Vec<(usize, Vec<(S4Recv, crate::goldilocks::Ext)>)> {
    S4_BATCH.with(|b| b.borrow().range((layer, 0)..=(layer, usize::MAX)).map(|(&(_, p), v)| (p, v.clone())).collect())
}

/// `S4-05` layer hook: at exact `0xF6` stage the `HeadXHand` of `head_norm` as the `HeadXToL15X7` receiver of
/// layer 15 (read once, from `Q_HEAD_X_L15`, by the layer 15 `X7` BF16 IP DS). `claim_point` and `claim_value`
/// are the `x3_claim` the layer verifier was handed: they must equal the hand (`point`, `a_x`). `hand` is
/// `None` for every layer but the last; a hand on a layer `>= 16`, and a missing hand on layer 15, are refused
/// by name (a model of fewer layers gives the hand to its last layer). Inert off `0xF6`.
pub fn s4_stage_head_x(
    stmt: u8,
    layer: u32,
    hand: Option<(&[crate::goldilocks::Ext], crate::goldilocks::Ext, crate::goldilocks::Ext)>,
    claim_point: &[crate::goldilocks::Ext],
    claim_value: crate::goldilocks::Ext,
) -> Result<(), RldRefusal> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(());
    }
    match (layer, hand) {
        (15, None) => Err(s4_err(NAME_S4_HEADX_MISSING, "layer 15".into())),
        (l, Some(_)) if l >= 16 => Err(s4_err(NAME_S4_HEADX_LAYER, format!("layer {l}"))),
        (_, None) => Ok(()),
        (_, Some((point, a_x, kappa_x))) => {
            if point != claim_point || a_x != claim_value {
                return Err(s4_err(NAME_S4_HEADX_CLAIM, "point or value".into()));
            }
            s4_stage_receiver(C6MaskedReceiver {
                layer,
                site: C6ConsumerSite::HeadXToL15X7,
                cast_idx: 0,
                point: point.to_vec(),
                w_hat: a_x,
                kappa: kappa_x,
                mask_rs_group: crate::fasr_next::t39b_plan::q_head_x_l15_at(stmt),
            })
        }
    }
}

/// `S4-01` layer hook, `X3`: replace the staged `X3SplitToX2Batch` receiver of `layer` by its 2 branches.
/// Inert (`Ok`) when nothing is staged or off exact `0xF6`.
pub fn s4_split_staged_x3(stmt: u8, layer: u32, m_at_hat: crate::goldilocks::Ext) -> Result<(), RldRefusal> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(());
    }
    let Some(r) = s4_take_receiver(layer, C6ConsumerSite::X3SplitToX2Batch) else {
        return s4_unstaged(stmt, &format!("X3SplitToX2Batch layer {layer}"));
    };
    let (x2, mc) = r.split_x3(stmt, m_at_hat)?;
    s4_stage_receiver(x2)?;
    s4_stage_receiver(mc)
}

/// `S4-01` layer hook, `X2`: replace the staged `X2SplitToXBatch` receiver of `layer` by `x_batch` + 32 heads.
pub fn s4_split_staged_x2(
    stmt: u8,
    layer: u32,
    attn_at_hat: crate::goldilocks::Ext,
    head_ats: &[crate::goldilocks::Ext],
) -> Result<(), RldRefusal> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Ok(());
    }
    let Some(r) = s4_take_receiver(layer, C6ConsumerSite::X2SplitToXBatch) else {
        return s4_unstaged(stmt, &format!("X2SplitToXBatch layer {layer}"));
    };
    let (x, heads) = r.split_x2(stmt, attn_at_hat, head_ats)?;
    s4_stage_receiver(x)?;
    for h in heads {
        s4_stage_receiver(h)?;
    }
    Ok(())
}

/// Role of a masked atom forwarded to the layer's `X7` inner-product DS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum X7AtomRole {
    CastL,
    CastH,
    B1Pow,
}

/// Typed masked receiver claim handed from S3 (`RLD18`, `RLD23`, `GATE`, `B1`) to `X7`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct X7MaskedReceiver<C> {
    pub layer: u32,
    pub family: u8,
    pub cast_idx: usize,
    pub role: X7AtomRole,
    pub point: Vec<C>,
    pub hat: C,
    pub kappa: C,
    pub mask_rs_group: u32,
}

impl<C: ChallengeField> X7MaskedReceiver<C> {
    /// Build the single-reader `R-S` closing term for the `X7` masked DS.
    pub fn sigma_receiver_term(
        &self,
        log_n: u32,
        eps_x7: C,
        n_x7: usize,
        weight: C,
    ) -> Result<LinTerm<C>, RldRefusal> {
        let coef = eps_x7 * pow2::<C>(-(n_x7 as i64)) * weight * self.kappa;
        r_s_scalar_term(log_n, self.mask_rs_group as u64, coef)
            .ok_or_else(|| RldRefusal::MaskTerm(format!("X7 receiver q={}", self.mask_rs_group)))
    }
}

/// R-E5 elimination route for B1 `t`.
///
/// The X7 composition uses this one object to read the committed `B1Blk`
/// column and its raised mask once. It must not also emit a direct atom
/// column claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct B1PowMaskedReceiver<C> {
    pub layer: u32,
    pub oracle: u32,
    pub offset: u64,
    pub log_size: u32,
    pub point: Vec<C>,
    pub family: u8,
    pub cast_idx: usize,
    pub hat: C,
    pub kappa: C,
    pub mask_rs_group: u32,
}

impl<C: ChallengeField> B1PowMaskedReceiver<C> {
    /// Terms for the one X7 incoming relation
    /// `weight * ([B1Blk~] + kappa*[m_t]) = weight * hat`.
    pub fn x7_incoming_terms(
        &self,
        log_n: u32,
        weight: C,
    ) -> Result<[LinTerm<C>; 2], RldRefusal> {
        let mask = r_s_scalar_term(
            log_n,
            self.mask_rs_group as u64,
            weight * self.kappa,
        )
        .ok_or_else(|| {
            RldRefusal::MaskTerm(format!("B1 POW receiver q={}", self.mask_rs_group))
        })?;
        Ok([
            LinTerm {
                oracle: self.oracle,
                offset: self.offset,
                log_size: self.log_size,
                point: self.point.clone(),
                coef: weight,
            },
            mask,
        ])
    }
}

// -----------------------------------------------------------------------------
// 1. Batched masked FULL DS verifier (RLD18, RLD23, GATE DS, B1 DS)
// -----------------------------------------------------------------------------

/// Canonical RLD18 flat hats layout, shared with the W3/GPU lane:
/// `[48 * (w,L,H), 32 * (sg,mlo,mhi,z,u,c)]`.
pub const RLD18_CASTS: usize = 48;
pub const RLD18_REQS: usize = 32;
pub const RLD18_CAST_ATOMS: usize = RLD18_CASTS * 3;
pub const RLD18_REQ_ATOMS: usize = RLD18_REQS * 6;
pub const RLD18_ATOMS: usize = RLD18_CAST_ATOMS + RLD18_REQ_ATOMS;
pub const RLD18_ROUNDS: usize = 18;
pub const RLD18_TAIL_EARLY: usize = 16;
pub const RLD18_TAIL_LATE: usize = 17;
/// Pinned RLD18 tail round for all 48 casts `[w, L, H]` (linear in raised atoms; matches KPROBES).
pub const RLD18_CAST_TAIL_ROUND: usize = RLD18_TAIL_LATE;
/// Pinned RLD18 tail-round schedule for each requant head `[sg, mlo, mhi, z, u, c]`:
/// - `sg`, `u`, `c` raise at round 16 (`RLD18_TAIL_EARLY`)
/// - `mlo`, `mhi`, `z` raise at round 17 (`RLD18_TAIL_LATE`)
///
/// Separating `{sg, u, c}` (round 16) from `{mlo, mhi, z}` (round 17) guarantees
/// that neither bilinear product (`sg * z` nor `(mlo + 2^RT*mhi) * (2*u + c + 1)`)
/// raises both factors in the same round, bounding round-16 degree to 4 and round-17
/// degree to 3 inside `rld18_record_degs() = [3; 16, 5, 5]`.
pub const RLD18_REQ_TAIL_ROUNDS: [usize; 6] = [
    RLD18_TAIL_EARLY, // sg (16)
    RLD18_TAIL_LATE,  // mlo (17)
    RLD18_TAIL_LATE,  // mhi (17)
    RLD18_TAIL_LATE,  // z (17)
    RLD18_TAIL_EARLY, // u (16)
    RLD18_TAIL_EARLY, // c (16)
];

pub const fn rld18_record_degs() -> [usize; RLD18_ROUNDS] {
    let mut out = [3usize; RLD18_ROUNDS];
    out[RLD18_TAIL_EARLY] = 5;
    out[RLD18_TAIL_LATE] = 5;
    out
}

/// Record (`1x4096x16`) B1 DS contract constants (`cast_exact.rs:1845-1857`).
pub const B1_ROUNDS: usize = 25;
pub const B1_ATOMS: usize = 12;
pub const B1_NC_RECORD: usize = 7;
pub const B1_NB_RECORD: usize = 18;
/// First B1 round that raises atoms; rounds `19..=24` each raise 2 atoms.
pub const B1_TAIL_START: usize = 19;
/// Pinned B1 tail round per unified atom `[OH, w, L, H, sig, v, t, l0, l1, l2, ph, pl]`
/// (shared with the W3/GPU `ak3_b1` schedule).
///
/// No B1 monomial raises 2 distinct atoms in 1 round, so a raise round peaks at `eq * atom^2` =
/// degree 5 and every earlier round stays at degree 3. The T39b B1 unit runs at exact `0xF6` only,
/// in the floor form (CC-70): slots `ph`, `pl` hold `u`, `z0`, and `t` multiplies `u, l0, l1, l2`, so
/// rounds are 19 `{OH, L}`, 20 `{w, sig}`, 21 `{H, v}`, 22 `{l0, u}`, 23 `{l1, l2}`, 24 `{t, z0}`.
pub const B1_ATOM_TAIL_ROUNDS: [usize; B1_ATOMS] = [19, 20, 19, 21, 20, 21, 24, 22, 23, 23, 22, 24];

/// Record B1 DS round degrees `[3; 19, 5; 6]`.
pub const fn b1_record_degs() -> [usize; B1_ROUNDS] {
    let mut out = [3usize; B1_ROUNDS];
    let mut j = B1_TAIL_START;
    while j < B1_ROUNDS {
        out[j] = 5;
        j += 1;
    }
    out
}

/// Record RLD23 / GATE cast triple counts and round counts.
pub const RLD23_CASTS: usize = 5;
pub const RLD23_ATOMS: usize = RLD23_CASTS * 3;
pub const GATE_ATOMS: usize = 3;
pub const RLD23_ROUNDS: usize = 23;
pub const GATE_ROUNDS: usize = 25;
/// Every record RLD23 / GATE atom raises at the last round.
pub const RLD23_TAIL_ROUND: usize = RLD23_ROUNDS - 1;
pub const GATE_TAIL_ROUND: usize = GATE_ROUNDS - 1;

pub const fn cast_only_record_degs<const N: usize>() -> [usize; N] {
    let mut out = [2usize; N];
    out[N - 1] = 4;
    out
}

pub const fn rld23_record_degs() -> [usize; RLD23_ROUNDS] {
    cast_only_record_degs::<RLD23_ROUNDS>()
}

pub const fn gate_record_degs() -> [usize; GATE_ROUNDS] {
    cast_only_record_degs::<GATE_ROUNDS>()
}

/// The pinned record degree schedule of 1 consumer kind.
pub fn rld_record_degs(kind: RldKind) -> Vec<usize> {
    match kind {
        RldKind::Rld18 => rld18_record_degs().to_vec(),
        RldKind::Rld23 => rld23_record_degs().to_vec(),
        RldKind::Gate => gate_record_degs().to_vec(),
        RldKind::B1 => b1_record_degs().to_vec(),
    }
}

/// Projection from a sum-check point to one committed-column point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoordSlice {
    Full,
    HighSuffix { skip: usize },
    HighPlusFixedBits { skip: usize, fixed_bits: Vec<bool> },
}

impl CoordSlice {
    fn point<C: ChallengeField>(
        &self,
        rho: &[C],
        log_size: u32,
    ) -> Result<Vec<C>, RldRefusal> {
        let point = match self {
            Self::Full => rho.to_vec(),
            Self::HighSuffix { skip } => rho
                .get(*skip..)
                .ok_or_else(|| {
                    RldRefusal::CoordSlice(format!(
                        "high suffix skip {skip} exceeds rho len {}",
                        rho.len()
                    ))
                })?
                .to_vec(),
            Self::HighPlusFixedBits { skip, fixed_bits } => {
                let mut out = rho
                    .get(*skip..)
                    .ok_or_else(|| {
                        RldRefusal::CoordSlice(format!(
                            "high+fixed skip {skip} exceeds rho len {}",
                            rho.len()
                        ))
                    })?
                    .to_vec();
                out.extend(
                    fixed_bits
                        .iter()
                        .map(|&bit| if bit { C::one() } else { C::zero() }),
                );
                out
            }
        };
        if point.len() != log_size as usize {
            return Err(RldRefusal::CoordSlice(format!(
                "projected point len {} != log_size {log_size}",
                point.len()
            )));
        }
        Ok(point)
    }
}

/// Single-reader destination for one raised atom in an S3 consumer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AtomReader {
    /// Committed column opened at the explicit coordinate projection.
    CommittedColumn {
        oracle: u32,
        offset: u64,
        log_size: u32,
        coords: CoordSlice,
    },
    /// Virtual cast output `w` handed to a live C6 upstream consumer.
    C6Upstream { site: C6ConsumerSite, cast_idx: usize },
    /// RLD18 requant `z` routed to `av_mm(head)` at `rho_rld18`.
    ReqWoZToAvMm {
        head: usize,
        num_frac: i64,
        out_frac: i64,
    },
    /// Virtual `L`, `H`, or `POW` atom handed to `X7` DS.
    X7Receiver { family: u8, cast_idx: usize, role: X7AtomRole },
    /// B1 `t`: committed B1Blk closing and typed X7 B1Pow route.
    B1PowCommittedAndX7 {
        oracle: u32,
        offset: u64,
        log_size: u32,
        coords: CoordSlice,
        family: u8,
        cast_idx: usize,
    },
}

/// Specification of one raised atom in an S3 consumer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RldAtomSpec {
    /// Tail round index `t < n_rounds` at which this atom is raised by `rho[t]*(1 - rho[t])*m`.
    pub tail_round: usize,
    /// Single-reader `R-S` scalar group `q` allocated for this atom.
    pub rs_group: u32,
    /// Exactly one consumer/opening that reads `rs_group`.
    pub reader: AtomReader,
}

/// Specification of one S3 batched FULL consumer (`RLD18`, `RLD23`, `GATE`, or `B1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RldBatchSpec {
    pub kind: RldKind,
    pub layer: u32,
    pub log_n: u32,
    /// Starting `R-B` frame of this consumer's `degs.len()` contiguous round frames.
    pub rb_start: u64,
    /// Degree `d'_j` of each FULL round (`1 <= d'_j <= MAX_RLD_DEG`).
    pub degs: Vec<usize>,
    /// Raised atoms (exact 1-to-1 match with `proof.hats`).
    pub atoms: Vec<RldAtomSpec>,
}

/// Verified output of [`verify_rld_batch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RldBatchOut<C> {
    pub rho: Vec<C>,
    pub eps: C,
    pub phi_hat: C,
    /// Primary closing `LinClaim` `SIGMA`: `H(rho) + (eps*2^-n)*K(z_lo) - (eps*2^-n)*M_Q = v - eps*phi_hat`.
    pub sigma_claim: LinClaim<C>,
    /// Committed-column atom closings `[col~(rho)] + kap_a*[m_a] = hat_a`.
    pub column_claims: Vec<LinClaim<C>>,
    /// Typed C6 masked-incoming receivers (single reader per atom).
    pub c6_receivers: Vec<C6MaskedReceiver<C>>,
    /// Typed X7 masked receivers (single reader per atom).
    pub x7_receivers: Vec<X7MaskedReceiver<C>>,
    /// R-E5 combined B1 `t` routes, each read exactly once by X7.
    pub b1_pow_receivers: Vec<B1PowMaskedReceiver<C>>,
}

/// Verify one S3 batched masked FULL DS consumer (`RLD18`, `RLD23`, `GATE`, or `B1`).
///
/// The caller supplies `eval_phi(rho, hats)` computing the consumer's exact algebraic summand
/// `eq(z_lo, rho) * G(hats)` (see [`eval_rld_casts_phi`], [`eval_rld18_phi`], [`eval_b1_phi`]).
/// Enforces single-reader ZM-7 uniqueness across `group_out.m_q_terms` and all `spec.atoms`.
pub fn verify_rld_batch<C, F, Eval>(
    spec: &RldBatchSpec,
    group_out: &MaskedGroupConsumerOut<C>,
    proof: &RldBatchProof<C>,
    ch: &mut F,
    eval_phi: Eval,
) -> Result<RldBatchOut<C>, RldRefusal>
where
    C: ChallengeField,
    F: FsChain,
    Eval: FnOnce(&[C], &[C]) -> Result<C, RldRefusal>,
{
    verify_rld_batch_with_claim(spec, group_out, C::zero(), proof, ch, eval_phi)
}

pub fn verify_rld_batch_with_claim<C, F, Eval>(
    spec: &RldBatchSpec,
    group_out: &MaskedGroupConsumerOut<C>,
    extra_public_claim: C,
    proof: &RldBatchProof<C>,
    ch: &mut F,
    eval_phi: Eval,
) -> Result<RldBatchOut<C>, RldRefusal>
where
    C: ChallengeField,
    F: FsChain,
    Eval: FnOnce(&[C], &[C]) -> Result<C, RldRefusal>,
{
    if C::DEGREE != 3 {
        return Err(RldRefusal::MaskTerm("RLD requires GF(p^3) (C::DEGREE == 3)".into()));
    }
    if proof.kind != spec.kind {
        return Err(RldRefusal::KindMismatch { expected: spec.kind, got: proof.kind });
    }
    let n_rounds = spec.degs.len();
    if n_rounds == 0 || proof.rounds.len() != n_rounds {
        return Err(RldRefusal::Shape(format!(
            "RLD rounds len {} != spec degs len {n_rounds}",
            proof.rounds.len()
        )));
    }
    if proof.hats.len() != spec.atoms.len() {
        return Err(RldRefusal::Shape(format!(
            "RLD hats len {} != spec atoms len {}",
            proof.hats.len(),
            spec.atoms.len()
        )));
    }
    if group_out.total_depth < n_rounds {
        return Err(RldRefusal::Shape(format!(
            "RLD group_out total_depth {} < n_rounds {n_rounds}",
            group_out.total_depth
        )));
    }
    if group_out.z_end.len() != group_out.total_depth + 1 {
        return Err(RldRefusal::Shape(format!(
            "RLD group_out z_end len {} != total_depth + 1 ({})",
            group_out.z_end.len(),
            group_out.total_depth + 1
        )));
    }
    let mut seen_consumer_tags: BTreeSet<usize> = BTreeSet::new();
    for &(tag, _) in &group_out.consumer_weights {
        if !seen_consumer_tags.insert(tag) {
            return Err(RldRefusal::Shape(format!(
                "RLD group_out duplicate consumer_tag {tag}"
            )));
        }
    }
    match spec.kind {
        RldKind::Rld18 => {
            if spec.degs.as_slice() != rld18_record_degs().as_slice()
                || spec.atoms.len() != RLD18_ATOMS
            {
                return Err(RldRefusal::Contract(format!(
                    "RLD18 requires {} rounds {:?} and {RLD18_ATOMS} atoms, got {} rounds {:?} and {} atoms",
                    RLD18_ROUNDS,
                    rld18_record_degs(),
                    spec.degs.len(),
                    spec.degs,
                    spec.atoms.len()
                )));
            }
            for cast in 0..RLD18_CASTS {
                let base = cast * 3;
                for k in 0..3 {
                    if spec.atoms[base + k].tail_round != RLD18_CAST_TAIL_ROUND {
                        return Err(RldRefusal::Contract(format!(
                            "RLD18 cast {cast} atom {k} tail_round {} != pinned {RLD18_CAST_TAIL_ROUND}",
                            spec.atoms[base + k].tail_round
                        )));
                    }
                }
                if !matches!(&spec.atoms[base].reader, AtomReader::C6Upstream { .. })
                    || !matches!(
                        &spec.atoms[base + 1].reader,
                        AtomReader::X7Receiver { role: X7AtomRole::CastL, .. }
                    )
                    || !matches!(
                        &spec.atoms[base + 2].reader,
                        AtomReader::X7Receiver { role: X7AtomRole::CastH, .. }
                    )
                {
                    return Err(RldRefusal::Contract(format!(
                        "RLD18 cast {cast} must be [C6(w), X7(L), X7(H)]"
                    )));
                }
            }
            for head in 0..RLD18_REQS {
                let base = RLD18_CAST_ATOMS + head * 6;
                for (k, &expected_tr) in RLD18_REQ_TAIL_ROUNDS.iter().enumerate() {
                    if spec.atoms[base + k].tail_round != expected_tr {
                        return Err(RldRefusal::Contract(format!(
                            "RLD18 req head {head} atom {k} tail_round {} != pinned {expected_tr}",
                            spec.atoms[base + k].tail_round
                        )));
                    }
                }
                for idx in [base, base + 1, base + 2] {
                    if !matches!(
                        &spec.atoms[idx].reader,
                        AtomReader::CommittedColumn {
                            log_size: 18,
                            coords: CoordSlice::Full,
                            ..
                        }
                    ) {
                        return Err(RldRefusal::Contract(format!(
                            "RLD18 req head {head} atom {} must be a full 18-coordinate column",
                            idx - base
                        )));
                    }
                }
                let fixed_bits: Vec<bool> = (0..5).map(|bit| (head >> bit) & 1 == 1).collect();
                for idx in [base + 4, base + 5] {
                    if !matches!(
                        &spec.atoms[idx].reader,
                        AtomReader::CommittedColumn {
                            log_size: 17,
                            coords: CoordSlice::HighPlusFixedBits {
                                skip: 6,
                                fixed_bits: bits,
                            },
                            ..
                        } if bits == &fixed_bits
                    ) {
                        return Err(RldRefusal::Contract(format!(
                            "RLD18 req head {head} atom {} must use rho[6..] || head_bits",
                            idx - base
                        )));
                    }
                }
                if !matches!(
                    &spec.atoms[base + 3].reader,
                    AtomReader::ReqWoZToAvMm { head: route_head, .. } if *route_head == head
                ) {
                    return Err(RldRefusal::Contract(format!(
                        "RLD18 req head {head} z must route to av_mm({head})"
                    )));
                }
            }
        }
        RldKind::Rld23 if n_rounds == RLD23_ROUNDS => {
            if spec.atoms.len() != RLD23_ATOMS || spec.degs.as_slice() != rld23_record_degs().as_slice() {
                return Err(RldRefusal::Contract(format!(
                    "record RLD23 requires {RLD23_ATOMS} atoms and degrees {:?}, got {} atoms and {:?}",
                    rld23_record_degs(),
                    spec.atoms.len(),
                    spec.degs
                )));
            }
            if let Some((ai, atom)) =
                spec.atoms.iter().enumerate().find(|(_, a)| a.tail_round != RLD23_TAIL_ROUND)
            {
                return Err(RldRefusal::Contract(format!(
                    "record RLD23 atom {ai} tail_round {} != pinned {RLD23_TAIL_ROUND}",
                    atom.tail_round
                )));
            }
            for cast in 0..RLD23_CASTS {
                let base = cast * 3;
                if !matches!(&spec.atoms[base].reader, AtomReader::C6Upstream { .. })
                    || !matches!(
                        &spec.atoms[base + 1].reader,
                        AtomReader::X7Receiver { role: X7AtomRole::CastL, .. }
                    )
                    || !matches!(
                        &spec.atoms[base + 2].reader,
                        AtomReader::X7Receiver { role: X7AtomRole::CastH, .. }
                    )
                {
                    return Err(RldRefusal::Contract(format!(
                        "record RLD23 cast {cast} must be [C6(w), X7(L), X7(H)]"
                    )));
                }
            }
        }
        RldKind::Gate if n_rounds == GATE_ROUNDS => {
            if spec.degs.as_slice() != gate_record_degs().as_slice() {
                return Err(RldRefusal::Contract(format!(
                    "record GATE requires degrees {:?}, got {:?}",
                    gate_record_degs(),
                    spec.degs
                )));
            }
            if let Some((ai, atom)) =
                spec.atoms.iter().enumerate().find(|(_, a)| a.tail_round != GATE_TAIL_ROUND)
            {
                return Err(RldRefusal::Contract(format!(
                    "record GATE atom {ai} tail_round {} != pinned {GATE_TAIL_ROUND}",
                    atom.tail_round
                )));
            }
            if spec.atoms.len() != GATE_ATOMS
                || !matches!(
                    &spec.atoms[0].reader,
                    AtomReader::C6Upstream { site: C6ConsumerSite::GateToGateDs, .. }
                )
                || !matches!(
                    &spec.atoms[1].reader,
                    AtomReader::X7Receiver { role: X7AtomRole::CastL, .. }
                )
                || !matches!(
                    &spec.atoms[2].reader,
                    AtomReader::X7Receiver { role: X7AtomRole::CastH, .. }
                )
            {
                return Err(RldRefusal::Contract(
                    "record GATE requires 3 atoms [C6(GateToGateDs), X7(L), X7(H)]".into(),
                ));
            }
        }
        RldKind::B1 => {
            if spec.degs.as_slice() != b1_record_degs().as_slice() || spec.atoms.len() != B1_ATOMS {
                return Err(RldRefusal::Contract(format!(
                    "B1 requires {} rounds {:?} and {B1_ATOMS} atoms, got {} rounds and {} atoms",
                    B1_ROUNDS,
                    b1_record_degs(),
                    spec.degs.len(),
                    spec.atoms.len()
                )));
            }
            for (ai, (atom, &pinned)) in spec.atoms.iter().zip(B1_ATOM_TAIL_ROUNDS.iter()).enumerate() {
                if atom.tail_round != pinned {
                    return Err(RldRefusal::Contract(format!(
                        "B1 atom {ai} tail_round {} != pinned {pinned}",
                        atom.tail_round
                    )));
                }
            }
            // Pin OH (atom 0) to full 25-coordinate rho matching cast_exact.rs:1845-1857.
            if !matches!(
                &spec.atoms[0].reader,
                AtomReader::CommittedColumn {
                    log_size: 25,
                    coords: CoordSlice::Full,
                    ..
                }
            ) {
                return Err(RldRefusal::Contract(
                    "B1 atom 0 (OH) must be CommittedColumn(log_size=25, CoordSlice::Full)".into(),
                ));
            }
            if !matches!(
                &spec.atoms[1].reader,
                AtomReader::C6Upstream { site: C6ConsumerSite::HToSwiglu, .. }
            ) || !matches!(
                &spec.atoms[2].reader,
                AtomReader::X7Receiver { role: X7AtomRole::CastL, .. }
            ) || !matches!(
                &spec.atoms[3].reader,
                AtomReader::X7Receiver { role: X7AtomRole::CastH, .. }
            ) {
                return Err(RldRefusal::Contract(
                    "B1 atoms 1..=3 must be [C6(HToSwiglu), X7(L), X7(H)]".into(),
                ));
            }
            if !matches!(
                &spec.atoms[6].reader,
                AtomReader::B1PowCommittedAndX7 {
                    log_size: 18,
                    coords: CoordSlice::HighSuffix { skip: 7 },
                    ..
                }
            ) {
                return Err(RldRefusal::Contract(
                    "B1 atom 6 (t) must be B1PowCommittedAndX7(log_size=18, HighSuffix { skip: 7 })"
                        .into(),
                ));
            }
            for idx in [4usize, 5, 7, 8, 9, 10, 11] {
                if !matches!(
                    &spec.atoms[idx].reader,
                    AtomReader::CommittedColumn {
                        log_size: 18,
                        coords: CoordSlice::HighSuffix { skip: 7 },
                        ..
                    }
                ) {
                    return Err(RldRefusal::Contract(format!(
                        "B1 block atom {idx} must be CommittedColumn(log_size=18, HighSuffix {{ skip: 7 }})"
                    )));
                }
            }
        }
        // Non-record RLD23 / GATE shapes get only the generic screens below.
        RldKind::Rld23 | RldKind::Gate => {}
    }
    if !proof.receiver_terms.is_empty() {
        return Err(RldRefusal::Shape("unexpected non-empty receiver_terms in 0xF6 RLD proof".into()));
    }

    // Screen round lengths, degree bounds, tail_round bounds, and single-reader mask uniqueness
    // BEFORE touching the transcript (M-5 fail-closed).
    for (j, (rd, &deg)) in proof.rounds.iter().zip(spec.degs.iter()).enumerate() {
        if deg == 0 || deg > MAX_RLD_DEG {
            return Err(RldRefusal::Shape(format!("round {j} deg {deg} outside 1..={MAX_RLD_DEG}")));
        }
        if rd.len() != deg + 1 {
            return Err(RldRefusal::RoundLen { round: j, expected: deg + 1, got: rd.len() });
        }
    }

    let mut seen_rs: BTreeSet<u32> = BTreeSet::new();
    for &(q, _) in &group_out.m_q_terms {
        if !seen_rs.insert(q) {
            return Err(RldRefusal::DuplicateAtomMask { rs_group: q });
        }
    }
    for (ai, atom) in spec.atoms.iter().enumerate() {
        if atom.tail_round >= n_rounds {
            return Err(RldRefusal::Shape(format!(
                "atom {ai} tail_round {} >= n_rounds {n_rounds}",
                atom.tail_round
            )));
        }
        match &atom.reader {
            AtomReader::CommittedColumn { log_size, coords, .. }
            | AtomReader::B1PowCommittedAndX7 { log_size, coords, .. } => {
                coords.point::<C>(&vec![C::zero(); n_rounds], *log_size)?;
            }
            AtomReader::ReqWoZToAvMm { head, num_frac, out_frac } => {
                if out_frac < num_frac {
                    return Err(RldRefusal::ReqFracOrder { head: *head });
                }
            }
            AtomReader::C6Upstream { .. } | AtomReader::X7Receiver { .. } => {}
        }
        if !seen_rs.insert(atom.rs_group) {
            return Err(RldRefusal::DuplicateAtomMask { rs_group: atom.rs_group });
        }
    }

    // Domain binding + masked starting claim A_hat = S_pub - Q_hat.
    let mut dom = [0u8; 8];
    dom[0] = spec.kind.to_u8();
    dom[1] = n_rounds as u8;
    dom[4..8].copy_from_slice(&spec.layer.to_le_bytes());
    ch.absorb(TAG_T39B_RLD_DOMAIN, &dom);

    absorb_ext(ch, MSC_MU_T, &[proof.mu_t]);
    let eps = C::challenge(ch, MSC_EPS);
    if eps.is_zero() {
        return Err(RldRefusal::EpsZero);
    }

    let a_hat = (group_out.s_pub - group_out.q_hat) + extra_public_claim;
    let mut cur = eps * a_hat + proof.mu_t;
    let mut rho = Vec::with_capacity(n_rounds);

    for (j, rd) in proof.rounds.iter().enumerate() {
        if rd[0] + rd[1] != cur {
            return Err(RldRefusal::RoundSum { round: j });
        }
        absorb_ext(ch, SC_ROUND, rd);
        let r_j = C::challenge(ch, SC_CH);
        cur = interp_at(rd, r_j).ok_or_else(|| RldRefusal::Shape(format!("interp failed round {j}")))?;
        rho.push(r_j);
    }

    absorb_ext(ch, SC_FINALS, &proof.hats);

    let mut kappas = Vec::with_capacity(spec.atoms.len());
    for (ai, atom) in spec.atoms.iter().enumerate() {
        let rt = rho[atom.tail_round];
        let kap = rt * (C::one() - rt);
        if kap.is_zero() {
            return Err(RldRefusal::KappaZero { atom_idx: ai });
        }
        kappas.push(kap);
    }

    let phi_hat = eval_phi(&rho, &proof.hats)?;

    // Build SIGMA: H(rho) + (eps * 2^-n) * K(z_lo) - (eps * 2^-n) * M_Q = cur - eps * phi_hat.
    let f_const = eps * pow2::<C>(-(n_rounds as i64));
    let mut sigma_terms = e3_round_mask_terms_oracle1(spec.log_n, spec.rb_start, &spec.degs, &rho)
        .ok_or_else(|| RldRefusal::MaskTerm(format!("invalid RLD R-B start {}", spec.rb_start)))?;
    for &(q, c_q) in &group_out.m_q_terms {
        sigma_terms.push(
            r_s_scalar_term(spec.log_n, q as u64, -(f_const * c_q))
                .ok_or_else(|| RldRefusal::MaskTerm(format!("invalid Q_hat mask q={q}")))?,
        );
    }
    for ct in &group_out.column_terms {
        let mut scaled = ct.clone();
        scaled.coef *= f_const;
        sigma_terms.push(scaled);
    }
    let sigma_claim = LinClaim { terms: sigma_terms, value: cur - eps * phi_hat };

    // Dispatch every raised atom strictly ONCE to its named reader.
    let mut column_claims = Vec::new();
    let mut c6_receivers = Vec::new();
    let mut x7_receivers = Vec::new();
    let mut b1_pow_receivers = Vec::new();

    for ((atom, &hat), &kap) in spec.atoms.iter().zip(proof.hats.iter()).zip(kappas.iter()) {
        match &atom.reader {
            AtomReader::CommittedColumn { oracle, offset, log_size, coords } => {
                let pt = coords.point(&rho, *log_size)?;
                let mask_term = r_s_scalar_term(spec.log_n, atom.rs_group as u64, kap)
                    .ok_or_else(|| RldRefusal::MaskTerm(format!("atom col q={}", atom.rs_group)))?;
                column_claims.push(LinClaim {
                    terms: vec![
                        LinTerm {
                            oracle: *oracle,
                            offset: *offset,
                            log_size: *log_size,
                            point: pt,
                            coef: C::one(),
                        },
                        mask_term,
                    ],
                    value: hat,
                });
            }
            AtomReader::C6Upstream { site, cast_idx } => {
                c6_receivers.push(C6MaskedReceiver {
                    layer: spec.layer,
                    site: *site,
                    cast_idx: *cast_idx,
                    point: rho.clone(),
                    w_hat: hat,
                    kappa: kap,
                    mask_rs_group: atom.rs_group,
                });
            }
            AtomReader::ReqWoZToAvMm { head, num_frac, out_frac } => {
                let scale = pow2::<C>(*num_frac - *out_frac);
                c6_receivers.push(C6MaskedReceiver {
                    layer: spec.layer,
                    site: C6ConsumerSite::ReqWoZToAvMm(*head),
                    cast_idx: *head,
                    point: rho.clone(),
                    w_hat: scale * hat,
                    kappa: scale * kap,
                    mask_rs_group: atom.rs_group,
                });
            }
            AtomReader::X7Receiver { family, cast_idx, role } => {
                x7_receivers.push(X7MaskedReceiver {
                    layer: spec.layer,
                    family: *family,
                    cast_idx: *cast_idx,
                    role: *role,
                    point: rho.clone(),
                    hat,
                    kappa: kap,
                    mask_rs_group: atom.rs_group,
                });
            }
            AtomReader::B1PowCommittedAndX7 {
                oracle,
                offset,
                log_size,
                coords,
                family,
                cast_idx,
            } => {
                let pt = coords.point(&rho, *log_size)?;
                b1_pow_receivers.push(B1PowMaskedReceiver {
                    layer: spec.layer,
                    oracle: *oracle,
                    offset: *offset,
                    log_size: *log_size,
                    point: pt,
                    family: *family,
                    cast_idx: *cast_idx,
                    hat,
                    kappa: kap,
                    mask_rs_group: atom.rs_group,
                });
            }
        }
    }

    Ok(RldBatchOut {
        rho,
        eps,
        phi_hat,
        sigma_claim,
        column_claims,
        c6_receivers,
        x7_receivers,
        b1_pow_receivers,
    })
}

// -----------------------------------------------------------------------------
// Exact algebraic phi_hat evaluators for RLD18, RLD23, GATE, B1
// -----------------------------------------------------------------------------

/// Cast top-limb descriptor for `RLD18` / `RLD23` / `GATE`:
/// `top_weights[0]` is the weight of the top limb of leg 0 (`w - L`), `top_weights[1]` is the
/// weight of the top limb of leg 1 (`H - w`), bound to `consumer_tags` in `group_out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RldCastEntry<C> {
    /// Atom offset of `[w, L, H]` inside `hats`.
    pub atom_base: usize,
    /// Number of limbs `k >= 1` for leg 0 (`w - L`) and leg 1 (`H - w`).
    pub k_limbs: [usize; 2],
    /// Consumer tree tags `[tag_leg0_top, tag_leg1_top]` in `MaskedGroupConsumerOut::consumer_weights`.
    pub consumer_tags: [usize; 2],
    /// Group leaf weights `[w_leg0_top, w_leg1_top]` from `MaskedGroupConsumerOut::consumer_weights`.
    pub top_weights: [C; 2],
}

/// Requant head descriptor for the canonical RLD18 atom group
/// `[sg, mlo, mhi, z, u, c]`.
///
/// The low limbs `alo` and `blo` are committed in `K(z_lo)`. This raised
/// polynomial therefore contains only the high range legs `a_hi` and `b_hi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RldReqEntry<C> {
    /// Atom offset of `[sg, mlo, mhi, z, u, c]` inside `hats`.
    pub atom_base: usize,
    /// Consumer tree tags `[tag_a_hi, tag_b_hi]` in `MaskedGroupConsumerOut::consumer_weights`.
    pub consumer_tags: [usize; 2],
    /// Group leaf weights `[w_a_hi, w_b_hi]`.
    pub top_weights: [C; 2],
}

/// Bind an RLD batch (`n_rounds`, `z_lo`, consumer `(tag, weight)` pairs) bijectively
/// against its producing `MaskedGroupConsumerOut` from `RP`.
pub fn check_rld_group_binding<C: ChallengeField>(
    group_out: &MaskedGroupConsumerOut<C>,
    n_rounds: usize,
    z_lo: &[C],
    casts: &[RldCastEntry<C>],
    reqs: &[RldReqEntry<C>],
) -> Result<(), RldRefusal> {
    if group_out.total_depth < n_rounds {
        return Err(RldRefusal::Contract(format!(
            "group_out total_depth {} < RLD n_rounds {n_rounds}",
            group_out.total_depth
        )));
    }
    if group_out.z_end.len() != group_out.total_depth + 1 {
        return Err(RldRefusal::Contract(format!(
            "group_out z_end len {} != total_depth + 1 ({})",
            group_out.z_end.len(),
            group_out.total_depth + 1
        )));
    }
    if z_lo != &group_out.z_end[..n_rounds] {
        return Err(RldRefusal::Contract(
            "RLD z_lo does not match group_out.z_end[..n_rounds]".into(),
        ));
    }
    let mut group_map: BTreeMap<usize, C> = BTreeMap::new();
    for &(tag, weight) in &group_out.consumer_weights {
        if group_map.insert(tag, weight).is_some() {
            return Err(RldRefusal::Contract(format!(
                "duplicate consumer_tag {tag} in group_out"
            )));
        }
    }
    let mut batch_map: BTreeMap<usize, C> = BTreeMap::new();
    for ce in casts {
        for li in 0..2 {
            if batch_map.insert(ce.consumer_tags[li], ce.top_weights[li]).is_some() {
                return Err(RldRefusal::Contract(format!(
                    "duplicate cast consumer_tag {} in RLD batch",
                    ce.consumer_tags[li]
                )));
            }
        }
    }
    for re in reqs {
        for li in 0..2 {
            if batch_map.insert(re.consumer_tags[li], re.top_weights[li]).is_some() {
                return Err(RldRefusal::Contract(format!(
                    "duplicate req consumer_tag {} in RLD batch",
                    re.consumer_tags[li]
                )));
            }
        }
    }
    if batch_map != group_map {
        return Err(RldRefusal::Contract(format!(
            "RLD consumer_weights (len {}) do not match group_out.consumer_weights (len {})",
            batch_map.len(),
            group_map.len()
        )));
    }
    Ok(())
}

/// Typed `RP`-bound `phi` payload for [`verify_rld_batch_bound`].
pub enum RldBoundPhi<'a, C> {
    Casts {
        rt: u32,
        casts: &'a [RldCastEntry<C>],
    },
    Rld18 {
        rt: u32,
        casts: &'a [RldCastEntry<C>],
        reqs: &'a [RldReqEntry<C>],
    },
    B1 {
        rt: u32,
        n_h: usize,
        lam: &'a [C; b1::N_TERMS],
        cast: &'a RldCastEntry<C>,
        b1_atom_base: usize,
        extra_public_claim: C,
        /// The floor form of exact `0xF6` (CC-70): `b1::summand_floor`; `false` is the v4 summand.
        floor: bool,
    },
}

/// Verify one S3 consumer batch with enforced `group_out` binding:
/// checks `total_depth >= n_rounds`, derives `z_lo = &group_out.z_end[..n_rounds]`,
/// and enforces bijective `(consumer_tag, top_weight)` equality against `group_out.consumer_weights`.
pub fn verify_rld_batch_bound<C, F>(
    spec: &RldBatchSpec,
    group_out: &MaskedGroupConsumerOut<C>,
    phi: RldBoundPhi<'_, C>,
    proof: &RldBatchProof<C>,
    ch: &mut F,
) -> Result<RldBatchOut<C>, RldRefusal>
where
    C: ChallengeField,
    F: FsChain,
{
    let n_rounds = spec.degs.len();
    if group_out.total_depth < n_rounds || group_out.z_end.len() != group_out.total_depth + 1 {
        return Err(RldRefusal::Contract(format!(
            "group_out depth/z_end incompatible with n_rounds={n_rounds}"
        )));
    }
    let z_lo = &group_out.z_end[..n_rounds];
    match (&spec.kind, phi) {
        (RldKind::Rld23 | RldKind::Gate, RldBoundPhi::Casts { rt, casts }) => {
            check_rld_group_binding(group_out, n_rounds, z_lo, casts, &[])?;
            verify_rld_batch(spec, group_out, proof, ch, |rho, hats| {
                eval_rld_casts_phi(rt, z_lo, rho, casts, hats)
            })
        }
        (RldKind::Rld18, RldBoundPhi::Rld18 { rt, casts, reqs }) => {
            check_rld_group_binding(group_out, n_rounds, z_lo, casts, reqs)?;
            verify_rld_batch(spec, group_out, proof, ch, |rho, hats| {
                eval_rld18_phi(rt, z_lo, rho, casts, reqs, hats)
            })
        }
        (
            RldKind::B1,
            RldBoundPhi::B1 { rt, n_h, lam, cast, b1_atom_base, extra_public_claim, floor },
        ) => {
            if n_rounds != B1_ROUNDS || n_h != B1_NB_RECORD {
                return Err(RldRefusal::Contract(format!(
                    "B1 needs n_h {B1_NB_RECORD} of {B1_ROUNDS} rounds, got n_h {n_h} of {n_rounds}"
                )));
            }
            check_rld_group_binding(group_out, n_rounds, z_lo, &[*cast], &[])?;
            let z_h = &z_lo[n_rounds - n_h..];
            verify_rld_batch_with_claim(
                spec,
                group_out,
                extra_public_claim,
                proof,
                ch,
                |rho, hats| eval_b1_phi_form(rt, z_lo, z_h, rho, lam, cast, b1_atom_base, hats, floor),
            )
        }
        _ => Err(RldRefusal::Contract(format!(
            "RldBoundPhi variant mismatches RldKind {:?}",
            spec.kind
        ))),
    }
}

/// Evaluate `eq(z_lo, rho) * G_casts(hats)` for `RLD23` / `GATE` (or cast slice of `RLD18`).
pub fn eval_rld_casts_phi<C: ChallengeField>(
    rt: u32,
    z_lo: &[C],
    rho: &[C],
    casts: &[RldCastEntry<C>],
    hats: &[C],
) -> Result<C, RldRefusal> {
    let eqv = eq_eval(z_lo, rho)
        .ok_or_else(|| RldRefusal::Shape("z_lo / rho length mismatch in eval_rld_casts_phi".into()))?;
    let mut g = C::zero();
    for ce in casts {
        if ce.atom_base + 3 > hats.len() {
            return Err(RldRefusal::Shape("cast atom_base out of bounds".into()));
        }
        let w = hats[ce.atom_base];
        let l = hats[ce.atom_base + 1];
        let h = hats[ce.atom_base + 2];
        let legs = legs_of(false, w, l, h, C::zero(), C::zero());
        for li in 0..2 {
            let k = ce.k_limbs[li];
            if k == 0 {
                return Err(RldRefusal::Shape("cast k_limbs == 0".into()));
            }
            let scale = pow2::<C>(-((rt as i64) * ((k - 1) as i64)));
            g += ce.top_weights[li] * scale * legs[li];
        }
    }
    Ok(eqv * g)
}

/// Evaluate `eq(z_lo, rho) * (G_casts(hats) + G_req(hats))` for `RLD18`.
pub fn eval_rld18_phi<C: ChallengeField>(
    rt: u32,
    z_lo: &[C],
    rho: &[C],
    casts: &[RldCastEntry<C>],
    reqs: &[RldReqEntry<C>],
    hats: &[C],
) -> Result<C, RldRefusal> {
    let eqv = eq_eval(z_lo, rho)
        .ok_or_else(|| RldRefusal::Shape("z_lo / rho length mismatch in eval_rld18_phi".into()))?;
    let mut g = C::zero();
    for ce in casts {
        if ce.atom_base + 3 > hats.len() {
            return Err(RldRefusal::Shape("RLD18 cast atom_base out of bounds".into()));
        }
        let legs = legs_of(
            false,
            hats[ce.atom_base],
            hats[ce.atom_base + 1],
            hats[ce.atom_base + 2],
            C::zero(),
            C::zero(),
        );
        for li in 0..2 {
            let k = ce.k_limbs[li];
            if k == 0 {
                return Err(RldRefusal::Shape("RLD18 cast k_limbs == 0".into()));
            }
            let scale = pow2::<C>(-((rt as i64) * ((k - 1) as i64)));
            g += ce.top_weights[li] * scale * legs[li];
        }
    }
    let two = C::from(2u64);
    for re in reqs {
        if re.atom_base + 6 > hats.len() {
            return Err(RldRefusal::Shape("RLD18 req atom_base out of bounds".into()));
        }
        let sg = hats[re.atom_base];
        let mlo = hats[re.atom_base + 1];
        let mhi = hats[re.atom_base + 2];
        let z = hats[re.atom_base + 3];
        let u = hats[re.atom_base + 4];
        let c = hats[re.atom_base + 5];
        // Exact Den relation for c in {0, 1}: D = 2*u + c + 1, floor(D/2) = u + c, floor((D-1)/2) = u.
        let d = two * u + c + C::one();
        let dh = u + c;
        let rlegs = req_legs(rt, sg, mlo, mhi, C::zero(), C::zero(), z, d, dh);
        g += re.top_weights[0] * rlegs[3];
        g += re.top_weights[1] * rlegs[5];
    }
    Ok(eqv * g)
}

/// Evaluate `B1 DS` summand combining `b1::summand` and its cast top-limb terms (`G25b`).
#[allow(clippy::too_many_arguments)]
pub fn eval_b1_phi<C: ChallengeField>(
    rt: u32,
    z_lo: &[C],
    z_h: &[C],
    rho: &[C],
    lam: &[C; b1::N_TERMS],
    cast: &RldCastEntry<C>,
    b1_atom_base: usize,
    hats: &[C],
) -> Result<C, RldRefusal> {
    eval_b1_phi_form(rt, z_lo, z_h, rho, lam, cast, b1_atom_base, hats, false)
}

/// [`eval_b1_phi`] in the form `floor` names (CC-70 floor form at exact `0xF6`).
#[allow(clippy::too_many_arguments)]
pub fn eval_b1_phi_form<C: ChallengeField>(
    rt: u32,
    z_lo: &[C],
    z_h: &[C],
    rho: &[C],
    lam: &[C; b1::N_TERMS],
    cast: &RldCastEntry<C>,
    b1_atom_base: usize,
    hats: &[C],
    floor: bool,
) -> Result<C, RldRefusal> {
    const B1_RLD_ATOMS: usize = 12;
    if b1_atom_base + B1_RLD_ATOMS > hats.len() {
        return Err(RldRefusal::Shape("B1 atom_base out of bounds".into()));
    }
    if z_lo.len() != rho.len() || z_h.len() > z_lo.len() {
        return Err(RldRefusal::Shape("B1 z_lo, z_h, or rho length mismatch".into()));
    }
    let n_c = z_lo.len() - z_h.len();
    if z_h != &z_lo[n_c..] {
        return Err(RldRefusal::Shape(
            "B1 z_h is not the high suffix of z_lo".into(),
        ));
    }
    if cast.atom_base != b1_atom_base + 1 {
        return Err(RldRefusal::Contract(
            "B1 cast must use the shared [w,L,H] at atom offsets +1..+3".into(),
        ));
    }
    let e1 = eq_eval(z_lo, rho)
        .ok_or_else(|| RldRefusal::Shape("B1 z_lo / rho length mismatch".into()))?;
    let e2 = eq_eval(z_h, &rho[n_c..])
        .ok_or_else(|| RldRefusal::Shape("B1 z_h / rho_hi length mismatch".into()))?;
    let mut b1_atoms = [C::zero(); b1::N_ATOMS];
    // Unified 12-atom layout:
    // [OH,w,L,H,sig,v,t,l0,l1,l2,ph,pl].
    let map = [0usize, 1, 4, 5, 6, 7, 8, 9, 10, 11];
    for (dst, src) in b1_atoms.iter_mut().zip(map) {
        *dst = hats[b1_atom_base + src];
    }
    let c_half = b1::c_of(n_c)
        .ok_or_else(|| RldRefusal::Shape("B1 2^-n_c unavailable".into()))?;
    let b1_part = b1::summand_form(lam, c_half, e1, e2, &b1_atoms, floor);
    let cast_part = eval_rld_casts_phi(rt, z_lo, rho, &[*cast], hats)?;
    Ok(b1_part + cast_part)
}

// -----------------------------------------------------------------------------
// 2. F-1 WoRaisedFinals verifier (+96 R-S, 0 R-B)
// -----------------------------------------------------------------------------

/// Per-head statement for `F-1` `wo` raised finals at `rho_wo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WoHeadSpec<C> {
    pub head: usize,
    pub oracle: u32,
    /// Offsets of the three active `Req(head)` columns `[sg, mlo, mhi]`.
    pub col_offsets: [u64; WO_HEAD_FINALS],
    /// Three distinct `R-S` scalar groups `[q_sg, q_mlo, q_mhi]`.
    pub rs_groups: [u32; WO_HEAD_FINALS],
    /// Tail coordinates raising `[sg, mlo, mhi]`; `sg` must not share either
    /// magnitude coordinate. `mlo` and `mhi` may share their degree-5 round.
    pub tail_coords: [usize; WO_HEAD_FINALS],
    /// Existing `wo` FULL sum-check point `rho_wo`, batch challenges, and last-round evaluation `v_wo`.
    pub rho_wo: Vec<C>,
    pub tau: Vec<C>,
    pub r_out: Vec<C>,
    pub nu: C,
    pub eps_req: C,
    pub eps_full: C,
    pub v_wo: C,
    /// Range limb width `RT` (`24` at record).
    pub rt: u32,
    /// Q22 screen retained at the F-1 boundary. The `z -> av_mm` route is
    /// emitted only by RLD18.
    pub num_frac: i64,
    pub out_frac: i64,
}

/// Verified output of [`verify_wo_raised_finals`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WoRaisedFinalsOut<C> {
    /// Per-head closing residual `v_wo - eps_full * phi_wo_hat` for `wo`'s existing FULL `SIGMA`.
    pub sigma_values: Vec<C>,
    /// Committed-column closings (`3 * n_heads` claims; `96` at record).
    pub column_claims: Vec<LinClaim<C>>,
}

/// Verify `F-1` raised `wo` finals (`32 x 3` at record: `+96` R-S groups, `0` R-B frames).
///
/// Enforces pairwise-distinct `R-S` groups across all heads, non-zero tail `kappa`,
/// binds every head's three active hats into the transcript, computes the
/// masked `wo` polynomial closing residual, and emits three committed-column
/// closings per head. RLD18 owns the `z -> av_mm(h)` route.
pub fn verify_wo_raised_finals<C: ChallengeField, F: FsChain>(
    layer: u32,
    log_n: u32,
    specs: &[WoHeadSpec<C>],
    proof: &WoRaisedFinalsProof<C>,
    ch: &mut F,
) -> Result<WoRaisedFinalsOut<C>, RldRefusal> {
    if C::DEGREE != 3 {
        return Err(RldRefusal::MaskTerm(
            "F-1 wo raised finals requires GF(p^3) (C::DEGREE == 3)".into(),
        ));
    }
    if specs.is_empty() || proof.heads.len() != specs.len() {
        return Err(RldRefusal::WoShape(format!(
            "wo heads len {} != specs len {}",
            proof.heads.len(),
            specs.len()
        )));
    }

    // Screen all shapes and global R-S uniqueness before touching the transcript.
    let mut seen_rs: BTreeSet<u32> = BTreeSet::new();
    for (hi, hs) in specs.iter().enumerate() {
        let n = hs.rho_wo.len();
        if n == 0 || hs.tau.len() != n || hs.r_out.len() != n {
            return Err(RldRefusal::WoShape(format!("head {hi} point length mismatch")));
        }
        if hs.out_frac < hs.num_frac {
            return Err(RldRefusal::ReqFracOrder { head: hs.head });
        }
        if hs.tail_coords[0] == hs.tail_coords[1]
            || hs.tail_coords[0] == hs.tail_coords[2]
        {
            return Err(RldRefusal::WoShape(format!(
                "head {hi} sg tail coordinate collides with magnitude tail"
            )));
        }
        for (si, (&tc, &q)) in hs.tail_coords.iter().zip(hs.rs_groups.iter()).enumerate() {
            if tc >= n {
                return Err(RldRefusal::WoShape(format!(
                    "head {hi} slot {si} tail_coord {tc} >= n {n}"
                )));
            }
            if !seen_rs.insert(q) {
                return Err(RldRefusal::WoDuplicateMask { rs_group: q });
            }
        }
    }

    let mut dom = [0u8; 8];
    dom[0..4].copy_from_slice(&layer.to_le_bytes());
    dom[4..8].copy_from_slice(&(specs.len() as u32).to_le_bytes());
    ch.absorb(TAG_T39B_WO_DOMAIN, &dom);

    let mut sigma_values = Vec::with_capacity(specs.len());
    let mut column_claims = Vec::with_capacity(specs.len() * WO_HEAD_FINALS);

    for (hi, (hs, pf)) in specs.iter().zip(proof.heads.iter()).enumerate() {
        absorb_ext(ch, TAG_T39B_WO_FINALS, &pf.hats);

        let mut kaps = [C::zero(); WO_HEAD_FINALS];
        for si in 0..WO_HEAD_FINALS {
            let r = hs.rho_wo[hs.tail_coords[si]];
            let k = r * (C::one() - r);
            if k.is_zero() {
                return Err(RldRefusal::WoKappaZero { head: hi, slot: si });
            }
            kaps[si] = k;
        }

        let [sg, mlo, mhi] = pf.hats;
        let eq_tau = eq_eval(&hs.tau, &hs.rho_wo)
            .ok_or_else(|| RldRefusal::WoShape("eq_tau mismatch".into()))?;
        let eq_out = eq_eval(&hs.r_out, &hs.rho_wo)
            .ok_or_else(|| RldRefusal::WoShape("eq_out mismatch".into()))?;
        let m = mlo + pow2::<C>(hs.rt as i64) * mhi;
        let two = C::from(2u64);
        let phi_wo_hat =
            hs.nu * eq_tau * sg * (sg - C::one()) + hs.eps_req * eq_out * (C::one() - two * sg) * m;
        sigma_values.push(hs.v_wo - hs.eps_full * phi_wo_hat);

        // Emit committed-column closings for [sg, mlo, mhi].
        let log_size = hs.rho_wo.len() as u32;
        for si in 0..WO_HEAD_FINALS {
            let mask_term = r_s_scalar_term(log_n, hs.rs_groups[si] as u64, kaps[si])
                .ok_or_else(|| RldRefusal::MaskTerm(format!("wo head {hi} slot {si}")))?;
            column_claims.push(LinClaim {
                terms: vec![
                    LinTerm {
                        oracle: hs.oracle,
                        offset: hs.col_offsets[si],
                        log_size,
                        point: hs.rho_wo.clone(),
                        coef: C::one(),
                    },
                    mask_term,
                ],
                value: pf.hats[si],
            });
        }
    }

    Ok(WoRaisedFinalsOut { sigma_values, column_claims })
}

// -----------------------------------------------------------------------------
// 3. N3-SINKG-IP-F6 16-round masked inner-product verifier
// -----------------------------------------------------------------------------

/// Exact production 65,536-entry BF16 `f = 21` `ModeTTable` (`SQ0, SQ1, BIG`), cached once.
pub fn sink_g_prod_table() -> Result<&'static ModeTTable, RldRefusal> {
    static PROD_TAB: OnceLock<Result<ModeTTable, &'static str>> = OnceLock::new();
    let cached = PROD_TAB.get_or_init(|| {
        let q = CastQuantizer {
            ty: TYPE_BF16,
            grid: GRID_PIERRE_BF16,
            tie: TIE_AWAY,
            zero: ZERO_Z1,
            f: 21,
            saturable: 0,
        };
        let ct = cast_table::derive(&q).ok_or("production BF16 f=21 CodeTable derivation failed")?;
        let p = ModeTParams::production();
        ModeTTable::from_code_table(&p, &ct)
            .map_err(|_| "production ModeTTable from BF16 f=21 failed")
    });
    match cached {
        Ok(tab) => Ok(tab),
        Err(msg) => Err(RldRefusal::SinkGShape((*msg).into())),
    }
}

/// Exact public evaluation `G_tab~(r_g)` over all 65,536 BF16 codes (`SQ0 + lam1*SQ1 + lam2*BIG`).
pub fn sink_g_tab_mle<C: ChallengeField>(
    table: &ModeTTable,
    lambda1: C,
    lambda2: C,
    r_g: &[C],
) -> Result<C, RldRefusal> {
    if r_g.len() != SINK_G_ROUNDS
        || table.sq0.len() != NCODES
        || table.sq1.len() != NCODES
        || table.big.len() != NCODES
    {
        return Err(RldRefusal::SinkGShape(format!(
            "SinkG table/point shape mismatch (r_g={}, sq0={})",
            r_g.len(),
            table.sq0.len()
        )));
    }
    let sq0_b: Vec<B> = table.sq0.iter().map(|&v| B::from(v)).collect();
    let sq1_b: Vec<B> = table.sq1.iter().map(|&v| B::from(v)).collect();
    let big_b: Vec<B> = table.big.iter().map(|&v| B::from(v)).collect();
    let e0 = table_mle(&sq0_b, r_g)
        .ok_or_else(|| RldRefusal::SinkGShape("SinkG sq0 table_mle failed".into()))?;
    let e1 = table_mle(&sq1_b, r_g)
        .ok_or_else(|| RldRefusal::SinkGShape("SinkG sq1 table_mle failed".into()))?;
    let e2 = table_mle(&big_b, r_g)
        .ok_or_else(|| RldRefusal::SinkGShape("SinkG big table_mle failed".into()))?;
    Ok(e0 + lambda1 * e1 + lambda2 * e2)
}

/// Statement for `N3-SINKG-IP-F6`: proves `<Y_rho, G_tab> + kappa_g * m_G = a_g` on layer 15.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SinkGStatement<C> {
    pub layer: u32,
    pub log_n: u32,
    pub lambda1: C,
    pub lambda2: C,
    /// Masked inner-product claim `a_g = <Y_rho, G_tab> + kappa_g * m_G` from Mode T `SinkG`.
    pub a_g: C,
    /// Non-zero raising coefficient `kappa_g` of `m_G` from Mode T `SinkG`.
    pub kappa_g: C,
    /// Starting `R-B` frame of the 16 contiguous degree-2 round-mask frames.
    pub rb_start: u64,
    /// Layer-15 `R-S` group of `m_G` (`N3_MG_LAYER15_RS_GROUP = 16,383`).
    pub mg_rs_group: u32,
    /// Single-reader `R-S` group of `m_y` (allocated by `t39b_plan`, distinct from `mg_rs_group`).
    pub my_rs_group: u32,
}

/// Verified output of [`verify_sink_g_masked_ip`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SinkGVerifyOut<C> {
    /// Random 16-coordinate sum-check point `r_g in F^16`.
    pub r_g: Vec<C>,
    /// Public table evaluation `G_tab~(r_g)`.
    pub g_eval: C,
    /// Batch challenge `eps` and final raising factor `kap_y = r_g[15] * (1 - r_g[15])`.
    pub eps: C,
    pub kap_y: C,
    /// The 3 canonical `ORACLE_CAST_Y` `LinTerm`s at `26..28 << 16` with `coefs = G_tab~(r_g) * [1, X, X^2]`.
    pub y_rho_terms: [LinTerm<C>; 3],
    /// Closing 1 (`ORACLE_MAIN`): `H(r_g) + eps*2^-16*kappa_g*[m_G] = cur - eps*y_g_hat`.
    pub sigma_claim: LinClaim<C>,
    /// Closing 2 (`ORACLE_CAST_Y` + `ORACLE_MAIN`): `G_tab~(r_g)*[Y_rho~(r_g)] + kap_y*[m_y] = y_g_hat`.
    pub y_rho_claim: LinClaim<C>,
}

/// Verify `N3-SINKG-IP-F6`: 16-round degree-2 masked inner-product sum-check reducing
/// `<Y_rho, G_tab> + kappa_g * m_G = a_g` to a random point `r_g in F^16`, emitting the
/// 3 canonical `ORACLE_CAST_Y` `LinTerm`s at `26..28 << 16` scaled by public `G_tab~(r_g)`
/// (`coefs = G_tab~(r_g) * [1, X, X^2]`) plus single-reader mask claims on `m_G`, `m_y`,
/// and the 16 `R-B` frames.
pub fn verify_sink_g_masked_ip<C: ChallengeField, F: FsChain>(
    st: &SinkGStatement<C>,
    table: &ModeTTable,
    proof: &SinkGMaskedIpProof<C>,
    ch: &mut F,
) -> Result<SinkGVerifyOut<C>, RldRefusal> {
    if C::DEGREE != 3 {
        return Err(RldRefusal::MaskTerm("SinkG requires GF(p^3) (C::DEGREE == 3)".into()));
    }
    if st.kappa_g.is_zero() {
        return Err(RldRefusal::SinkGKappaZero);
    }
    if st.mg_rs_group == st.my_rs_group {
        return Err(RldRefusal::SinkGDuplicateMask { rs_group: st.mg_rs_group });
    }
    if table.sq0.len() != NCODES || table.sq1.len() != NCODES || table.big.len() != NCODES {
        return Err(RldRefusal::SinkGShape("ModeTTable must cover all 65,536 BF16 codes".into()));
    }

    // Bind statement into the FS chain before absorbing mu_t.
    ch.absorb(TAG_T39B_SINKG_DOMAIN, &st.layer.to_le_bytes());
    absorb_ext(ch, TAG_T39B_SINKG_DOMAIN, &[st.lambda1, st.lambda2, st.a_g, st.kappa_g]);

    absorb_ext(ch, TAG_T39B_SINKG_MU_T, &[proof.mu_t]);
    let eps = C::challenge(ch, TAG_T39B_SINKG_EPS);
    if eps.is_zero() {
        return Err(RldRefusal::SinkGEpsZero);
    }

    let mut cur = eps * st.a_g + proof.mu_t;
    let mut r_g = Vec::with_capacity(SINK_G_ROUNDS);
    for (j, rd) in proof.rounds.iter().enumerate() {
        if rd[0] + rd[1] != cur {
            return Err(RldRefusal::SinkGRoundSum { round: j });
        }
        absorb_ext(ch, TAG_T39B_SINKG_ROUND, rd);
        let r_j = C::challenge(ch, TAG_T39B_SINKG_CH);
        cur = interp_at(rd, r_j).ok_or_else(|| RldRefusal::SinkGShape("interp failed".into()))?;
        r_g.push(r_j);
    }

    absorb_ext(ch, TAG_T39B_SINKG_HAT, &[proof.y_g_hat]);
    let kap_y = r_g[SINK_G_ROUNDS - 1] * (C::one() - r_g[SINK_G_ROUNDS - 1]);
    if kap_y.is_zero() {
        return Err(RldRefusal::SinkGKappaZero);
    }

    let g_eval = sink_g_tab_mle(table, st.lambda1, st.lambda2, &r_g)?;

    // 3 canonical ORACLE_CAST_Y LinTerms at offsets 26..28 << 16 with coefs G_tab~(r_g) * [1, X, X^2].
    let y_rho_terms = [
        LinTerm {
            oracle: ORACLE_CAST_Y,
            offset: SINK_G_Y_RHO_BASE_OFFSET,
            log_size: SINK_G_ROUNDS as u32,
            point: r_g.clone(),
            coef: g_eval * C::basis(0),
        },
        LinTerm {
            oracle: ORACLE_CAST_Y,
            offset: SINK_G_Y_RHO_BASE_OFFSET + (1 << 16),
            log_size: SINK_G_ROUNDS as u32,
            point: r_g.clone(),
            coef: g_eval * C::basis(1),
        },
        LinTerm {
            oracle: ORACLE_CAST_Y,
            offset: SINK_G_Y_RHO_BASE_OFFSET + (2 << 16),
            log_size: SINK_G_ROUNDS as u32,
            point: r_g.clone(),
            coef: g_eval * C::basis(2),
        },
    ];

    // Closing 1 (SIGMA): H(r_g) + eps * 2^-16 * kappa_g * [m_G] = cur - eps * y_g_hat.
    let degs = [2usize; SINK_G_ROUNDS];
    let mut sigma_terms = e3_round_mask_terms_oracle1(st.log_n, st.rb_start, &degs, &r_g)
        .ok_or_else(|| RldRefusal::MaskTerm(format!("SinkG R-B start {}", st.rb_start)))?;
    let mg_coef = eps * pow2::<C>(-(SINK_G_ROUNDS as i64)) * st.kappa_g;
    sigma_terms.push(
        r_s_scalar_term(st.log_n, st.mg_rs_group as u64, mg_coef)
            .ok_or_else(|| RldRefusal::MaskTerm(format!("SinkG m_G q={}", st.mg_rs_group)))?,
    );
    let sigma_claim = LinClaim { terms: sigma_terms, value: cur - eps * proof.y_g_hat };

    // Closing 2 (Y_rho): G_tab~(r_g) * (Y_0 + X*Y_1 + X^2*Y_2)(r_g) + kap_y * [m_y] = y_g_hat.
    let my_term = r_s_scalar_term(st.log_n, st.my_rs_group as u64, kap_y)
        .ok_or_else(|| RldRefusal::MaskTerm(format!("SinkG m_y q={}", st.my_rs_group)))?;
    let y_rho_claim = LinClaim {
        terms: vec![
            y_rho_terms[0].clone(),
            y_rho_terms[1].clone(),
            y_rho_terms[2].clone(),
            my_term,
        ],
        value: proof.y_g_hat,
    };

    Ok(SinkGVerifyOut {
        r_g,
        g_eval,
        eps,
        kap_y,
        y_rho_terms,
        sigma_claim,
        y_rho_claim,
    })
}

// -----------------------------------------------------------------------------
// 4. Mode T v2 (0xF7, CC-39a) 16-round SinkG masked inner-product verifier
// -----------------------------------------------------------------------------

/// Exact production 65,536-entry BF16 `f = 21` Mode T v2 table `(SQ[0..5], BIG)`, cached once.
/// Each code with `|x| < 2^35` stores `x^2` as 5 base-`2^17` digits (`sq[0..4] < 2^17`, `sq[4] < 4`)
/// and `big = 0`; empty or `|x| >= 2^35` codes store `sq = [0; 5]` and `big = 1`.
pub fn sink_g_prod_table_v2() -> Result<&'static ([Vec<u64>; 5], Vec<u8>), RldRefusal> {
    static PROD_TAB_V2: OnceLock<Result<([Vec<u64>; 5], Vec<u8>), &'static str>> = OnceLock::new();
    let cached = PROD_TAB_V2.get_or_init(|| {
        let q = CastQuantizer {
            ty: TYPE_BF16,
            grid: GRID_PIERRE_BF16,
            tie: TIE_AWAY,
            zero: ZERO_Z1,
            f: 21,
            saturable: 0,
        };
        let ct = cast_table::derive(&q).ok_or("production BF16 f=21 CodeTable derivation failed")?;
        if ct.rows.len() != NCODES {
            return Err("production BF16 f=21 CodeTable row count != 65536");
        }
        let mut sq: [Vec<u64>; 5] = core::array::from_fn(|_| Vec::with_capacity(NCODES));
        let mut big = Vec::with_capacity(NCODES);
        let lim = 1u128 << 35;
        let mask = (1u128 << 17) - 1;
        for row in &ct.rows {
            if row.is_empty() {
                for col in &mut sq {
                    col.push(0);
                }
                big.push(1);
                continue;
            }
            let mag = (row.val as i128).unsigned_abs();
            if mag < lim {
                let mut v = mag * mag;
                for col in &mut sq {
                    col.push((v & mask) as u64);
                    v >>= 17;
                }
                big.push(0);
            } else {
                for col in &mut sq {
                    col.push(0);
                }
                big.push(1);
            }
        }
        Ok((sq, big))
    });
    match cached {
        Ok(tab) => Ok(tab),
        Err(msg) => Err(RldRefusal::SinkGShape((*msg).into())),
    }
}

/// Exact public evaluation `G_tab_v2~(r_g)` over all 65,536 BF16 codes:
/// `MLE(SQ[0] + lam[0]*SQ[1] + lam[1]*SQ[2] + lam[2]*SQ[3] + lam[3]*SQ[4] + lam[4]*BIG)(r_g)`.
pub fn sink_g_tab_mle_v2<C: ChallengeField>(
    sq: &[Vec<u64>; 5],
    big: &[u8],
    lambdas: &[C; 5],
    r_g: &[C],
) -> Result<C, RldRefusal> {
    if r_g.len() != SINK_G_ROUNDS
        || big.len() != NCODES
        || sq.iter().any(|col| col.len() != NCODES)
    {
        return Err(RldRefusal::SinkGShape(format!(
            "SinkG v2 table/point shape mismatch (r_g={}, sq0={}, big={})",
            r_g.len(),
            sq[0].len(),
            big.len()
        )));
    }
    let sq0_b: Vec<B> = sq[0].iter().map(|&v| B::from(v)).collect();
    let mut acc = table_mle(&sq0_b, r_g)
        .ok_or_else(|| RldRefusal::SinkGShape("SinkG v2 sq[0] table_mle failed".into()))?;
    for d in 1..5 {
        let sqd_b: Vec<B> = sq[d].iter().map(|&v| B::from(v)).collect();
        let ed = table_mle(&sqd_b, r_g)
            .ok_or_else(|| RldRefusal::SinkGShape(format!("SinkG v2 sq[{d}] table_mle failed")))?;
        acc += lambdas[d - 1] * ed;
    }
    let big_b: Vec<B> = big.iter().map(|&v| B::from(v)).collect();
    let e_big = table_mle(&big_b, r_g)
        .ok_or_else(|| RldRefusal::SinkGShape("SinkG v2 big table_mle failed".into()))?;
    acc += lambdas[4] * e_big;
    Ok(acc)
}

/// Statement for Mode T v2 (`0xF7`, CC-39a) `SinkG` masked inner-product: proves
/// `<Y_rho, G_tab_v2> + kappa_g * m_G = a_g` using 5 lambdas and an explicit `ORACLE_CAST_Y`
/// base offset (`24 << 16` for `X2` and `27 << 16` for `X3` in Step C; `26 << 16` in Step B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SinkGStatementV2<C> {
    pub layer: u32,
    pub log_n: u32,
    pub lambdas: [C; 5],
    /// Masked inner-product claim `a_g = <Y_rho, G_tab_v2> + kappa_g * m_G` from Mode T v2 `SinkG`.
    pub a_g: C,
    /// Non-zero raising coefficient `kappa_g` of `m_G` from Mode T v2 `SinkG`.
    pub kappa_g: C,
    /// Starting `R-B` frame of the 16 contiguous degree-2 round-mask frames.
    pub rb_start: u64,
    /// Layer `R-S` group of `m_G` (`16,383` for `X3`, `16,137` for `X2`).
    pub mg_rs_group: u32,
    /// Single-reader `R-S` group of `m_y` (allocated by `t39b_plan`, distinct from `mg_rs_group`:
    /// `10,834` for `X3`, `10,835` for `X2`).
    pub my_rs_group: u32,
    /// `ORACLE_CAST_Y` base offset of the 3 `Y_rho` base columns (`2^16`-aligned).
    pub y_rho_base_offset: u64,
}

impl<C> SinkGStatementV2<C> {
    /// Construct a site-parameterized Mode T v2 `SinkG` statement from the plan's [`SinkGSlots`]
    /// and canonical `c2p_y_rho_offset_at(stmt, site)`.
    pub fn for_site(
        stmt: u8,
        layer: u32,
        log_n: u32,
        site: crate::fasr_next::n3_iface::N3LayerSite,
        lambdas: [C; 5],
        a_g: C,
        kappa_g: C,
        slots: crate::fasr_next::t39b_plan::SinkGSlots,
    ) -> Self {
        Self {
            layer,
            log_n,
            lambdas,
            a_g,
            kappa_g,
            rb_start: slots.rb.start,
            mg_rs_group: slots.q_mg,
            my_rs_group: slots.q_my,
            y_rho_base_offset: crate::fasr_next::cast_exact::c2p_y_rho_offset_at(stmt, site),
        }
    }
}

fn absorb_sink_g_v2_domain<C: ChallengeField, F: FsChain>(
    ch: &mut F,
    st: &SinkGStatementV2<C>,
) {
    let mut dom = [0u8; 12];
    dom[..4].copy_from_slice(&st.layer.to_le_bytes());
    dom[4..].copy_from_slice(&st.y_rho_base_offset.to_le_bytes());
    ch.absorb(TAG_T39B_SINKG_DOMAIN, &dom);
    absorb_ext(
        ch,
        TAG_T39B_SINKG_DOMAIN,
        &[
            st.lambdas[0],
            st.lambdas[1],
            st.lambdas[2],
            st.lambdas[3],
            st.lambdas[4],
            st.a_g,
            st.kappa_g,
        ],
    );
}

/// Verify Mode T v2 (`0xF7`, CC-39a) `SinkG`: 16-round degree-2 masked inner-product sum-check
/// reducing `<Y_rho, G_tab_v2> + kappa_g * m_G = a_g` to a random point `r_g in F^16`, emitting
/// 3 canonical `ORACLE_CAST_Y` `LinTerm`s at `st.y_rho_base_offset + {0, 1, 2} << 16` scaled by
/// public `G_tab_v2~(r_g) * [1, X, X^2]` plus single-reader mask claims on `m_G`, `m_y`, and the
/// 16 `R-B` frames.
pub fn verify_sink_g_masked_ip_v2<C: ChallengeField, F: FsChain>(
    st: &SinkGStatementV2<C>,
    sq: &[Vec<u64>; 5],
    big: &[u8],
    proof: &SinkGMaskedIpProof<C>,
    ch: &mut F,
) -> Result<SinkGVerifyOut<C>, RldRefusal> {
    if C::DEGREE != 3 {
        return Err(RldRefusal::MaskTerm("SinkG v2 requires GF(p^3) (C::DEGREE == 3)".into()));
    }
    if st.kappa_g.is_zero() {
        return Err(RldRefusal::SinkGKappaZero);
    }
    if st.mg_rs_group == st.my_rs_group {
        return Err(RldRefusal::SinkGDuplicateMask { rs_group: st.mg_rs_group });
    }
    if big.len() != NCODES || sq.iter().any(|col| col.len() != NCODES) {
        return Err(RldRefusal::SinkGShape("SinkG v2 table must cover all 65,536 BF16 codes".into()));
    }
    let col_stride = 1u64 << SINK_G_ROUNDS;
    if st.y_rho_base_offset % col_stride != 0 {
        return Err(RldRefusal::SinkGShape(format!(
            "SinkG v2 y_rho_base_offset {} is not 2^{}-aligned",
            st.y_rho_base_offset, SINK_G_ROUNDS
        )));
    }
    let off1 = st
        .y_rho_base_offset
        .checked_add(col_stride)
        .ok_or_else(|| RldRefusal::SinkGShape("SinkG v2 y_rho_base_offset overflow".into()))?;
    let off2 = off1
        .checked_add(col_stride)
        .ok_or_else(|| RldRefusal::SinkGShape("SinkG v2 y_rho_base_offset overflow".into()))?;

    // Bind statement (layer, y_rho_base_offset, 5 lambdas, a_g, kappa_g) before absorbing mu_t.
    absorb_sink_g_v2_domain(ch, st);

    absorb_ext(ch, TAG_T39B_SINKG_MU_T, &[proof.mu_t]);
    let eps = C::challenge(ch, TAG_T39B_SINKG_EPS);
    if eps.is_zero() {
        return Err(RldRefusal::SinkGEpsZero);
    }

    let mut cur = eps * st.a_g + proof.mu_t;
    let mut r_g = Vec::with_capacity(SINK_G_ROUNDS);
    for (j, rd) in proof.rounds.iter().enumerate() {
        if rd[0] + rd[1] != cur {
            return Err(RldRefusal::SinkGRoundSum { round: j });
        }
        absorb_ext(ch, TAG_T39B_SINKG_ROUND, rd);
        let r_j = C::challenge(ch, TAG_T39B_SINKG_CH);
        cur = interp_at(rd, r_j).ok_or_else(|| RldRefusal::SinkGShape("interp failed".into()))?;
        r_g.push(r_j);
    }

    absorb_ext(ch, TAG_T39B_SINKG_HAT, &[proof.y_g_hat]);
    let kap_y = r_g[SINK_G_ROUNDS - 1] * (C::one() - r_g[SINK_G_ROUNDS - 1]);
    if kap_y.is_zero() {
        return Err(RldRefusal::SinkGKappaZero);
    }

    let g_eval = sink_g_tab_mle_v2(sq, big, &st.lambdas, &r_g)?;

    let y_rho_terms = [
        LinTerm {
            oracle: ORACLE_CAST_Y,
            offset: st.y_rho_base_offset,
            log_size: SINK_G_ROUNDS as u32,
            point: r_g.clone(),
            coef: g_eval * C::basis(0),
        },
        LinTerm {
            oracle: ORACLE_CAST_Y,
            offset: off1,
            log_size: SINK_G_ROUNDS as u32,
            point: r_g.clone(),
            coef: g_eval * C::basis(1),
        },
        LinTerm {
            oracle: ORACLE_CAST_Y,
            offset: off2,
            log_size: SINK_G_ROUNDS as u32,
            point: r_g.clone(),
            coef: g_eval * C::basis(2),
        },
    ];

    let degs = [2usize; SINK_G_ROUNDS];
    let mut sigma_terms = e3_round_mask_terms_oracle1(st.log_n, st.rb_start, &degs, &r_g)
        .ok_or_else(|| RldRefusal::MaskTerm(format!("SinkG v2 R-B start {}", st.rb_start)))?;
    let mg_coef = eps * pow2::<C>(-(SINK_G_ROUNDS as i64)) * st.kappa_g;
    sigma_terms.push(
        r_s_scalar_term(st.log_n, st.mg_rs_group as u64, mg_coef)
            .ok_or_else(|| RldRefusal::MaskTerm(format!("SinkG v2 m_G q={}", st.mg_rs_group)))?,
    );
    let sigma_claim = LinClaim { terms: sigma_terms, value: cur - eps * proof.y_g_hat };

    let my_term = r_s_scalar_term(st.log_n, st.my_rs_group as u64, kap_y)
        .ok_or_else(|| RldRefusal::MaskTerm(format!("SinkG v2 m_y q={}", st.my_rs_group)))?;
    let y_rho_claim = LinClaim {
        terms: vec![
            y_rho_terms[0].clone(),
            y_rho_terms[1].clone(),
            y_rho_terms[2].clone(),
            my_term,
        ],
        value: proof.y_g_hat,
    };

    Ok(SinkGVerifyOut {
        r_g,
        g_eval,
        eps,
        kap_y,
        y_rho_terms,
        sigma_claim,
        y_rho_claim,
    })
}

/// Honest masked `SinkG` v2 prover helper (`test-support` only).
/// The summand on `{0,1}^16` is
/// `eps * (G_tab_v2 * Y_rho + X_15 * (1 - X_15) * m_y + 2^-16 * kappa_g * m_G) + sum_j h_j(X_j)`,
/// bound LSB first, where `h[j] = [c0, c1, c2]` are the monomial coefficients of round mask `j`.
#[cfg(any(test, feature = "test-support"))]
pub fn prove_sink_g_masked_ip_v2<C: ChallengeField, F: FsChain>(
    st: &SinkGStatementV2<C>,
    sq: &[Vec<u64>; 5],
    big: &[u8],
    y: &[C],
    h: &[[C; 3]],
    m_g: C,
    m_y: C,
    ch: &mut F,
) -> Result<SinkGMaskedIpProof<C>, RldRefusal> {
    if C::DEGREE != 3 {
        return Err(RldRefusal::MaskTerm("SinkG v2 requires GF(p^3) (C::DEGREE == 3)".into()));
    }
    if st.kappa_g.is_zero() {
        return Err(RldRefusal::SinkGKappaZero);
    }
    if st.mg_rs_group == st.my_rs_group {
        return Err(RldRefusal::SinkGDuplicateMask { rs_group: st.mg_rs_group });
    }
    if y.len() != NCODES
        || big.len() != NCODES
        || sq.iter().any(|col| col.len() != NCODES)
        || h.len() != SINK_G_ROUNDS
    {
        return Err(RldRefusal::SinkGShape(format!(
            "SinkG v2 prover shape mismatch (y={}, big={}, h={})",
            y.len(),
            big.len(),
            h.len()
        )));
    }
    let col_stride = 1u64 << SINK_G_ROUNDS;
    if st.y_rho_base_offset % col_stride != 0
        || st.y_rho_base_offset.checked_add(2 * col_stride).is_none()
    {
        return Err(RldRefusal::SinkGShape(format!(
            "SinkG v2 invalid y_rho_base_offset {}",
            st.y_rho_base_offset
        )));
    }

    let poly_at = |coeffs: &[C; 3], x: C| coeffs[0] + x * (coeffs[1] + x * coeffs[2]);
    let two_pow = |e: usize| C::from_base(B::from(1u64 << e));
    let kap = |x: C| x * (C::one() - x);

    absorb_sink_g_v2_domain(ch, st);

    let n = SINK_G_ROUNDS;
    let s01: Vec<C> = h.iter().map(|k| poly_at(k, C::zero()) + poly_at(k, C::one())).collect();
    let mu_t = s01.iter().copied().fold(C::zero(), |a, v| a + v) * two_pow(n - 1);
    absorb_ext(ch, TAG_T39B_SINKG_MU_T, &[mu_t]);
    let eps = C::challenge(ch, TAG_T39B_SINKG_EPS);
    if eps.is_zero() {
        return Err(RldRefusal::SinkGEpsZero);
    }

    let half = pow2::<C>(-1);
    let mut cst = eps * st.kappa_g * m_g * half;
    let mut gv: Vec<C> = (0..NCODES)
        .map(|k| {
            C::from_base(B::from(sq[0][k]))
                + st.lambdas[0].mul_base(B::from(sq[1][k]))
                + st.lambdas[1].mul_base(B::from(sq[2][k]))
                + st.lambdas[2].mul_base(B::from(sq[3][k]))
                + st.lambdas[3].mul_base(B::from(sq[4][k]))
                + st.lambdas[4].mul_base(B::from(big[k] as u64))
        })
        .collect();
    let mut yv: Vec<C> = y.to_vec();
    let mut prefix = C::zero();
    let mut kap_y = C::zero();
    let mut rounds = [[C::zero(); 3]; SINK_G_ROUNDS];
    let xs = [C::zero(), C::one(), C::from_base(B::from(2u64))];

    for j in 0..n {
        let mut prod = [C::zero(); 3];
        for m in 0..gv.len() / 2 {
            let (g0, g1, y0, y1) = (gv[2 * m], gv[2 * m + 1], yv[2 * m], yv[2 * m + 1]);
            prod[0] += g0 * y0;
            prod[1] += g1 * y1;
            prod[2] += (g1 + g1 - g0) * (y1 + y1 - y0);
        }
        let suffix = s01[j + 1..].iter().copied().fold(C::zero(), |a, v| a + v);
        let w_hi = two_pow(n - 1 - j);
        let w_lo = if j + 1 < n { two_pow(n - 2 - j) } else { C::zero() };
        for (k, &xe) in xs.iter().enumerate() {
            let mut v = eps * prod[k] + cst;
            if j + 1 == n {
                v += eps * kap(xe) * m_y;
            }
            v += w_hi * (prefix + poly_at(&h[j], xe)) + w_lo * suffix;
            rounds[j][k] = v;
        }
        absorb_ext(ch, TAG_T39B_SINKG_ROUND, &rounds[j]);
        let r_j = C::challenge(ch, TAG_T39B_SINKG_CH);
        prefix += poly_at(&h[j], r_j);
        gv = (0..gv.len() / 2)
            .map(|m| gv[2 * m] + r_j * (gv[2 * m + 1] - gv[2 * m]))
            .collect();
        yv = (0..yv.len() / 2)
            .map(|m| yv[2 * m] + r_j * (yv[2 * m + 1] - yv[2 * m]))
            .collect();
        cst *= half;
        kap_y = kap(r_j);
    }

    if kap_y.is_zero() {
        return Err(RldRefusal::SinkGKappaZero);
    }
    let y_g_hat = gv[0] * yv[0] + kap_y * m_y;
    absorb_ext(ch, TAG_T39B_SINKG_HAT, &[y_g_hat]);
    Ok(SinkGMaskedIpProof { mu_t, rounds, y_g_hat })
}
