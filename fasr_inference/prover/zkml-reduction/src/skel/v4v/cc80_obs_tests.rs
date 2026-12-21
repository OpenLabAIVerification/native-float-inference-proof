use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::fasr_next::c2p_verify::gf::{E as CvE, F as CvF};
use crate::fasr_next::c2p_verify::verify::{
    tags as c2p_tags, Claim as CvClaim, Commitment as CvCommitment, LinClaim as CvLinClaim,
    LinTerm as CvLinTerm, END_LAYER_FIELD,
};
use crate::fasr_next::field::{canon, ChallengeField, B};
use crate::fasr_next::fs::{FsChain, Tag};
use crate::fasr_next::msc::LinClaim as MscLinClaim;

/// One captured C2' prefix opening (`T1-T8`) from a live `run_layer_lin` or `O_end` execution.
#[derive(Clone, Debug)]
pub struct PrefixOpenObs {
    pub layer: u32,
    /// `(oracle, log_n, log_m, root)` in commitment order.
    pub oracles: Vec<(u32, u32, u32, [u8; 32])>,
    pub r_red: Vec<[u64; 3]>,
    pub alpha: [u64; 3],
    pub gamma: [u64; 3],
    pub n_values: usize,
    pub kappa: Vec<[u64; 3]>,
    /// Wire item 2 (`c2p/row_vals`) decoded as canonical `GF(p^3)` limbs (`sum_x 2^{log_m_x}`).
    pub row_vals: Vec<[u64; 3]>,
    /// Round-0 base-opening query indices drawn under `c2p/query` before the first tail round.
    pub base_open_queries: Vec<u64>,
    /// Count of tail-round query draws under `c2p/query`.
    pub tail_queries_count: usize,
}

#[derive(Clone, Debug)]
pub struct X7LiveObs {
    pub layer: u32,
    pub is_fp8: bool,
    pub fam_len: usize,
    pub y_terms_len: usize,
    pub k_p: usize,
    pub first_round: u64,
    pub has_down_place: bool,
    pub rho: Vec<[u64; 3]>,
}

#[derive(Clone, Debug)]
pub struct N3ClaimObs {
    /// `0` = X3, `1` = X2.
    pub site_code: u8,
    pub label: String,
    pub nd: u32,
    pub ns: u32,
    pub claim: CvLinClaim,
}

#[derive(Clone, Debug, Default)]
pub struct LayerObs {
    pub log_n: u32,
    /// `(oracle, log_n, log_m, root)` opened at `V4Verifier::finish`.
    pub commitments: Vec<(u32, u32, u32, [u8; 32])>,
    pub bf16_down_mu_t: Option<[u64; 3]>,
    pub fp8_x7_mu_t: Option<[u64; 3]>,
    pub x7_obs: Vec<X7LiveObs>,
    pub t39b_subclaims: Vec<(String, CvLinClaim)>,
    pub n3_tagged: Vec<N3ClaimObs>,
    pub port_lin: Vec<CvLinClaim>,
    pub full_lin: Vec<CvLinClaim>,
    pub n3_lin: Vec<CvLinClaim>,
    pub p7_lin: Vec<CvLinClaim>,
    pub den_lin: Vec<CvLinClaim>,
    pub t39b_lin: Vec<CvLinClaim>,
    pub merged_lin: Vec<CvLinClaim>,
    pub ol_digest_count: usize,
    pub ol_digest_hex: String,
    pub single_claims_count: usize,
    pub den_reg_base: u64,
    pub den_pad_base: u64,
    pub den_pad_end: u64,
    pub den_mask_base: u64,
    pub den_mask_end: u64,
    pub prefix_open: Option<PrefixOpenObs>,
}

/// Captured live `O_end` verification state (`Doors::Record`).
#[derive(Clone, Debug, Default)]
pub struct OendObs {
    pub model_root: [u8; 32],
    pub boundary_root: [u8; 32],
    pub t_digest_before: [u8; 32],
    pub oend_ch_digest: [u8; 32],
    pub oend_ol_digest_count: usize,
    pub oend_ol_digest_hex: String,
    pub commitments: Vec<(u32, u32, u32, [u8; 32])>,
    pub model_claims: Vec<CvClaim>,
    pub boundary_claims: Vec<CvClaim>,
    pub lin_claims: Vec<CvLinClaim>,
    /// Per-claim source tag aligned 1:1 with `lin_claims` (`"msc"`, `"mixed_head_p312"`,
    /// `"mixed_head_p4"`, `"mixed_n3_v7"`, `"rowscale_joined"`, `"logit_joined"`, `"direct_lin"`).
    pub lin_tags: Vec<&'static str>,
    /// `(binder_name, start_idx_in_lin_claims, end_idx_in_lin_claims)`.
    pub binder_ranges: Vec<(String, usize, usize)>,
    pub prefix_open: Option<PrefixOpenObs>,
}

#[derive(Clone, Debug, Default)]
pub struct Cc80Obs {
    pub layers: BTreeMap<u32, LayerObs>,
    pub oend: OendObs,
}

thread_local! {
    static OBS: RefCell<Option<Cc80Obs>> = const { RefCell::new(None) };
}

pub struct ObsGuard;

impl Drop for ObsGuard {
    fn drop(&mut self) {
        OBS.with(|slot| *slot.borrow_mut() = None);
    }
}

pub fn start() -> ObsGuard {
    OBS.with(|slot| *slot.borrow_mut() = Some(Cc80Obs::default()));
    ObsGuard
}

pub fn take() -> Option<Cc80Obs> {
    OBS.with(|slot| slot.borrow_mut().take())
}

#[inline(always)]
pub fn is_active() -> bool {
    OBS.with(|slot| slot.borrow().is_some())
}

/// Convert `c2p_verify::gf::E` to canonical `[u64; 3]` limbs.
#[inline]
pub fn cv_e_limbs(e: CvE) -> [u64; 3] {
    [e.0[0].to_u64(), e.0[1].to_u64(), e.0[2].to_u64()]
}

/// Convert any `ChallengeField` value (`k = 2` or `k = 3`) to `[u64; 3]` canonical limbs.
pub fn cf_limbs<C: ChallengeField>(x: C) -> [u64; 3] {
    let cs = x.coords();
    let mut out = [0u64; 3];
    for (i, &c) in cs.iter().take(3).enumerate() {
        out[i] = canon(c);
    }
    out
}

/// Convert `ChallengeField` (`DEGREE == 3`) to `c2p_verify::gf::E`, panicking on non-canonical limbs.
fn cf_to_cv_e_strict<C: ChallengeField>(x: C) -> CvE {
    assert_eq!(C::DEGREE, 3, "cc80_obs requires GF(p^3) ChallengeField");
    let mut b = [0u8; 24];
    x.write_le(&mut b);
    CvE::from_bytes(&b).expect("cc80_obs: non-canonical GF(p^3) element")
}

/// Convert `msc::LinClaim<C>` (`DEGREE == 3`) to `c2p_verify::verify::LinClaim` without silent drops.
fn msc_to_cv_lin_strict<C: ChallengeField>(c: &MscLinClaim<C>) -> CvLinClaim {
    let mut terms = Vec::with_capacity(c.terms.len());
    for t in &c.terms {
        let mut point = Vec::with_capacity(t.point.len());
        for &p in &t.point {
            point.push(cf_to_cv_e_strict(p));
        }
        terms.push(CvLinTerm {
            oracle: t.oracle,
            offset: t.offset,
            log_size: t.log_size,
            point,
            coef: cf_to_cv_e_strict(t.coef),
        });
    }
    CvLinClaim {
        terms,
        value: cf_to_cv_e_strict(c.value),
    }
}

pub struct PrefixChainTap<'a, F: FsChain + ?Sized> {
    inner: &'a mut F,
    layer: u32,
    oracles: Vec<(u32, u32, u32, [u8; 32])>,
    gamma: Option<CvE>,
    r_red: Vec<CvE>,
    row_vals: Vec<[u64; 3]>,
    alpha: Option<CvE>,
    base_open_queries: Vec<u64>,
    tail_queries_count: usize,
    in_tail: bool,
}

impl<'a, F: FsChain + ?Sized> PrefixChainTap<'a, F> {
    pub fn new(inner: &'a mut F, layer: u32, cs: &[CvCommitment]) -> Self {
        let oracles = cs
            .iter()
            .map(|c| (c.oracle, c.log_n, c.log_m, c.root))
            .collect();
        Self {
            inner,
            layer,
            oracles,
            gamma: None,
            r_red: Vec::new(),
            row_vals: Vec::new(),
            alpha: None,
            base_open_queries: Vec::new(),
            tail_queries_count: 0,
            in_tail: false,
        }
    }

    pub fn finish(self) {
        if !is_active() {
            return;
        }
        let ell_max = self
            .oracles
            .iter()
            .map(|&(_, log_n, log_m, _)| log_n.saturating_sub(log_m))
            .max()
            .unwrap_or(0);
        let kappa: Vec<[u64; 3]> = self
            .oracles
            .iter()
            .map(|&(_, log_n, log_m, _)| {
                let stretch = ell_max.saturating_sub(log_n.saturating_sub(log_m)) as usize;
                let mut acc = CvE::ONE;
                for &rb in self.r_red.iter().take(stretch) {
                    acc = acc * (CvE::ONE - rb);
                }
                cv_e_limbs(acc)
            })
            .collect();
        let rec = PrefixOpenObs {
            layer: self.layer,
            oracles: self.oracles,
            r_red: self.r_red.iter().copied().map(cv_e_limbs).collect(),
            alpha: cv_e_limbs(self.alpha.expect("cc80_obs: C2' opening missing c2p/alpha")),
            gamma: cv_e_limbs(self.gamma.expect("cc80_obs: C2' opening missing c2p/gamma")),
            n_values: self.row_vals.len(),
            kappa,
            row_vals: self.row_vals,
            base_open_queries: self.base_open_queries,
            tail_queries_count: self.tail_queries_count,
        };
        OBS.with(|slot| {
            if let Some(obs) = slot.borrow_mut().as_mut() {
                if self.layer == END_LAYER_FIELD {
                    obs.oend.prefix_open = Some(rec);
                } else {
                    obs.layers.entry(self.layer).or_default().prefix_open = Some(rec);
                }
            }
        });
    }
}

fn coords_to_cv_e(c: &[B]) -> CvE {
    assert_eq!(c.len(), 3, "cc80_obs: expected 3 coordinates for GF(p^3) challenge");
    let f = |i: usize| CvF::from_canonical(canon(c[i])).expect("cc80_obs: canonical limb");
    CvE([f(0), f(1), f(2)])
}

impl<F: FsChain + ?Sized> FsChain for PrefixChainTap<'_, F> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        if tag == c2p_tags::ROW_VALS {
            assert_eq!(
                payload.len() % 24,
                0,
                "cc80_obs: c2p/row_vals payload not a multiple of 24 bytes"
            );
            self.row_vals.clear();
            for chunk in payload.chunks_exact(24) {
                let e = CvE::from_bytes(chunk).expect("cc80_obs: non-canonical row_val");
                self.row_vals.push(cv_e_limbs(e));
            }
        }
        self.inner.absorb(tag, payload);
    }

    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        let out = self.inner.squeeze_coords(tag, k);
        if tag == c2p_tags::GAMMA {
            self.gamma = Some(coords_to_cv_e(&out));
        } else if tag == c2p_tags::RED_CH {
            self.r_red.push(coords_to_cv_e(&out));
        } else if tag == c2p_tags::ALPHA {
            self.alpha = Some(coords_to_cv_e(&out));
        } else if tag == c2p_tags::COMB || tag == c2p_tags::SC_CH {
            self.in_tail = true;
        }
        out
    }

    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        let q = self.inner.index(tag, n);
        if tag == c2p_tags::QUERY {
            if !self.in_tail {
                self.base_open_queries.push(q);
            } else {
                self.tail_queries_count += 1;
            }
        }
        q
    }

    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }

    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.inner.tx_state()
    }

    fn den_row_point(&mut self, n: usize) {
        self.inner.den_row_point(n);
    }
}

/// Record wire-decoded per-layer `mu_t` values staged in `V4Verifier::begin`.
pub fn record_layer_mu_ts(layer: u32, bf16_down_mu_t: Option<[u64; 3]>, fp8_x7_mu_t: Option<[u64; 3]>) {
    OBS.with(|slot| {
        if let Some(obs) = slot.borrow_mut().as_mut() {
            let entry = obs.layers.entry(layer).or_default();
            entry.bf16_down_mu_t = bf16_down_mu_t;
            entry.fp8_x7_mu_t = fp8_x7_mu_t;
        }
    });
}

pub fn record_x7(x: X7LiveObs) {
    OBS.with(|slot| {
        if let Some(obs) = slot.borrow_mut().as_mut() {
            obs.layers.entry(x.layer).or_default().x7_obs.push(x);
        }
    });
}

/// Record tagged T39b subclaims (`rp`, `rld18`, `rld23`, `gate`, `b1`, `wo`, `cp8`, `cp16`, `b1_pow`).
/// Panics explicitly on any non-GF(p^3) or non-canonical conversion failure (zero silent drops).
pub fn record_t39b_subclaims<C: ChallengeField>(layer: u32, tag: &str, claims: &[MscLinClaim<C>]) {
    if !is_active() {
        return;
    }
    let converted: Vec<(String, CvLinClaim)> = claims
        .iter()
        .map(|c| (tag.to_string(), msc_to_cv_lin_strict(c)))
        .collect();
    if converted.is_empty() {
        return;
    }
    OBS.with(|slot| {
        if let Some(obs) = slot.borrow_mut().as_mut() {
            obs.layers.entry(layer).or_default().t39b_subclaims.extend(converted);
        }
    });
}

/// Record one tagged N3 Mode T v2 / SinkG layer claim.
pub fn record_n3_layer_claim(layer: u32, site_code: u8, label: String, nd: u32, ns: u32, claim: &CvLinClaim) {
    if !is_active() {
        return;
    }
    OBS.with(|slot| {
        if let Some(obs) = slot.borrow_mut().as_mut() {
            obs.layers.entry(layer).or_default().n3_tagged.push(N3ClaimObs {
                site_code,
                label,
                nd,
                ns,
                claim: claim.clone(),
            });
        }
    });
}

/// Record Part F pre-aggregation claim splits (`port`, `full`, `n3`, `p7`) for layer `l`.
pub fn record_layer_part_f(
    layer: u32,
    log_n: u32,
    port_lin: &[CvLinClaim],
    full_lin: &[CvLinClaim],
    n3_lin: &[CvLinClaim],
    p7_lin: &[CvLinClaim],
) {
    if !is_active() {
        return;
    }
    OBS.with(|slot| {
        if let Some(obs) = slot.borrow_mut().as_mut() {
            let entry = obs.layers.entry(layer).or_default();
            entry.log_n = log_n;
            entry.port_lin = port_lin.to_vec();
            entry.full_lin = full_lin.to_vec();
            entry.n3_lin = n3_lin.to_vec();
            entry.p7_lin = p7_lin.to_vec();
        }
    });
}

/// Record Den, T39b, merged canonical linear claims, `[OL_DIGEST]`, commitments, and single-claim
/// count opened by `V4Verifier::finish`.
#[allow(clippy::too_many_arguments)]
pub fn record_layer_finish(
    layer: u32,
    log_n: u32,
    cs: &[CvCommitment],
    den_lin: &[CvLinClaim],
    t39b_lin: &[CvLinClaim],
    merged_lin: &[CvLinClaim],
    ol_digest_count: usize,
    ol_digest_hex: String,
    single_claims_count: usize,
) {
    if !is_active() {
        return;
    }
    OBS.with(|slot| {
        if let Some(obs) = slot.borrow_mut().as_mut() {
            let entry = obs.layers.entry(layer).or_default();
            entry.log_n = log_n;
            entry.commitments = cs.iter().map(|c| (c.oracle, c.log_n, c.log_m, c.root)).collect();
            entry.den_lin = den_lin.to_vec();
            entry.t39b_lin = t39b_lin.to_vec();
            entry.merged_lin = merged_lin.to_vec();
            entry.ol_digest_count = ol_digest_count;
            entry.ol_digest_hex = ol_digest_hex;
            entry.single_claims_count = single_claims_count;
        }
    });
}

/// Record the live verifier's `DenRegistry` pad and DB mask cell ranges on `ORACLE_LAYER_MAIN`.
pub fn record_layer_den_layout(
    layer: u32,
    den_reg_base: u64,
    den_pad_base: u64,
    den_pad_end: u64,
    den_mask_base: u64,
    den_mask_end: u64,
) {
    if !is_active() {
        return;
    }
    OBS.with(|slot| {
        if let Some(obs) = slot.borrow_mut().as_mut() {
            let entry = obs.layers.entry(layer).or_default();
            entry.den_reg_base = den_reg_base;
            entry.den_pad_base = den_pad_base;
            entry.den_pad_end = den_pad_end;
            entry.den_mask_base = den_mask_base;
            entry.den_mask_end = den_mask_end;
        }
    });
}

/// Record or overwrite the source tag of `Lambda::lin[idx]` during `O_end` claim collection.
pub fn record_oend_lin_tag(idx: usize, tag: &'static str) {
    if !is_active() {
        return;
    }
    OBS.with(|slot| {
        if let Some(obs) = slot.borrow_mut().as_mut() {
            if idx == obs.oend.lin_tags.len() {
                obs.oend.lin_tags.push(tag);
            } else if idx < obs.oend.lin_tags.len() {
                obs.oend.lin_tags[idx] = tag;
            } else {
                obs.oend.lin_tags.resize(idx + 1, "unknown");
                obs.oend.lin_tags[idx] = tag;
            }
        }
    });
}

/// Record a named `O_end` binder range `[start, end)` inside `Lambda::lin`.
pub fn record_oend_binder_range(binder: &str, start: usize, end: usize) {
    if !is_active() || start == end {
        return;
    }
    OBS.with(|slot| {
        if let Some(obs) = slot.borrow_mut().as_mut() {
            obs.oend.binder_ranges.push((binder.to_string(), start, end));
        }
    });
}

/// Record the final `O_end` roots, transcript digests, `[OEND_DIGEST]`, commitments, and complete
/// `Lambda` claim sink.
#[allow(clippy::too_many_arguments)]
pub fn record_oend_final(
    model_root: [u8; 32],
    boundary_root: [u8; 32],
    t_digest_before: [u8; 32],
    oend_ch_digest: [u8; 32],
    oend_ol_digest_count: usize,
    oend_ol_digest_hex: String,
    cs: &[CvCommitment],
    model_claims: &[CvClaim],
    boundary_claims: &[CvClaim],
    lin_claims: &[CvLinClaim],
) {
    if !is_active() {
        return;
    }
    OBS.with(|slot| {
        if let Some(obs) = slot.borrow_mut().as_mut() {
            obs.oend.model_root = model_root;
            obs.oend.boundary_root = boundary_root;
            obs.oend.t_digest_before = t_digest_before;
            obs.oend.oend_ch_digest = oend_ch_digest;
            obs.oend.oend_ol_digest_count = oend_ol_digest_count;
            obs.oend.oend_ol_digest_hex = oend_ol_digest_hex;
            obs.oend.commitments = cs.iter().map(|c| (c.oracle, c.log_n, c.log_m, c.root)).collect();
            obs.oend.model_claims = model_claims.to_vec();
            obs.oend.boundary_claims = boundary_claims.to_vec();
            obs.oend.lin_claims = lin_claims.to_vec();
        }
    });
}
