use super::gf::{E, F};
use super::v4::{reg_statement, verify_reg};
use super::verify::{
    Claim, Commitment, LinClaim, LinTerm, Params, RegOpen, Refusal as C2Refusal, ORACLE_MODEL, ORACLE_REG_A,
    ORACLE_REG_H, ORACLE_REG_MASK_JOINT, ORACLE_REG_TOY_R, ORACLE_REG_Z, END_LAYER_FIELD, FIELD_GF3,
    MODE_H1K3E, SETTLED,
};
use crate::fasr_next::fs::Blake3Chain;
use zkml_verifier::registration_v4::v6zk::{Refusal, NAME_C2P_OPENING, NAME_PCS_KIND, NAME_REG_MALFORMED, NAME_RV_RANGE};
use zkml_verifier::registration_v4::wrange::{
    sha256, ClaimPoint, Gl, JointCtx, JointOpening, Layout, OpenClaim, OpenWhich, E3, LAYOUT_LLAMA32_1B, PCS_C2P_V6,
};
use zkml_verifier::Root;

/// One oracle of a registration opening: its id and its commitment shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OSpec {
    pub oracle: u32,
    pub log_n: u32,
    pub log_m: u32,
}

/// The shapes and cell layouts of the oracles of a registration (derived from the public
/// [`Layout`], never from a file).
///
/// Cells: `R_R = [x]`; `R_A = [a', mu]`; `R_H = [h_0, h_1, h_2, M_0, M_1, M_2]`; `R_Z = [z, M_0,
/// M_1, M_2]`, `x`, `a'`, `mu`, `z`, `h_t` of `2^n` cells, `M_t` of `mask_len` cells. Above them,
/// at the top of every commitment, sits the engine pad slot (`pad_coeffs << log_m` cells).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegPlan {
    /// A test layout (oracle 10 for `R_R`, every oracle `(21, 2)`); false for the real layout.
    pub toy: bool,
    pub n: u32,
    pub mask_len: u64,
    pub r: OSpec,
    pub a: OSpec,
    pub h: OSpec,
    pub z: OSpec,
    /// The 1 mask of the joint opening (oracle 13).
    pub mask: OSpec,
}

/// Largest `ell` of a hiding opening (the lemmas stop at 25).
const ELL_CAP: u32 = 25;
/// The `(log_n, log_m)` of every toy oracle: `ell = 19` (the mode-7 floor), 4 rows.
const TOY_SHAPE: (u32, u32) = (21, 2);
/// Pad coefficients of a data row (mode 7).
const PAD_E: u64 = 2048;

fn bad(why: impl Into<String>) -> Refusal {
    Refusal { name: NAME_REG_MALFORMED, site: "C2' joint opening", detail: why.into() }
}

fn ceil_log2(x: u64) -> u32 {
    64 - x.saturating_sub(1).leading_zeros()
}

/// The smallest commitment `(log_n, log_m)` that holds `data` cells under `PAD_E` pad coefficients
/// per row with `ell <= ELL_CAP`.
fn fit(data: u64) -> Option<(u32, u32)> {
    (1..=8u32).find_map(|log_m| {
        let log_n = ceil_log2(data + (PAD_E << log_m));
        let ell = log_n - log_m;
        (ell <= ELL_CAP && (1u64 << ell) > PAD_E).then_some((log_n, log_m))
    })
}

impl RegPlan {
    /// The plan of `layout`. The real layout (id 1) is the production plan; the toy layouts are a
    /// test plan and are refused when `toy` is false (and the real layout when it is true).
    pub fn new(layout: &Layout, toy: bool) -> Result<RegPlan, Refusal> {
        let real = layout.id == LAYOUT_LLAMA32_1B;
        if real == toy {
            return Err(bad(if real {
                "the real layout is read by the production opener only"
            } else {
                "a toy layout is refused by the production opener"
            }));
        }
        let n = layout.n_vars;
        let cube = 1u64 << n;
        let ml = layout.mask_len() as u64;
        let (r, a, h, z);
        if real {
            // The registered model oracle (31, 6): the layout pad region [2^31 - 2^25, 2^31)
            // equals the engine pad slot of oracle 5 (single pad source from k_R via RowStream).
            // R-WRANGE emits 1 whole-cube (0, 31) linear term on ORACLE_MODEL in RegOpen::Joint,
            // accounted in Z-L0 (d') (65,473 <= 65,536, enforced by PT-66 charge_open).
            if n != 31 || layout.pad_vars != 25 {
                return Err(bad("the real layout is not a 31-variable cube with a 2^25 pad slot"));
            }
            r = OSpec { oracle: ORACLE_MODEL, log_n: 31, log_m: 6 };
            let ad = |oracle, data| fit(data).map(|(log_n, log_m)| OSpec { oracle, log_n, log_m }).ok_or_else(|| bad("oracle does not fit"));
            a = ad(ORACLE_REG_A, 2 * cube)?;
            h = ad(ORACLE_REG_H, 3 * cube + 3 * ml)?;
            z = ad(ORACLE_REG_Z, cube + 3 * ml)?;
        } else {
            let sp = |oracle, data: u64| {
                if data + (PAD_E << TOY_SHAPE.1) > 1u64 << TOY_SHAPE.0 {
                    return Err(bad("toy oracle does not fit"));
                }
                Ok(OSpec { oracle, log_n: TOY_SHAPE.0, log_m: TOY_SHAPE.1 })
            };
            r = sp(ORACLE_REG_TOY_R, cube)?;
            a = sp(ORACLE_REG_A, 2 * cube)?;
            h = sp(ORACLE_REG_H, 3 * cube + 3 * ml)?;
            z = sp(ORACLE_REG_Z, cube + 3 * ml)?;
        }
        let ell = |s: &OSpec| s.log_n - s.log_m;
        let e = [&r, &a, &h, &z].iter().map(|s| ell(s)).max().expect("non-empty");
        let mask = OSpec { oracle: ORACLE_REG_MASK_JOINT, log_n: e + 1, log_m: 1 };
        Ok(RegPlan { toy, n, mask_len: ml, r, a, h, z, mask })
    }

    /// The oracles of the 1 joint opening in ascending id order, the mask last.
    pub fn open_specs(&self) -> Vec<OSpec> {
        if self.toy {
            vec![self.a, self.h, self.r, self.z, self.mask]
        } else {
            vec![self.r, self.a, self.h, self.z, self.mask]
        }
    }

    /// The statement shapes `(oracle, log_n, log_m)` of the opening.
    pub fn shapes(&self) -> Vec<(u32, u32, u32)> {
        self.open_specs().iter().map(|s| (s.oracle, s.log_n, s.log_m)).collect()
    }

    pub fn reg_open(&self) -> RegOpen {
        if self.toy { RegOpen::JointToy } else { RegOpen::Joint }
    }

    /// Where vector `vi` of root `root` of an argument sits: `(oracle, block starts per coordinate)`.
    /// `None` for a vector the argument does not read (norm: `R_R` and `mu`).
    pub fn vec_map(&self, which: OpenWhich, root: usize, vi: usize) -> Option<(u32, Vec<u64>)> {
        let cube = 1u64 << self.n;
        let m3 = |base: u64| (0..3).map(|t| base + t * self.mask_len).collect::<Vec<u64>>();
        match (which, root, vi) {
            (OpenWhich::Range, 0, 0) => Some((self.r.oracle, vec![0])),
            (OpenWhich::Range, 1, 0) | (OpenWhich::Norm, 1, 0) => Some((self.a.oracle, vec![0])),
            (OpenWhich::Range, 1, 1) => Some((self.a.oracle, vec![cube])),
            (OpenWhich::Range, 2, 0) => Some((self.h.oracle, vec![0, cube, 2 * cube])),
            (OpenWhich::Range, 2, 1) => Some((self.h.oracle, m3(3 * cube))),
            (OpenWhich::Norm, 2, 0) => Some((self.z.oracle, vec![0])),
            (OpenWhich::Norm, 2, 1) => Some((self.z.oracle, m3(cube))),
            _ => None,
        }
    }

    /// The claims of C2' for the claims of BOTH arguments (range first, then norm): the single claims
    /// per commitment in [`Self::open_specs`] order (the mask has none) and the linear claims. The
    /// verifier builds both lists from its own transcripts.
    pub fn map_claims(&self, range: &[OpenClaim<Gl>], norm: &[OpenClaim<Gl>]) -> Result<(Vec<Vec<Claim>>, Vec<LinClaim>), Refusal> {
        let specs = self.open_specs();
        let mut singles: Vec<Vec<Claim>> = vec![Vec::new(); specs.len()];
        let mut lin: Vec<LinClaim> = Vec::new();
        self.map_into(OpenWhich::Range, range, &specs, &mut singles, &mut lin)?;
        self.map_into(OpenWhich::Norm, norm, &specs, &mut singles, &mut lin)?;
        Ok((singles, lin))
    }

    fn map_into(
        &self,
        which: OpenWhich,
        claims: &[OpenClaim<Gl>],
        specs: &[OSpec],
        singles: &mut [Vec<Claim>],
        lin: &mut Vec<LinClaim>,
    ) -> Result<(), Refusal> {
        let x_pow = [E::ONE, E([F::ZERO, F::ONE, F::ZERO]), E([F::ZERO, F::ZERO, F::ONE])];
        for (ci, c) in claims.iter().enumerate() {
            let value = to_e(&c.value)?;
            let mut terms: Vec<LinTerm> = Vec::new();
            for &(root, vi, ref coef) in &c.terms {
                let Some((oracle, bases)) = self.vec_map(which, root, vi) else {
                    return Err(bad(format!("{which:?} claim {ci}: root {root} vector {vi} is not read by this argument")));
                };
                let coef = to_e(coef)?;
                match &c.point {
                    ClaimPoint::Mle(r) => {
                        if r.len() != self.n as usize {
                            return Err(bad(format!("{which:?} claim {ci}: point length")));
                        }
                        let point: Vec<E> = r.iter().map(to_e).collect::<Result<_, _>>()?;
                        for (t, &off) in bases.iter().enumerate() {
                            terms.push(LinTerm { oracle, offset: off, log_size: self.n, point: point.clone(), coef: coef * x_pow[t] });
                        }
                    }
                    ClaimPoint::Weights(w) => {
                        if w.len() as u64 > self.mask_len || bases.len() != 3 {
                            return Err(bad(format!(
                                "{which:?} claim {ci}: an explicit-weight claim reads a mask block only, within its length"
                            )));
                        }
                        for (k, wk) in w.iter().enumerate() {
                            if wk.is_zero() {
                                continue;
                            }
                            let wk = to_e(wk)?;
                            for (t, &off) in bases.iter().enumerate() {
                                terms.push(LinTerm { oracle, offset: off + k as u64, log_size: 0, point: Vec::new(), coef: coef * wk * x_pow[t] });
                            }
                        }
                    }
                }
            }
            match terms.len() {
                0 => return Err(bad(format!("{which:?} claim {ci}: no term"))),
                1 if terms[0].coef == E::ONE && matches!(c.point, ClaimPoint::Mle(_)) => {
                    let t = terms.pop().expect("1 term");
                    let x = specs.iter().position(|s| s.oracle == t.oracle).ok_or_else(|| bad("oracle outside the opening"))?;
                    singles[x].push(Claim { offset: t.offset, log_size: t.log_size, point: t.point, value });
                }
                1 => return Err(bad(format!("{which:?} claim {ci}: a single term with a coefficient is not a claim of C2'"))),
                _ => lin.push(LinClaim { terms, value }),
            }
        }
        Ok(())
    }
}

fn to_e(x: &E3<Gl>) -> Result<E, Refusal> {
    let f = |v: u64| F::from_canonical(v).ok_or_else(|| bad("non-canonical limb"));
    Ok(E([f(x.0[0])?, f(x.0[1])?, f(x.0[2])?]))
}

/// Tag of the joint bind of the 2 argument transcripts.
pub const JOINT_BIND_TAG: &[u8] = b"FASR-REG-C2P-v6zk-JOINT-BIND-1";

pub fn joint_bind(bind_range: &[u8; 32], bind_norm: &[u8; 32]) -> [u8; 32] {
    let mut b = JOINT_BIND_TAG.to_vec();
    b.extend_from_slice(bind_range);
    b.extend_from_slice(bind_norm);
    sha256(&b)
}

/// The FS chain of the registration opening, built by prover and verifier from the same inputs.
pub fn reg_chain(bind: &[u8; 32], rv: u8, n_max: u32, stmt: u8) -> Blake3Chain {
    let mut label = b"FASR-REG-C2P-v6zk-2".to_vec();
    label.push(stmt);
    label.push(rv);
    label.extend_from_slice(&n_max.to_le_bytes());
    label.extend_from_slice(bind);
    let p = &SETTLED;
    let mut pd = blake3::Hasher::new();
    for x in [p.rate0, p.rate_tail, p.fold, p.final_log, p.sec_bits, p.ood] {
        pd.update(&x.to_le_bytes());
    }
    Blake3Chain::new(&label, MODE_H1K3E, FIELD_GF3, pd.finalize().as_bytes())
}

/// Key the opened-leaf form of a registration read on this thread: exact `0xF6` reads 1 leaf per
/// draw (F-3), as the registrar's prover wrote them. Inert at every other byte.
pub fn key_reg_opened_form(stmt: u8) {
    if crate::resident::reduce::masked_port::v6zk_at(stmt) {
        crate::resident::reduce::masked_port::set_statement_byte(stmt);
    }
}

/// The wire of a registration opening: `mask root (32 B) ++ the C2' opening`.
pub fn split_opening(bytes: &[u8]) -> Option<(Root, &[u8])> {
    if bytes.len() <= 32 {
        return None;
    }
    let mut r = [0u8; 32];
    r.copy_from_slice(&bytes[..32]);
    Some((r, &bytes[32..]))
}

/// The commitments of an opening from the registered roots and the mask root.
fn commitments(specs: &[OSpec], roots: &[Root], mask_root: Root) -> Vec<Commitment> {
    specs
        .iter()
        .zip(roots.iter().copied().chain(std::iter::once(mask_root)))
        .map(|(s, root)| Commitment { root, log_n: s.log_n, log_m: s.log_m, layer: END_LAYER_FIELD, oracle: s.oracle, mode: MODE_H1K3E })
        .collect()
}

/// The real C2' joint opening. `toy` false is the production opener: the real layout only.
#[derive(Clone, Copy, Debug)]
pub struct C2pJointOpening {
    toy: bool,
}

/// The production opener (`WrangeVerifier::production_with_opening(&C2P_OPENER)`).
pub static C2P_OPENER: C2pJointOpening = C2pJointOpening { toy: false };
/// The same opening over the toy layouts (tests only; a toy file is refused by [`C2P_OPENER`]).
pub static C2P_OPENER_TOY: C2pJointOpening = C2pJointOpening { toy: true };

fn opening_refusal(r: C2Refusal) -> Refusal {
    Refusal { name: NAME_C2P_OPENING, site: "C2' joint opening", detail: format!("{:?}: {}", r.site, r.why) }
}

impl JointOpening<Gl> for C2pJointOpening {
    fn expects_kind(&self) -> Option<u8> {
        Some(PCS_C2P_V6)
    }

    /// There is no per-argument opening: the opening is 1 for both arguments ([`Self::verify_joint`]).
    fn verify(&self, _: &[Root; 3], _: &[OpenClaim<Gl>], _: &Layout, _: &[u8]) -> Result<(), Refusal> {
        Err(bad("the C2' opening is 1 joint opening of both arguments; no per-argument opening exists"))
    }

    fn is_joint(&self) -> bool {
        true
    }

    /// `roots` are `[R_R, R_A, R_H, R_Z]` as the verifier read them from the file; `range` and `norm`
    /// are the claim lists it built itself.
    fn verify_joint(
        &self,
        ctx: &JointCtx,
        roots: &[Root; 4],
        range: &[OpenClaim<Gl>],
        norm: &[OpenClaim<Gl>],
        layout: &Layout,
        bytes: &[u8],
    ) -> Result<(), Refusal> {
        if ctx.rv < 2 {
            return Err(Refusal { name: NAME_RV_RANGE, site: "C2' joint opening", detail: format!("rv {}", ctx.rv) });
        }
        let plan = RegPlan::new(layout, self.toy)?;
        let specs = plan.open_specs();
        let Some((mask_root, wire)) = split_opening(bytes) else {
            return Err(bad("the opening is shorter than a mask root"));
        };
        let data_roots: Vec<Root> =
            if self.toy { vec![roots[1], roots[2], roots[0], roots[3]] } else { vec![roots[0], roots[1], roots[2], roots[3]] };
        let cs = commitments(&specs, &data_roots, mask_root);
        let st = reg_statement(&plan.shapes());
        let (singles, lin) = plan.map_claims(range, norm)?;
        let bind = joint_bind(&ctx.bind_range, &ctx.bind_norm);
        let reg_stmt = {
            let active = crate::resident::reduce::masked_port::statement_byte();
            if zkml_verifier::fasr_next::is_v6zk(active) {
                active
            } else {
                zkml_verifier::fasr_next::STMT_DEV_V6ZK
            }
        };
        let mut ch = reg_chain(&bind, ctx.rv, ctx.n_max, reg_stmt);
        verify_reg(&mut ch, plan.reg_open(), ctx.rv, &st, &cs, &singles, &lin, wire).map_err(opening_refusal)
    }
}

/// The header kind a production verifier reads, for the refusal text of a trusting file.
pub fn kind_refusal(kind: u8) -> Refusal {
    Refusal { name: NAME_PCS_KIND, site: "C2' joint opening", detail: format!("commitment kind {kind} where this verifier reads {PCS_C2P_V6}") }
}

/// The settled `Params` of every registration opening.
pub fn params() -> Params {
    SETTLED
}
