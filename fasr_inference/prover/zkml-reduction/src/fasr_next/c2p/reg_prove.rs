use super::params::Params;
use super::pcs::{self, Claim, CommitCfg, Committed, LinClaim, LinTerm, Shape, Subcube, END_LAYER, ORACLE_REG_MASK_JOINT};
use crate::fasr_next::c2p_verify::gf::E as VE;
use crate::fasr_next::c2p_verify::joint::{joint_bind, reg_chain, OSpec, RegPlan};
use crate::fasr_next::c2p_verify::verify::{Claim as VClaim, LinClaim as VLinClaim};
use crate::goldilocks::Goldilocks3 as Gl3;
use crate::fasr_next::field::{ChallengeField, B};
use zkml_verifier::registration_v4::wrange::{Gl, Layout, OpenClaim, OpenWhich};
use zkml_verifier::registration_v4::v6zk::LP_V6;
use zkml_verifier::Root;

/// The `tree_domain` of a base leaf of registration oracle `oracle` under `rv` (E-16 (2)): the
/// range-model oracles (5 and the toy 10) carry `rv` in bits 8-15; every other oracle keeps its id.
pub fn reg_td(oracle: u32, rv: u8) -> u32 {
    let base = 0xC200_0000 | oracle;
    if oracle == 5 || oracle == 10 { base | u32::from(rv) << 8 } else { base }
}

fn err(what: &'static str) -> String {
    format!("C2' registration prover: {what}")
}

fn ge(e: &VE) -> Gl3 {
    Gl3::from_coords(&[B::from(e.0[0].to_u64()), B::from(e.0[1].to_u64()), B::from(e.0[2].to_u64())])
        .expect("3 canonical coordinates")
}

fn claim_in(c: &VClaim) -> Claim<Gl3> {
    Claim { slot: Subcube { offset: c.offset, log_size: c.log_size }, point: c.point.iter().map(ge).collect(), value: ge(&c.value) }
}

fn lin_in(l: &VLinClaim) -> LinClaim<Gl3> {
    LinClaim {
        terms: l
            .terms
            .iter()
            .map(|t| LinTerm {
                oracle: t.oracle,
                slot: Subcube { offset: t.offset, log_size: t.log_size },
                point: t.point.iter().map(ge).collect(),
                coef: ge(&t.coef),
            })
            .collect(),
        value: ge(&l.value),
    }
}

/// A `2^log_n`-cell staging buffer with `parts` written at their starts. Zero elsewhere (the pad slot
/// stays 0: the engine draws the pads into it). The caller scrubs the buffer.
pub fn stage_cells(spec: &OSpec, parts: &[(u64, &[u64])]) -> Result<Vec<u64>, String> {
    let mut cells = vec![0u64; 1usize << spec.log_n];
    let cfg = CommitCfg { layer: END_LAYER, oracle: spec.oracle, salted: true, zk: true, zk_e: true };
    let pad_start = pcs::try_pad_slot_start(Shape { log_n: spec.log_n, log_m: spec.log_m }, cfg).map_err(|_| err("row too short"))?;
    for (at, v) in parts {
        let end = at.checked_add(v.len() as u64).ok_or_else(|| err("overflow"))?;
        if end > pad_start {
            crate::wipe::scrub_vec(&mut cells);
            return Err(err("data reaches the pad slot"));
        }
        cells[*at as usize..end as usize].copy_from_slice(v);
    }
    Ok(cells)
}

/// The refusals of the one-shot rules (each owes a failing control in `registration_z2a_tests`).
pub const ERR_RECOMMIT: &str = "C2' registration prover: oracle already committed (one commitment per oracle)";
pub const ERR_RESTAGE: &str = "C2' registration prover: argument already staged (one opening per registration)";
pub const ERR_NOT_READY: &str = "C2' registration prover: the joint opening needs all 4 oracles and both arguments";

/// An argument waiting for the joint opening: the digest of its transcript at its `JointOpen`
/// event and the claims the verifier builds from the same transcript.
struct Staged {
    bind: [u8; 32],
    claims: Vec<OpenClaim<Gl>>,
}

/// The committed oracles of 1 registration and its public geometry. One shot: see the module doc.
pub struct RegProver {
    pub plan: RegPlan,
    pub rv: u8,
    pub n_max: u32,
    pub stmt: u8,
    /// Secret: the master seed of every pad, salt and mask of the registration. Zeroed in `Drop`.
    seed: [u8; 32],
    r: Option<Committed>,
    a: Option<Committed>,
    h: Option<Committed>,
    z: Option<Committed>,
    range: Option<Staged>,
    norm: Option<Staged>,
}

static SEED_PROBE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SEED_DROPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SEED_DIRTY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SEED_ADDRS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// The seed is scrubbed on every drop of a `RegProver` (normal end, consumption by the opening, an
/// early error return, an unwind).
impl Drop for RegProver {
    fn drop(&mut self) {
        crate::wipe::scrub_bytes(&mut self.seed);
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        if SEED_PROBE.load(std::sync::atomic::Ordering::Relaxed) {
            let dirty = self.seed.iter().any(|&b| b != 0);
            SEED_DROPS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            SEED_DIRTY.fetch_add(u64::from(dirty), std::sync::atomic::Ordering::SeqCst);
            SEED_ADDRS.lock().unwrap_or_else(|e| e.into_inner()).push(self.seed.as_ptr() as usize);
        }
    }
}

/// TEST ONLY: turn the seed read-back of dropped `RegProver`s on (it resets the counters).
#[doc(hidden)]
pub fn seed_probe(on: bool) {
    SEED_DROPS.store(0, std::sync::atomic::Ordering::SeqCst);
    SEED_DIRTY.store(0, std::sync::atomic::Ordering::SeqCst);
    SEED_ADDRS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    SEED_PROBE.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// TEST ONLY: `(RegProvers dropped, of them found with a nonzero seed after the scrub)` since [`seed_probe`].
#[doc(hidden)]
pub fn seed_counters() -> (u64, u64) {
    (SEED_DROPS.load(std::sync::atomic::Ordering::SeqCst), SEED_DIRTY.load(std::sync::atomic::Ordering::SeqCst))
}

/// TEST ONLY: the address of the seed of every `RegProver` dropped (and scrubbed) since [`seed_probe`].
#[doc(hidden)]
pub fn seed_drop_addrs() -> Vec<usize> {
    SEED_ADDRS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

impl RegProver {
    /// `seed` is copied into the prover; the caller keeps ownership of its own copy and scrubs it.
    /// The prover is boxed from its first use: it (and the seeds of its 4 `Committed`) never moves
    /// again, so every drop and scrub runs on the 1 heap location (review P2-B).
    pub fn new(layout: &Layout, toy: bool, rv: u8, n_max: u32, stmt: u8, seed: &[u8; 32]) -> Result<Box<RegProver>, String> {
        if !zkml_verifier::fasr_next::is_v6zk(stmt) {
            return Err(err("statement byte is not 0xF6/0xF7"));
        }
        let plan = RegPlan::new(layout, toy).map_err(|r| r.detail)?;
        Ok(Box::new(RegProver { plan, rv, n_max, stmt, seed: *seed, r: None, a: None, h: None, z: None, range: None, norm: None }))
    }

    /// TEST ONLY: the address of the seed (the control that the scrub runs where the seed lives).
    #[doc(hidden)]
    pub fn seed_addr(&self) -> usize {
        self.seed.as_ptr() as usize
    }

    /// TEST ONLY, the unguarded control of the seed probe: whether the seed is nonzero BEFORE any
    /// scrub; the prover is then leaked (no `Drop`, no scrub).
    #[doc(hidden)]
    pub fn unguarded_seed_dirty_and_leak(self) -> bool {
        let dirty = self.seed.iter().any(|&b| b != 0);
        std::mem::forget(self);
        dirty
    }

    /// The `REG14` header both argument transcripts start from (`rv`, `lp`, `N_max`).
    pub fn header(&self) -> [u8; 14] {
        zkml_verifier::registration_v4::v6zk::reg14_header(self.rv, LP_V6, self.n_max)
    }

    fn commit_one(&self, spec: &OSpec, cells: &mut Vec<u64>) -> Result<Committed, String> {
        let cfg = CommitCfg { layer: END_LAYER, oracle: spec.oracle, salted: true, zk: true, zk_e: true };
        let c = pcs::commit_in(cells, Shape { log_n: spec.log_n, log_m: spec.log_m }, cfg, reg_td(spec.oracle, self.rv), &self.seed, &Params::SETTLED)
            .map_err(|e| format!("commit of oracle {}: {e:?}", spec.oracle));
        crate::wipe::scrub_vec(cells);
        c
    }

    pub fn commit_r(&mut self, cube: &[u64]) -> Result<Root, String> {
        if self.r.is_some() {
            return Err(ERR_RECOMMIT.into());
        }
        let spec = self.plan.r;
        let mut cells = stage_cells(&spec, &[(0, cube)])?;
        let c = self.commit_one(&spec, &mut cells)?;
        let root = c.root();
        self.r = Some(c);
        Ok(root)
    }

    /// Commit `R_A = [a', mu]` (once).
    pub fn commit_a(&mut self, a: &[u64], mu: &[u64]) -> Result<Root, String> {
        if self.a.is_some() {
            return Err(ERR_RECOMMIT.into());
        }
        let spec = self.plan.a;
        let cube = 1u64 << self.plan.n;
        let mut cells = stage_cells(&spec, &[(0, a), (cube, mu)])?;
        let c = self.commit_one(&spec, &mut cells)?;
        let root = c.root();
        self.a = Some(c);
        Ok(root)
    }

    /// Commit `R_H = [h_0, h_1, h_2, M_0, M_1, M_2]` (once; `h` as 3 coordinate vectors, `m` as 3 coordinate blocks).
    pub fn commit_h(&mut self, h: [&[u64]; 3], m: [&[u64]; 3]) -> Result<Root, String> {
        if self.h.is_some() {
            return Err(ERR_RECOMMIT.into());
        }
        let spec = self.plan.h;
        let (cube, ml) = (1u64 << self.plan.n, self.plan.mask_len);
        let parts: Vec<(u64, &[u64])> =
            (0..3).map(|t| (t as u64 * cube, h[t])).chain((0..3).map(|t| (3 * cube + t as u64 * ml, m[t]))).collect();
        let mut cells = stage_cells(&spec, &parts)?;
        let c = self.commit_one(&spec, &mut cells)?;
        let root = c.root();
        self.h = Some(c);
        Ok(root)
    }

    /// Commit `R_Z = [z, M_0, M_1, M_2]` (once).
    pub fn commit_z(&mut self, z: &[u64], m: [&[u64]; 3]) -> Result<Root, String> {
        if self.z.is_some() {
            return Err(ERR_RECOMMIT.into());
        }
        let spec = self.plan.z;
        let (cube, ml) = (1u64 << self.plan.n, self.plan.mask_len);
        let parts: Vec<(u64, &[u64])> = std::iter::once((0u64, z)).chain((0..3).map(|t| (cube + t as u64 * ml, m[t]))).collect();
        let mut cells = stage_cells(&spec, &parts)?;
        let c = self.commit_one(&spec, &mut cells)?;
        let root = c.root();
        self.z = Some(c);
        Ok(root)
    }

    /// Stage the range argument (`Range`) or the norm argument (`Norm`) for the joint opening, once
    /// each. `bind` is the digest of the argument transcript at its `JointOpen` event; `claims` are
    /// the claims of the argument (the list the verifier builds from the same transcript).
    pub fn stage(&mut self, which: OpenWhich, bind: &[u8; 32], claims: Vec<OpenClaim<Gl>>) -> Result<(), String> {
        let slot = match which {
            OpenWhich::Range => &mut self.range,
            OpenWhich::Norm => &mut self.norm,
        };
        if slot.is_some() {
            return Err(ERR_RESTAGE.into());
        }
        *slot = Some(Staged { bind: *bind, claims });
        Ok(())
    }

    fn data(&self, o: u32) -> Result<&Committed, String> {
        let c = match o {
            5 | 10 => &self.r,
            8 => &self.a,
            9 => &self.h,
            12 => &self.z,
            _ => return Err(err("oracle id")),
        };
        c.as_ref().ok_or_else(|| err("oracle not committed"))
    }

    pub fn open_joint(self: Box<Self>) -> Result<Vec<u8>, String> {
        let (Some(range), Some(norm)) = (self.range.as_ref(), self.norm.as_ref()) else {
            return Err(ERR_NOT_READY.into());
        };
        if self.r.is_none() || self.a.is_none() || self.h.is_none() || self.z.is_none() {
            return Err(ERR_NOT_READY.into());
        }
        let specs = self.plan.open_specs();
        let (singles_v, lin_v) = self.plan.map_claims(&range.claims, &norm.claims).map_err(|r| r.detail)?;
        let data_specs = &specs[..specs.len() - 1];
        let ell_max = data_specs.iter().map(|s| s.log_n - s.log_m).max().expect("data oracles");
        let mask = pcs::commit_reg_mask(ell_max, ORACLE_REG_MASK_JOINT, &self.seed, &Params::SETTLED).map_err(|e| format!("mask: {e:?}"))?;
        let mut coms: Vec<&Committed> = Vec::new();
        for s in data_specs {
            coms.push(self.data(s.oracle)?);
        }
        coms.push(&mask);
        let singles: Vec<Vec<Claim<Gl3>>> = singles_v.iter().map(|v| v.iter().map(claim_in).collect()).collect();
        let lin: Vec<LinClaim<Gl3>> = lin_v.iter().map(lin_in).collect();
        let bind = joint_bind(&range.bind, &norm.bind);
        let mut ch = reg_chain(&bind, self.rv, self.n_max, self.stmt);
        let op = pcs::open_lin(&coms, &singles, &lin, &Params::SETTLED, &mut ch).map_err(|e| format!("open: {e:?}"))?;
        let mut out = mask.root().to_vec();
        out.extend_from_slice(&op.to_bytes());
        Ok(out)
    }
}
