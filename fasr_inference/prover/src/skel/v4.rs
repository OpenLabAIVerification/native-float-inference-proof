//! Statement version 4 driver, proof-end side (spec v1.4.4 candidate 11.4,
//! 11.5): the registered layouts `PE(1, S, L)`, the claim sink `Lambda` of
//! the model (oracle 5) and boundary (oracle 6) slots, the root records
//! `MR14` / `BR14` and the proof-end opening `O_end` through the GPU API.
//!
//! The layers fill the sink; nothing here reads the port's Ligero weights.

use zkml_reduction::fasr_next::c2p::pcs::{Claim, Subcube};
use zkml_reduction::goldilocks::Goldilocks3 as E;
use zkml_verifier::statement_v14::{RootKind, RootRecord, MODE_7, MODE_OPEN};

/// May a version-4 file be written when the in-process mirror says not
/// verified? Only with the debug flag `ZKML_V4_WRITE_UNVERIFIED=1`.
pub fn write_unverified_allowed(verified: bool, v4: bool, flag: Option<&str>) -> bool {
    verified || (v4 && flag == Some("1"))
}

/// Oracle ids of `O_end` (11.4 (d)).
pub const ORACLE_MODEL: u32 = 5;
pub const ORACLE_BOUNDARY: u32 = 6;
/// Layout sizing pads of the registered shapes (open profile, no pads drawn).
const PADS_OPEN: u64 = 512;
/// Pads per row of a mode-7 commitment: the 1 source is the prover crate.
fn pads_m7(oracle: u32) -> u64 {
    zkml_reduction::fasr_next::c2p::pcs::pad_coeffs_e(oracle) as u64
}
/// Cells of `x0` per sequence row (`d_model` 2048 = 2^11).
const X0_ROW_LOG: u32 = 11;

pub const RSM_V6_OFFSET: u64 = 10_485_760;
pub const RSM_V6_LOG: u32 = 21;

/// 1 slot of oracle 5 or 6: cells `[offset, offset + 2^log_size)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndSlot {
    pub oracle: u32,
    pub name: String,
    pub offset: u64,
    pub log_size: u32,
}

fn ceil_log2(n: u64) -> u32 {
    64 - n.saturating_sub(1).leading_zeros()
}

/// A registered proof-end layout (11.4 (a), (c), (l)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndLayout {
    pub layers: u32,
    pub seq: u32,
    pub slots: Vec<EndSlot>,
    /// `(log_n, log_m)` of oracles 5 and 6.
    pub model: (u32, u32),
    pub boundary: (u32, u32),
}

impl EndLayout {
    /// `PE(batch, seq, layers)`: only the layouts of the verifier's list
    /// (`c2p_verify::pe_shapes`) are registered; any other is refused by name.
    pub fn pe(batch: u32, seq: u32, layers: u32) -> Result<EndLayout, String> {
        Self::pe_at(zkml_verifier::statement_v14::STMT_V14, batch, seq, layers)
    }

    pub fn pe_at(stmt: u8, batch: u32, seq: u32, layers: u32) -> Result<EndLayout, String> {
        if zkml_reduction::fasr_next::c2p_verify::pe_shapes((batch, seq, layers)).is_none() {
            return Err(format!("proof-end layout PE({batch}, {seq}, {layers}) is not registered"));
        }
        let mut slots = Vec::new();
        let mut put = |oracle: u32, name: String, offset: u64, log_size: u32| {
            slots.push(EndSlot { oracle, name, offset, log_size });
        };
        let l = layers as u64;
        put(ORACLE_MODEL, "embedding".into(), 0, 28);
        put(ORACLE_MODEL, "unembedding".into(), 1 << 28, 28);
        let gate0 = 1u64 << 29;
        for i in 0..l {
            for (j, n) in ["gate", "up", "down"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), gate0 + (3 * i + j as u64) * (1 << 24), 24);
            }
        }
        let wq0 = gate0 + 3 * l * (1 << 24);
        for i in 0..l {
            for (j, n) in ["wq", "wo"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), wq0 + (2 * i + j as u64) * (1 << 22), 22);
            }
        }
        let wk0 = wq0 + 2 * l * (1 << 22);
        for i in 0..l {
            for (j, n) in ["wk", "wv"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), wk0 + (2 * i + j as u64) * (1 << 20), 20);
            }
        }
        // Boundary: decreasing size, listed order on ties.
        let slog = ceil_log2(seq as u64);
        let mut b: Vec<(String, u32)> = vec![("x0".into(), slog + X0_ROW_LOG), ("rowscale_mult".into(), 19), ("msc".into(), 18)];
        b.extend((0..5).map(|j| (format!("logit_col_{j}"), 17)));
        b.push(("logit_limb_mult".into(), 15));
        b.extend((0..2 * l + 1).map(|r| (format!("rowscale_vec_{r}"), slog)));
        b.sort_by_key(|s| std::cmp::Reverse(s.1));
        let mut at = 0u64;
        let mut placed = Vec::with_capacity(b.len());
        for (n, ls) in b {
            placed.push((n, at, ls));
            at += 1 << ls;
        }

        if zkml_verifier::fasr_next::is_v6_exact(stmt) {
            let (rm_off, rm_log) = zkml_reduction::fasr_next::c2p::oend::rowscale_mult_for(stmt, at);
            for (n, off, ls) in placed {
                if n == "rowscale_mult" {
                    put(ORACLE_BOUNDARY, n, rm_off, rm_log);
                } else {
                    put(ORACLE_BOUNDARY, n, off, ls);
                }
            }
        } else if zkml_verifier::fasr_next::is_v7zk(stmt) {
            for (n, off, ls) in placed {
                if n != "rowscale_mult" {
                    put(ORACLE_BOUNDARY, n, off, ls);
                }
            }
            let n_w = zkml_reduction::fasr_next::c2p::oend::rowscale_n_w_for_pe(seq, layers);
            let mut cc22_end = at;
            for (name, s_off, ls) in zkml_reduction::fasr_next::c2p::oend::rowscale_v7_slots_for(at, n_w) {
                cc22_end = cc22_end.max(s_off + (1u64 << ls));
                put(ORACLE_BOUNDARY, name.into(), s_off, ls);
            }
            for (name, s_off, ls) in zkml_reduction::fasr_next::c2p::oend::x0_v7_slots_for(cc22_end, slog) {
                put(ORACLE_BOUNDARY, name, s_off, ls);
            }
        } else {
            for (n, off, ls) in placed {
                put(ORACLE_BOUNDARY, n, off, ls);
            }
        }
        let cells = |o: u32| slots.iter().filter(|s| s.oracle == o).map(|s| s.offset + (1 << s.log_size)).max().unwrap_or(0);
        let mut lm = 6u32;
        let mut ln = ceil_log2(cells(ORACLE_MODEL) + (PADS_OPEN << lm));
        if ln - 25 > lm {
            lm = ln - 25;
            ln = ceil_log2(cells(ORACLE_MODEL) + (PADS_OPEN << lm));
        }
        let bl = (ceil_log2(cells(ORACLE_BOUNDARY) + (PADS_OPEN << 3)), 3);
        Ok(EndLayout { layers, seq, slots, model: (ln, lm), boundary: bl })
    }

    /// Mode 7 only at the layouts H1-ZK-E covers (the verifier's rule).
    pub fn check_mode(&self, mode: EndMode) -> Result<(), String> {
        let ok = zkml_reduction::fasr_next::c2p_verify::pe_mode7_ok((1, self.seq, self.layers));
        if mode == EndMode::Private && !ok {
            return Err(format!("{}: PE(1, {}, {})", zkml_reduction::fasr_next::c2p_verify::NAME_PE_MODE7, self.seq, self.layers));
        }
        Ok(())
    }

    /// First cell of the MSC slot of oracle 6 in this layout.
    pub fn msc_base(&self) -> u64 {
        self.slot("msc", ORACLE_BOUNDARY).expect("every layout has an msc slot").offset
    }

    pub fn slot(&self, name: &str, oracle: u32) -> Option<&EndSlot> {
        self.slots.iter().find(|s| s.oracle == oracle && s.name == name)
    }

    /// `(log_n, log_m)` of oracle 5 or 6.
    pub fn shape(&self, oracle: u32) -> (u32, u32) {
        if oracle == ORACLE_MODEL { self.model } else { self.boundary }
    }

    /// `ell_max` of the 2 data commitments (the mask is `(ell_max + 1, 1)`).
    pub fn ell_max(&self) -> u32 {
        (self.model.0 - self.model.1).max(self.boundary.0 - self.boundary.1)
    }

    /// First cell of the mode-7 pad slot of oracle 5 or 6.
    pub fn pad_start(&self, oracle: u32) -> u64 {
        let (n, m) = self.shape(oracle);
        (1u64 << n) - (pads_m7(oracle) << m)
    }

    /// Cells of oracle 5 or 6 in slots.
    pub fn cells(&self, oracle: u32) -> u64 {
        self.slots.iter().filter(|s| s.oracle == oracle).map(|s| 1u64 << s.log_size).sum()
    }
}

/// The proof-end mode: 0 (open profile) or 7 (private profile).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndMode {
    Open,
    Private,
}

impl EndMode {
    pub fn byte(self) -> u8 {
        if self == EndMode::Private { MODE_7 } else { MODE_OPEN }
    }
}

/// `MR14` or `BR14` for a root of this layout (11.1).
pub fn root_record(lay: &EndLayout, mode: EndMode, oracle: u32, root: [u8; 32]) -> RootRecord {
    let (log_n, log_m) = lay.shape(oracle);
    let kind = if oracle == ORACLE_MODEL { RootKind::Model } else { RootKind::Boundary };
    RootRecord { kind, root, log_n, log_m, mode: mode.byte() }
}

/// `Lambda` (11.4 (g)): the single claims on oracle 5 and oracle 6 slots, in
/// the order the producers made them. Built from the layers' own claims.
pub struct EndClaims {
    lay: EndLayout,
    mode: EndMode,
    singles: [Vec<Claim<E>>; 2],
    closed: bool,
}

impl EndClaims {
    pub fn new(lay: EndLayout, mode: EndMode) -> EndClaims {
        EndClaims { lay, mode, singles: [Vec::new(), Vec::new()], closed: false }
    }

    /// 1 claim `MLE(slot)(point) = value`; `point` has the slot's own
    /// `log_size` coordinates (the H-2b zero suffix dropped).
    pub fn add(&mut self, oracle: u32, slot: &str, point: Vec<E>, value: E) -> Result<(), String> {
        if self.closed {
            return Err("claim after the proof-end opening".into());
        }
        let Some(s) = self.lay.slot(slot, oracle) else {
            return Err(format!("no slot {slot} in oracle {oracle}"));
        };
        if point.len() != s.log_size as usize {
            return Err(format!("claim point of {} coordinates on slot {slot} of log_size {}", point.len(), s.log_size));
        }
        if self.mode == EndMode::Private && oracle == ORACLE_MODEL {
            return Err("weight claim in clear".into());
        }
        let x = (oracle - ORACLE_MODEL) as usize;
        self.singles[x].push(Claim { slot: Subcube { offset: s.offset, log_size: s.log_size }, point, value });
        Ok(())
    }

    pub fn counts(&self) -> (usize, usize) {
        (self.singles[0].len(), self.singles[1].len())
    }

    /// The claim lists, closing the sink: a later `add` is refused.
    pub fn close(&mut self) -> &[Vec<Claim<E>>; 2] {
        self.closed = true;
        &self.singles
    }
}

/// Port claim routing at statement version 4 (spec 11.1, 11.4 (g)): the port
/// prover's weight, `x0` and embedding claims go to `Lambda` in place of a
/// Ligero opening. Off at version 3: no byte moves.
pub mod route {
    use super::*;
    use std::cell::RefCell;
    use zkml_reduction::goldilocks::Ext;

    struct State {
        claims: EndClaims,
        layer: Option<u32>,
        /// 11.4 (c2) linear claims of the private profile (row scales, logit row).
        lin: Vec<zkml_reduction::fasr_next::c2p_verify::verify::LinClaim>,
    }

    // The prover's opening sites run on the proving thread; per thread keeps
    // parallel tests apart.
    thread_local! {
        static ROUTE: RefCell<Option<State>> = const { RefCell::new(None) };
    }

    #[cfg(feature = "field_k3")]
    fn e3(x: Ext) -> E {
        x
    }
    #[cfg(not(feature = "field_k3"))]
    fn e3(_: Ext) -> E {
        unreachable!("statement version 4 needs a field_k3 build")
    }

    /// Start routing for 1 proof: the port prover reads [`on`] at each former
    /// opening site.
    pub fn begin(lay: EndLayout, mode: EndMode) {
        assert!(cfg!(feature = "field_k3"), "statement version 4 needs a field_k3 build");
        lay.check_mode(mode).unwrap_or_else(|e| panic!("{e}"));
        ROUTE.with(|r| *r.borrow_mut() = Some(State { claims: EndClaims::new(lay, mode), layer: None, lin: Vec::new() }));
    }

    pub fn on() -> bool {
        ROUTE.with(|r| r.borrow().is_some())
    }

    /// The layer the next weight claims belong to (the prover runs `L - 1 .. 0`).
    pub fn set_layer(l: u32) {
        ROUTE.with(|r| {
            if let Some(s) = r.borrow_mut().as_mut() {
                s.layer = Some(l);
            }
        });
    }

    /// Offset and log size of the oracle-5 slot of a weight kind at the current layer;
    /// `head = Some((h, n))` gives the sub-slot of head (or group) `h` of `n`.
    pub fn weight_slot(kind: &str, head: Option<(usize, usize)>) -> Option<(u64, u32)> {
        ROUTE.with(|r| {
            let g = r.borrow();
            let st = g.as_ref()?;
            let s = st.claims.lay.slot(&slot_name(kind, st.layer), ORACLE_MODEL)?;
            Some(match head {
                None => (s.offset, s.log_size),
                Some((h, n)) => {
                    let sub = s.log_size - n.trailing_zeros();
                    (s.offset + ((h as u64) << sub), sub)
                }
            })
        })
    }

    /// The slot of a port weight kind: per layer for the 7 projections.
    fn slot_name(kind: &str, layer: Option<u32>) -> String {
        match kind {
            "embedding" | "unembedding" | "x0" => kind.to_string(),
            _ => format!("{kind}_{}", layer.expect("a layer weight claim before set_layer")),
        }
    }

    /// 1 single claim on a slot of oracle 5 (`embedding`, `unembedding`,
    /// `wq`, `wo`, `wk`, `wv`, `gate`, `up`, `down`) or of oracle 6 (`x0`).
    /// The point has the slot's own `log_size` coordinates. A claim the sink
    /// refuses stops the proof (prover refusal, as a failed assert).
    pub fn claim(kind: &str, point: &[Ext], value: Ext) {
        ROUTE.with(|r| {
            let mut g = r.borrow_mut();
            let s = g.as_mut().expect("route::claim without route::begin");
            if kind == "x0" && zkml_reduction::resident::reduce::masked_port::p7_unified() {
                panic!("{NAME_P7_X0_PLAIN}: the landing goes through route::x0");
            }
            let oracle = if kind == "x0" { ORACLE_BOUNDARY } else { ORACLE_MODEL };
            let name = slot_name(kind, s.layer);
            let pt: Vec<E> = point.iter().map(|&c| e3(c)).collect();
            if let Err(e) = s.claims.add(oracle, &name, pt, e3(value)) {
                panic!("statement version 4: claim on {name} refused: {e}");
            }
        });
    }

    /// Refusal: a plain `x0` point claim at the part 7 key (it would state the masked final `a`).
    pub const NAME_P7_X0_PLAIN: &str = "part 7 x0: a plain x0 point claim at the part 7 key";

    /// The claim the chain lands on at `x0`. At the part 7 key (`masked_port::p7_unified`, 0xF6) it is
    /// the `O_end` linear claim `x0(point) + kappa m = a` of `classa_p7_c1b` and no point claim (the
    /// verifier's `open_p7_x0` and `bind_oend`); off the key, the oracle-6 point claim.
    pub fn x0(point: &[Ext], value: Ext) {
        use zkml_reduction::resident::reduce::masked_port as mp;
        if !mp::p7_unified() {
            return claim("x0", point, value);
        }
        #[cfg(not(feature = "field_k3"))]
        panic!("{NAME_P7_X0_PLAIN}: the part 7 key needs a field_k3 build");
        #[cfg(feature = "field_k3")]
        x0_p7(point, value);
    }

    #[cfg(feature = "field_k3")]
    fn x0_p7(point: &[Ext], value: Ext) {
        let byte = zkml_reduction::skel::mask_slot::active_oend_stmt_byte();
        let (seq, layers) = ROUTE.with(|r| r.borrow().as_ref().map(|s| (s.claims.lay.seq, s.claims.lay.layers))).unwrap_or_else(|| panic!("route::x0 without route::begin"));
        let pt: Vec<E> = point.iter().map(|&c| e3(c)).collect();
        let c = zkml_reduction::skel::v4v::classa_p7_c1b::x0_oend_claim_pe(seq, layers, byte, &pt, e3(value))
            .unwrap_or_else(|r| panic!("statement version 4: x0 at the part 7 key: {}", r.why))
            .unwrap_or_else(|| panic!("{NAME_P7_X0_PLAIN}: byte {byte:#04x} builds no part 7 x0 claim"));
        lin_claim(c);
    }

    /// 1 single claim on a named oracle-6 slot of the private profile
    /// (`rowscale_mult`, `logit_limb_mult`); refused by the sink like [`claim`].
    pub fn claim6(slot: &str, point: &[Ext], value: Ext) {
        ROUTE.with(|r| {
            let mut g = r.borrow_mut();
            let s = g.as_mut().expect("route::claim6 without route::begin");
            let pt: Vec<E> = point.iter().map(|&c| e3(c)).collect();
            if let Err(e) = s.claims.add(ORACLE_BOUNDARY, slot, pt, e3(value)) {
                panic!("statement version 4: claim on {slot} refused: {e}");
            }
        });
    }

    /// 1 linear claim of 11.4 (c2) into `Lambda` (built by the shared (c2) builder).
    pub fn lin_claim(c: zkml_reduction::fasr_next::c2p_verify::verify::LinClaim) {
        ROUTE.with(|r| r.borrow_mut().as_mut().expect("route::lin_claim without route::begin").lin.push(c));
    }

    /// The (c2) linear claims, drained (call before [`take`]).
    pub fn take_lin() -> Vec<zkml_reduction::fasr_next::c2p_verify::verify::LinClaim> {
        ROUTE.with(|r| r.borrow_mut().as_mut().map(|s| std::mem::take(&mut s.lin)).unwrap_or_default())
    }

    /// A claim of a hiding-profile site: no registered slot decomposition yet.
    pub fn refuse_private(site: &str) {
        if on() {
            panic!("statement version 4: {site} is a hiding-profile claim, not routed (open profile only)");
        }
    }

    /// Claims of the open profile at `layers` layers (11.4 (g), public-id
    /// arm): 4 head + 3 matmul per layer, the unembedding and the embedding on
    /// oracle 5; the chained `x0` claim on oracle 6.
    pub fn schedule_open(layers: u32) -> (usize, usize) {
        (7 * layers as usize + 2, 1)
    }

    /// The routed claims, in producer order, closing the sink.
    pub fn take() -> Option<EndClaims> {
        ROUTE.with(|r| r.borrow_mut().take()).map(|s| s.claims)
    }
}

/// Label layer field of every `O_end` commitment (11.4 (d)); `c2p_gpu::END_LAYER`.
pub const END_LAYER_FIELD: u32 = 0x0001_0000;

/// The commitment config of oracle 5 or 6 at `O_end`: salted with pads in mode 7 only.
pub fn end_cfg(mode: EndMode, oracle: u32) -> zkml_reduction::fasr_next::c2p::pcs::CommitCfg {
    let h = mode == EndMode::Private;
    zkml_reduction::fasr_next::c2p::pcs::CommitCfg { layer: END_LAYER_FIELD, oracle, salted: h, zk: h, zk_e: h }
}

/// C10/K9 on the prover side: a mode-7 `O_end` has the mask commitment and salted,
/// padded data commitments; a mode-0 `O_end` has neither.
pub fn mode7_complete(mode: EndMode, has_mask: bool) -> Result<(), String> {
    let pads = [ORACLE_MODEL, ORACLE_BOUNDARY].map(|o| end_cfg(mode, o)).iter().all(|c| c.salted && c.zk && c.zk_e);
    match (mode, has_mask, pads) {
        (EndMode::Private, true, true) | (EndMode::Open, false, false) => Ok(()),
        (EndMode::Private, false, _) => Err("mode 7 without the mask commitment (oracle 7)".into()),
        (EndMode::Private, _, false) => Err("mode 7 with an unpadded data commitment".into()),
        (EndMode::Open, ..) => Err("mode 0 with a mask or a padded commitment".into()),
    }
}

pub mod registered {
    use super::{EndLayout, EndMode, ORACLE_MODEL};
    use sha2::{Digest, Sha256};
    use std::io::{Read, Write};
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use std::path::{Path, PathBuf};
    use zkml_reduction::fasr_next::c2p_verify::v4::{bind_registered_end, NAME_REG_END_BYTE};
    use zkml_verifier::fasr_next::is_v6zk;
    use zkml_verifier::registration_v4::v6zk::{charge_open, check_open_budget, parse_mr14_file, ModelDirs};
    use zkml_verifier::statement_v14::RootRecord;

    /// Env var: path of the `.mr14` file (`53`, `67`, or `171` B) of the registered model.
    /// At exact `0xF6` private, absence refuses by [`NAME_REG_F6_UNREG`]; at other bytes,
    /// unset keeps the gate inert.
    pub const ENV_MR14: &str = "ZKML_REGISTERED_MR14";
    /// Env vars: absolute `.hw` and ledger directories of the registration.
    pub const ENV_HW_DIR: &str = "ZKML_REG_HW_DIR";
    pub const ENV_LEDGER_DIR: &str = "ZKML_REG_LEDGER_DIR";
    /// Refusal names.
    pub const NAME_KEY_MODE: &str = "k_R file is readable by group or world (mode 0600 required)";
    pub const NAME_KEY_FILE: &str = "k_R file is not a regular 32 B file";
    pub const NAME_KEY_ORACLE: &str = "k_R seeds oracle 5 only (per-proof seeds are fresh OS entropy)";
    pub const NAME_KEY_RV: &str = "rv outside [2, 255]";
    pub const NAME_REG_MODE: &str = "registered O_end needs the private profile (mode 7)";
    pub const NAME_REG_CFG: &str = "registered gate needs ZKML_REGISTERED_MR14, ZKML_REG_HW_DIR and ZKML_REG_LEDGER_DIR together";
    pub const NAME_REG_RV: &str = "root mismatch: MR14 rv differs from REG14";
    pub const NAME_REG_KEY: &str = "registered gate needs ZKML_REG_KEY_FILE (the k_R file of the registered model)";
    pub const NAME_REG_MR14: &str = "MR14 record malformed or not a registered mode-7 record";
    pub const NAME_REG_F6_UNREG: &str =
        "exact 0xF6 private proof needs a registered O_end (ZKML_REGISTERED_MR14, ZKML_REG_HW_DIR, ZKML_REG_LEDGER_DIR, ZKML_REG_KEY_FILE)";

    pub const ENV_KEY: &str = "ZKML_REG_KEY_FILE";
    /// The default `tree_domain` of oracle 5 (`0xC2000005`, no `rv`) for non-registered proofs.
    /// Registered `0xF6` proofs commit oracle 5 with `rv` via `commit_model_registered_slots`,
    /// raising the leaf domain to [`model_leaf_domain`].
    pub const PROVER_MODEL_LEAF_DOMAIN: u32 = 0xC200_0005;

    #[cfg(any(test, feature = "test-support"))]
    std::thread_local! {
        static ALLOW_UNREG_F6: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// Test-only RAII override allowing an unregistered `0xF6` private proof in negative tests.
    #[cfg(any(test, feature = "test-support"))]
    pub struct AllowUnregisteredF6Guard(());

    #[cfg(any(test, feature = "test-support"))]
    impl AllowUnregisteredF6Guard {
        pub fn enter() -> Self {
            ALLOW_UNREG_F6.with(|c| c.set(c.get() + 1));
            Self(())
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    impl Drop for AllowUnregisteredF6Guard {
        fn drop(&mut self) {
            ALLOW_UNREG_F6.with(|c| c.set(c.get().saturating_sub(1)));
        }
    }

    pub(crate) fn allow_unreg_f6_active() -> bool {
        #[cfg(any(test, feature = "test-support"))]
        {
            ALLOW_UNREG_F6.with(|c| c.get() > 0)
        }
        #[cfg(not(any(test, feature = "test-support")))]
        {
            false
        }
    }

    /// The leaf `tree_domain` of oracle 5 for `(statement byte, rv)`. `rv = None` is the plain
    /// domain at every byte. `Some(rv)` is `0xC2000005 | rv << 8` at EXACTLY `0xF6` with `rv` in
    /// `[2, 255]`, and a refusal at every other byte.
    pub fn model_leaf_domain(stmt_byte: u8, rv: Option<u8>) -> Result<u32, String> {
        match rv {
            None => Ok(0xC200_0005),
            Some(_) if !is_v6zk(stmt_byte) => Err(NAME_REG_END_BYTE.into()),
            Some(rv) if rv < 2 => Err(NAME_KEY_RV.into()),
            Some(rv) => Ok(0xC200_0005 | (u32::from(rv) << 8)),
        }
    }

    /// `O_NOFOLLOW` of the host (a symlink at the path fails the open).
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    const O_NOFOLLOW: i32 = 0o100000;
    #[cfg(all(target_os = "linux", not(any(target_arch = "aarch64", target_arch = "arm"))))]
    const O_NOFOLLOW: i32 = 0o400000;
    #[cfg(target_os = "macos")]
    const O_NOFOLLOW: i32 = 0x100;

    pub struct ModelKey([u8; 32]);

    impl Drop for ModelKey {
        fn drop(&mut self) {
            for b in self.0.iter_mut() {
                // SAFETY: `b` is a valid `&mut u8`; the volatile write stops the zeroing from being elided.
                unsafe { std::ptr::write_volatile(b, 0) };
            }
            std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// The 32 B seed of oracle 5, in a buffer that zeroes itself on drop. Never printed.
    pub struct SeedBytes([u8; 32]);

    impl SeedBytes {
        pub fn as_array(&self) -> &[u8; 32] {
            &self.0
        }
    }

    impl PartialEq for SeedBytes {
        fn eq(&self, o: &Self) -> bool {
            self.0.iter().zip(o.0.iter()).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0
        }
    }

    impl std::fmt::Debug for SeedBytes {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("SeedBytes(<32 B>)")
        }
    }

    impl Drop for SeedBytes {
        fn drop(&mut self) {
            for b in self.0.iter_mut() {
                // SAFETY: `b` is a valid `&mut u8`; the volatile write stops the zeroing from being elided.
                unsafe { std::ptr::write_volatile(b, 0) };
            }
            std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        }
    }

    impl ModelKey {
        /// Make a new key from OS entropy. `O_EXCL`, mode `0600`: an existing file is never replaced.
        pub fn create(path: &Path) -> Result<ModelKey, String> {
            let mut k = [0u8; 32];
            getrandom::getrandom(&mut k).map_err(|e| format!("k_R entropy: {e}"))?;
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path)
                .map_err(|e| format!("k_R create {}: {e}", path.display()))?;
            let wrote = f.write_all(&k).and_then(|_| f.sync_all());
            if let Err(e) = wrote {
                let _ = std::fs::remove_file(path);
                return Err(format!("k_R write: {e}"));
            }
            Ok(ModelKey(k))
        }

        /// Read the key. Refused: a symlink, a file that is not 32 B, any mode bit of group or world.
        /// The file is opened with `O_NOFOLLOW` and the checks read the OPEN descriptor (`fstat`),
        /// so no swap of the path between a check and the read can change what is read.
        pub fn load(path: &Path) -> Result<ModelKey, String> {
            let mut f = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(O_NOFOLLOW)
                .open(path)
                .map_err(|e| {
                    if std::fs::symlink_metadata(path).map_or(false, |m| m.file_type().is_symlink()) {
                        NAME_KEY_FILE.to_string()
                    } else {
                        format!("k_R open {}: {e}", path.display())
                    }
                })?;
            let m = f.metadata().map_err(|e| format!("k_R fstat: {e}"))?;
            if !m.file_type().is_file() || m.len() != 32 {
                return Err(NAME_KEY_FILE.into());
            }
            if m.mode() & 0o077 != 0 {
                return Err(NAME_KEY_MODE.into());
            }
            let mut k = [0u8; 32];
            f.read_exact(&mut k).map_err(|e| format!("k_R read: {e}"))?;
            Ok(ModelKey(k))
        }

        /// The key of a model: make it when the file does not exist (`O_EXCL`), else load it.
        pub fn load_or_create(path: &Path) -> Result<ModelKey, String> {
            let mut k = [0u8; 32];
            getrandom::getrandom(&mut k).map_err(|e| format!("k_R entropy: {e}"))?;
            let made = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).custom_flags(O_NOFOLLOW).open(path);
            match made {
                Ok(mut f) => {
                    let wrote = f.write_all(&k).and_then(|_| f.sync_all());
                    if let Err(e) = wrote {
                        let _ = std::fs::remove_file(path);
                        return Err(format!("k_R write: {e}"));
                    }
                    Ok(ModelKey(k))
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    for b in k.iter_mut() {
                        // SAFETY: valid `&mut u8`; volatile so the zeroing stays.
                        unsafe { std::ptr::write_volatile(b, 0) };
                    }
                    ModelKey::load(path)
                }
                Err(e) => Err(format!("k_R create {}: {e}", path.display())),
            }
        }

        /// The 32 B seed of the pads and salts of `oracle`. Oracle 5 only: another oracle is refused
        /// by name, so `k_R` can never seed a per-proof opening (`O_l`, `O_end`).
        pub fn oracle_seed(&self, oracle: u32, rv: u8) -> Result<SeedBytes, String> {
            if oracle != ORACLE_MODEL {
                return Err(NAME_KEY_ORACLE.into());
            }
            if rv < 2 {
                return Err(NAME_KEY_RV.into());
            }
            let mut h = Sha256::new();
            h.update(b"FASR-KR-SEED-v1");
            h.update(self.0);
            h.update(oracle.to_le_bytes());
            h.update([rv]);
            Ok(SeedBytes(h.finalize().into()))
        }
    }

    /// Where the registered gate reads its inputs.
    #[derive(Clone, Debug)]
    pub struct RegCfg {
        pub mr14: PathBuf,
        pub dirs: ModelDirs,
    }

    /// The gate config from the environment. `Ok(None)`: no variable is set (the gate is inert).
    /// A partial set refuses by name.
    pub fn cfg_from_env() -> Result<Option<RegCfg>, String> {
        let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
        match (get(ENV_MR14), get(ENV_HW_DIR), get(ENV_LEDGER_DIR)) {
            (None, None, None) => Ok(None),
            (Some(mr14), Some(hw_dir), Some(ledger_dir)) => Ok(Some(RegCfg { mr14, dirs: ModelDirs { hw_dir, ledger_dir } })),
            _ => Err(NAME_REG_CFG.into()),
        }
    }

    /// The path of `k_R` from the environment. Refused by name when unset.
    pub fn key_from_env() -> Result<PathBuf, String> {
        std::env::var_os(ENV_KEY).map(PathBuf::from).ok_or_else(|| NAME_REG_KEY.to_string())
    }

    pub fn prebind(cfg: &RegCfg, sb14: &[u8], mode: EndMode) -> Result<u8, String> {
        let stmt = *sb14.get(8).ok_or("SB14 shorter than 9 bytes")?;
        if !is_v6zk(stmt) {
            return Err(NAME_REG_END_BYTE.into());
        }
        if mode != EndMode::Private {
            return Err(NAME_REG_MODE.into());
        }
        let raw = std::fs::read(&cfg.mr14).map_err(|e| format!("MR14 read {}: {e}", cfg.mr14.display()))?;
        let parsed = parse_mr14_file(&raw).map_err(str::to_string)?;
        let mr14 = parsed.mr14;
        let dom = u32::from_le_bytes([mr14[8], mr14[9], mr14[10], mr14[11]]);
        let rv = mr14[9];
        if &mr14[..8] != b"FASRMR14" || rv < 2 || model_leaf_domain(stmt, Some(rv))? != dom || mr14[52] != 7 {
            return Err(NAME_REG_MR14.into());
        }
        // CC-53: the digest of E(W) for this registration is the first absorb of the transcript.
        let mut r_r = [0u8; 32];
        r_r.copy_from_slice(&mr14[12..44]);
        zkml_reduction::fasr_next::v6_guards::install_ew_registration(&r_r);
        Ok(rv)
    }

    /// Fail-fast environment check before model load (zero ledger charge, zero GPU work).
    /// Refuses `ZKML_REGISTERED_MR14` at any non-`0xF6` byte with [`NAME_REG_END_BYTE`], refuses
    /// missing registration env at exact `0xF6` private with [`NAME_REG_F6_UNREG`], validates the
    /// `.mr14` file, `REG14` match on disk, and `k_R` key file readability.
    pub fn check_env_for(stmt: u8, mode: EndMode) -> Result<Option<RegCfg>, String> {
        if std::env::var_os(ENV_MR14).is_some() && !is_v6zk(stmt) {
            return Err(NAME_REG_END_BYTE.into());
        }
        match cfg_from_env()? {
            Some(cfg) => {
                if !is_v6zk(stmt) {
                    return Err(NAME_REG_END_BYTE.into());
                }
                if mode != EndMode::Private {
                    return Err(NAME_REG_MODE.into());
                }
                let raw = std::fs::read(&cfg.mr14).map_err(|e| format!("MR14 read {}: {e}", cfg.mr14.display()))?;
                let parsed = parse_mr14_file(&raw).map_err(str::to_string)?;
                let mr14 = parsed.mr14;
                let dom = u32::from_le_bytes([mr14[8], mr14[9], mr14[10], mr14[11]]);
                let rv = mr14[9];
                if &mr14[..8] != b"FASRMR14"
                    || rv < 2
                    || model_leaf_domain(stmt, Some(rv))? != dom
                    || mr14[52] != 7
                    || mr14[12..44] == [0u8; 32]
                {
                    return Err(NAME_REG_MR14.into());
                }
                let mut r_r = [0u8; 32];
                r_r.copy_from_slice(&mr14[12..44]);
                let disk_reg14 = std::fs::read(cfg.dirs.reg14_path(&r_r)).map_err(|e| format!("REG14 read: {e}"))?;
                if let Some(file_reg14) = parsed.reg14 {
                    if disk_reg14.as_slice() != file_reg14.as_slice() {
                        return Err(NAME_REG_RV.into());
                    }
                } else if disk_reg14.get(8) != Some(&rv) {
                    return Err(NAME_REG_RV.into());
                }
                // E-16 (8) id 09 (ST-08): empty ledger dir refuses by NAME_LEDGER_NOT_CONFIGURED before R14.
                if cfg.dirs.ledger_dir.as_os_str().is_empty() {
                    return Err(zkml_verifier::registration_v4::e16_kat::NAME_LEDGER_NOT_CONFIGURED.into());
                }
                // R14: an exhausted budget refuses here, before any weight reaches the host or the GPU
                check_open_budget(&cfg.dirs, &r_r).map_err(|e| format!("{}: {}", e.name, e.detail))?;
                let kp = key_from_env()?;
                let _key = ModelKey::load(&kp)?;
                Ok(Some(cfg))
            }
            None => {
                if is_v6zk(stmt) && mode == EndMode::Private && !allow_unreg_f6_active() {
                    return Err(NAME_REG_F6_UNREG.into());
                }
                Ok(None)
            }
        }
    }

    /// The prover fail-fast of `begin`, right after the model root exists: with no config it is a
    /// no-op at every byte. With a config it refuses (1) a byte other than `0xF6`, (2) a mode other
    /// than 7, (3) a malformed or mis-shaped `.mr14`, a leaf domain other than the registered `rv`
    /// one, a model root other than `R_R`, or a `REG14` mismatch against disk, and only then
    /// (4) charges 1 opening of `R_R`.
    /// `leaf_domain` is the domain the commit hashed oracle 5 at.
    pub fn gate_with(
        cfg: Option<&RegCfg>,
        sb14: &[u8],
        mode: EndMode,
        lay: &EndLayout,
        mr: &RootRecord,
        leaf_domain: u32,
    ) -> Result<Option<u64>, String> {
        let Some(cfg) = cfg else { return Ok(None) };
        let stmt = *sb14.get(8).ok_or("SB14 shorter than 9 bytes")?;
        if !is_v6zk(stmt) {
            return Err(NAME_REG_END_BYTE.into());
        }
        if mode != EndMode::Private {
            return Err(NAME_REG_MODE.into());
        }
        let raw = std::fs::read(&cfg.mr14).map_err(|e| format!("MR14 read {}: {e}", cfg.mr14.display()))?;
        let parsed = parse_mr14_file(&raw).map_err(str::to_string)?;
        let reg = bind_registered_end(stmt, &parsed.mr14, lay.model, lay.boundary, [0u8; 32], &mr.root, leaf_domain).map_err(|e| e.why)?;
        let r_r = reg.est.model_root;
        let disk_reg14 = std::fs::read(cfg.dirs.reg14_path(&r_r)).map_err(|e| format!("REG14 read: {e}"))?;
        if let Some(file_reg14) = parsed.reg14 {
            if disk_reg14.as_slice() != file_reg14.as_slice() {
                return Err(NAME_REG_RV.into());
            }
        } else if disk_reg14.get(8) != Some(&reg.rv) {
            return Err(NAME_REG_RV.into());
        }
        charge_open(&cfg.dirs, &r_r).map(Some).map_err(|e| format!("{}: {}", e.name, e.detail))
    }

    pub fn gate(sb14: &[u8], mode: EndMode, lay: &EndLayout, mr: &RootRecord, leaf_domain: u32) -> Result<Option<u64>, String> {
        gate_with(cfg_from_env()?.as_ref(), sb14, mode, lay, mr, leaf_domain)
    }
}

#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub use gpu::*;

#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
mod gpu {
    use super::*;
    use crate::c2p_gpu::{self, DevSlot, GpuCommitment, GpuSeed, Slot, END_LAYER};
    use zkml_reduction::fasr_next::c2p::params::Params;
    use zkml_reduction::fasr_next::c2p::pcs::{CommitCfg, Shape};
    use zkml_reduction::fasr_next::fs::FsChain;

    /// The 2 data commitments and the opening of `O_end`, 1 proof, 1 seed.
    pub struct EndProver<'s> {
        seed: &'s GpuSeed,
        p: Params,
        pub lay: EndLayout,
        pub mode: EndMode,
        model: Option<GpuCommitment<'s>>,
        boundary: Option<GpuCommitment<'s>>,
        /// Registered `0xF6` only: the model seed and `rv` oracle 5 is committed and opened under.
        model_seed: Option<(&'s c2p_gpu::ModelSeed, u8)>,
        pub claims: EndClaims,
        /// Linear claims of the private profile (11.6 (b)); MSC fills them.
        pub lin: Vec<c2p_gpu::LinClaim<E>>,
    }

    /// What `O_end` leaves in the proof: the opening wire and the roots.
    pub struct EndProof {
        pub model_root: [u8; 32],
        pub boundary_root: [u8; 32],
        pub mask_root: Option<[u8; 32]>,
        pub wire: Vec<u8>,
    }

    const _: () = assert!(END_LAYER == super::END_LAYER_FIELD);

    fn cfg(mode: EndMode, oracle: u32) -> CommitCfg {
        super::end_cfg(mode, oracle)
    }

    impl<'s> EndProver<'s> {
        pub fn new(seed: &'s GpuSeed, p: Params, lay: EndLayout, mode: EndMode) -> EndProver<'s> {
            lay.check_mode(mode).unwrap_or_else(|e| panic!("{e}"));
            let claims = EndClaims::new(lay.clone(), mode);
            EndProver { seed, p, lay, mode, model: None, boundary: None, model_seed: None, claims, lin: Vec::new() }
        }

        /// Oracle 5 is committed, restored and opened under `k_R` at `rv` (registered `0xF6`).
        pub fn with_model_seed(mut self, ms: &'s c2p_gpu::ModelSeed, rv: u8) -> Self {
            self.model_seed = Some((ms, rv));
            self
        }

        fn shape(&self, oracle: u32) -> Shape {
            let (log_n, log_m) = self.lay.shape(oracle);
            Shape { log_n, log_m }
        }

        /// The run `[offset, offset + len)` lies inside 1 slot of the oracle
        /// (a fused head matrix is written as 1 run per head).
        fn slot_ok(&self, oracle: u32, offset: u64, len: u64) -> Result<(), String> {
            let inside = |s: &&EndSlot| s.oracle == oracle && s.offset <= offset && offset + len <= s.offset + (1u64 << s.log_size);
            match self.lay.slots.iter().find(inside) {
                Some(_) => Ok(()),
                None => Err(format!("no slot of oracle {oracle} holds {len} cells at offset {offset}")),
            }
        }

        /// Commit oracle 5 or 6 from host slots; returns `MR14` / `BR14`.
        /// Oracle 5 first (O-D1), at the point `MR14` is absorbed.
        pub fn commit_host(&mut self, oracle: u32, slots: &[Slot<'_>]) -> Result<RootRecord, String> {
            for s in slots {
                self.slot_ok(oracle, s.offset, s.cells.len() as u64)?;
            }
            let c = match self.model_seed {
                Some((ms, rv)) if oracle == ORACLE_MODEL => {
                    GpuCommitment::commit_model_registered_slots(ms, slots, self.shape(oracle), cfg(self.mode, oracle), rv, &self.p)
                }
                _ => GpuCommitment::commit_slots(self.seed, slots, self.shape(oracle), cfg(self.mode, oracle), &self.p),
            }
            .map_err(|e| format!("commit oracle {oracle}: {e:?}"))?;
            Ok(self.keep(oracle, c))
        }

        /// [`EndProver::commit_host`] from resident device slots (Montgomery words).
        ///
        /// # Safety
        /// As [`GpuCommitment::commit_dev_slots`].
        pub unsafe fn commit_dev(&mut self, oracle: u32, slots: &[DevSlot]) -> Result<RootRecord, String> {
            if self.model_seed.is_some() && oracle == ORACLE_MODEL {
                return Err("registered model commit takes host slots only (k_R seeds the host path)".into());
            }
            for s in slots {
                self.slot_ok(oracle, s.offset, s.len)?;
            }
            let c = unsafe {
                GpuCommitment::commit_dev_slots(self.seed, slots, true, self.shape(oracle), cfg(self.mode, oracle), &self.p)
            }
            .map_err(|e| format!("commit oracle {oracle}: {e:?}"))?;
            Ok(self.keep(oracle, c))
        }

        /// Restore an already-committed oracle from saved host Merkle state and slot cells (L4).
        pub fn restore_host(
            &mut self,
            oracle: u32,
            mut kept: GpuCommitment<'s>,
            slots: &[Slot<'_>],
        ) -> Result<RootRecord, String> {
            for s in slots {
                self.slot_ok(oracle, s.offset, s.cells.len() as u64)?;
            }
            match self.model_seed {
                Some((ms, _)) if oracle == ORACLE_MODEL => kept.restore_model_registered_slots(ms, slots, &self.p),
                _ => kept.restore_rows_slots(slots, &self.p),
            }
            .map_err(|e| format!("restore oracle {oracle}: {e:?}"))?;
            Ok(self.keep(oracle, kept))
        }

        /// Drop the device row buffer and hand back the host Merkle state for `restore_host` (L4).
        pub fn take_dropped(&mut self, oracle: u32) -> Result<GpuCommitment<'s>, String> {
            let slot = if oracle == ORACLE_MODEL { &mut self.model } else { &mut self.boundary };
            let mut c = slot.take().ok_or_else(|| format!("missing oracle {oracle}"))?;
            c.drop_rows().map_err(|e| format!("drop_rows oracle {oracle}: {e:?}"))?;
            Ok(c)
        }

        fn keep(&mut self, oracle: u32, c: GpuCommitment<'s>) -> RootRecord {
            let rec = root_record(&self.lay, self.mode, oracle, c.root());
            if oracle == ORACLE_MODEL {
                self.model = Some(c);
            } else {
                self.boundary = Some(c);
            }
            rec
        }

        /// `O_end`: once, after the last claim (O-D5). Mode 7 commits the
        /// mask (oracle 7) here, before T1.
        pub fn finish<F: FsChain>(mut self, tr: &mut F) -> Result<EndProof, String> {
            let (Some(m), Some(b)) = (self.model.take(), self.boundary.take()) else {
                return Err("O_end before the model and boundary commitments".into());
            };
            let claims = self.claims.close().clone();
            let mask = match self.mode {
                EndMode::Private => Some(
                    GpuCommitment::commit_zk_mask_e(self.seed, self.lay.ell_max(), END_LAYER, &self.p)
                        .map_err(|e| format!("mask: {e:?}"))?,
                ),
                EndMode::Open => None,
            };
            let mut refs: Vec<&GpuCommitment<'_>> = vec![&m, &b];
            let mut cl = claims.to_vec();
            if let Some(k) = &mask {
                refs.push(k);
                cl.push(Vec::new());
            }
            let wire = match self.model_seed {
                Some((ms, _)) => c2p_gpu::open_end_with_model_seed(ms, &refs, &cl, &self.lin, &self.p, tr),
                None => c2p_gpu::open_end(&refs, &cl, &self.lin, &self.p, tr),
            }
            .map_err(|e| format!("open_end: {e:?}"))?;
            Ok(EndProof { model_root: m.root(), boundary_root: b.root(), mask_root: mask.as_ref().map(|k| k.root()), wire })
        }
    }
}

/// The proof-end of 1 version-4 proof (mode 0): the heads `MR14` and `BR14`
/// committed before the proof, `O_end` after the last claim, and the bytes
/// the container writer reads. State is per proving thread.
pub mod end {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    use crate::resident::model::sound::LayerFieldWeights;
    use crate::transcript::Transcript;
    use std::cell::RefCell;

    /// Slot cells as `(first cell, cells)`, sorted, no overlap.
    pub type SlotData = Vec<(u64, Vec<B>)>;

    #[cfg(test)]
    thread_local! {
        /// Test hook: per guard drop, `(words, words still nonzero after the scrub, before the free)`.
        static SLOT_DROP_READBACK: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    }

    /// Owner of slot cells (`SlotData`) that zeroes them when it drops, on every path: normal drop,
    /// `?` out of the caller and unwind. `secret == false` (open profile: public weights) drops only.
    /// The scrub is serial (no rayon in `Drop`, so an unwind never fans out to a pool). After
    /// [`SlotGuard::take`] or [`release_slots`] the guard is empty and its drop is free. The cells
    /// of Secret data (S0 head scalars, `m_u` words, the 656 class-C homes, the private weights)
    /// live in a guard from the moment they are built until the proof-end release (L-056, R-SC3).
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels", test)), allow(dead_code))]
    pub struct SlotGuard {
        data: SlotData,
        secret: bool,
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels", test)), allow(dead_code))]
    impl SlotGuard {
        /// Take ownership of `data`. `secret` is true in the private profile.
        pub fn new(data: SlotData, secret: bool) -> Self {
            Self { data, secret }
        }

        /// One slot at cell `at`.
        pub fn one(at: u64, cells: Vec<B>, secret: bool) -> Self {
            Self { data: vec![(at, cells)], secret }
        }

        /// Move the slots out (no copy); the guard stays empty, so its drop scrubs nothing.
        pub fn take(&mut self) -> SlotData {
            std::mem::take(&mut self.data)
        }
    }

    impl std::ops::Deref for SlotGuard {
        type Target = SlotData;
        fn deref(&self) -> &SlotData {
            &self.data
        }
    }

    impl std::ops::DerefMut for SlotGuard {
        fn deref_mut(&mut self) -> &mut SlotData {
            &mut self.data
        }
    }

    impl Drop for SlotGuard {
        fn drop(&mut self) {
            if !self.secret {
                return;
            }
            for (_, cells) in self.data.iter_mut() {
                crate::gpu_pipeline::scrub_plain_serial(cells);
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            #[cfg(test)]
            SLOT_DROP_READBACK.with(|r| {
                let zero = B::from(0u64);
                let words: usize = self.data.iter().map(|(_, c)| c.len()).sum();
                let live: usize = self.data.iter().map(|(_, c)| c.iter().filter(|w| **w != zero).count()).sum();
                r.borrow_mut().push((words, live));
            });
        }
    }

    fn par_clone_slice(data: &[B]) -> Vec<B> {
        use rayon::prelude::*;
        const CHUNK: usize = 1 << 20;
        let n = data.len();
        if n < CHUNK * 2 {
            return data.to_vec();
        }
        let mut out = Vec::<B>::with_capacity(n);
        out.spare_capacity_mut()[..n]
            .par_chunks_mut(CHUNK)
            .zip(data.par_chunks(CHUNK))
            .for_each(|(dst, src)| {
                // SAFETY: `dst` and `src` are disjoint, aligned, and have equal length; `B: Copy`.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr() as *mut B, src.len());
                }
            });
        // SAFETY: every slot in `0..n` was copied above.
        unsafe {
            out.set_len(n);
        }
        out
    }

    fn check_put<'a>(
        jobs: &mut Vec<(u64, &'a [B])>,
        lay: &EndLayout,
        oracle: u32,
        name: &str,
        at: u64,
        data: &'a [B],
    ) -> Result<(), String> {
        let s = lay.slot(name, oracle).ok_or_else(|| format!("no slot {name} in oracle {oracle}"))?;
        if at + data.len() as u64 > s.offset + (1u64 << s.log_size) {
            return Err(format!("slot {name}: {} cells, the slot holds 2^{}", data.len(), s.log_size));
        }
        jobs.push((at, data));
        Ok(())
    }

    fn put(out: &mut SlotData, lay: &EndLayout, oracle: u32, name: &str, at: u64, data: &[B]) -> Result<(), String> {
        let s = lay.slot(name, oracle).ok_or_else(|| format!("no slot {name} in oracle {oracle}"))?;
        if at + data.len() as u64 > s.offset + (1u64 << s.log_size) {
            return Err(format!("slot {name}: {} cells, the slot holds 2^{}", data.len(), s.log_size));
        }
        out.push((at, par_clone_slice(data)));
        Ok(())
    }

    /// Fused head matrix: head `h` fills `[offset + h per, ..)` (11.4 (b)).
    fn check_fused<'a>(
        jobs: &mut Vec<(u64, &'a [B])>,
        lay: &EndLayout,
        name: &str,
        heads: &'a [Vec<B>],
    ) -> Result<(), String> {
        let s = lay.slot(name, ORACLE_MODEL).ok_or_else(|| format!("no slot {name}"))?;
        let hv = heads.len().next_power_of_two().trailing_zeros();
        let per = heads.first().map_or(0, Vec::len);
        if heads.iter().any(|h| h.len() != per) || !per.is_power_of_two() || per.trailing_zeros() + hv != s.log_size {
            return Err(format!("slot {name}: the fused head matrix is not 2^{} cells", s.log_size));
        }
        for (h, e) in heads.iter().enumerate() {
            check_put(jobs, lay, ORACLE_MODEL, name, s.offset + (h * per) as u64, e)?;
        }
        Ok(())
    }

    /// The cells of oracle 5 as sparse slots, from the port's field tensors.
    pub fn model_slot_data(lay: &EndLayout, w_embed: &[B], w_unemb: &[B], fw: &[LayerFieldWeights]) -> Result<SlotData, String> {
        use rayon::prelude::*;
        let mut jobs: Vec<(u64, &[B])> = Vec::with_capacity(2 + fw.len() * 83);
        let at = |n: &str| lay.slot(n, ORACLE_MODEL).map(|s| s.offset).ok_or_else(|| format!("no slot {n}"));
        check_put(&mut jobs, lay, ORACLE_MODEL, "embedding", at("embedding")?, w_embed)?;
        check_put(&mut jobs, lay, ORACLE_MODEL, "unembedding", at("unembedding")?, w_unemb)?;
        if fw.len() != lay.layers as usize {
            return Err(format!("{} layers do not fit the layout of {}", fw.len(), lay.layers));
        }
        for (i, lw) in fw.iter().enumerate() {
            for (n, d) in [("gate", &lw.gate), ("up", &lw.up), ("down", &lw.down)] {
                let n = format!("{n}_{i}");
                check_put(&mut jobs, lay, ORACLE_MODEL, &n, at(&n)?, d)?;
            }
            for (n, h) in [("wq", &lw.wq), ("wo", &lw.wo), ("wk", &lw.wk), ("wv", &lw.wv)] {
                check_fused(&mut jobs, lay, &format!("{n}_{i}"), h)?;
            }
        }
        let mut out: SlotData = jobs
            .into_par_iter()
            .map(|(off, data)| (off, par_clone_slice(data)))
            .collect();
        out.sort_by_key(|x| x.0);
        Ok(out)
    }

    /// The cells of oracle 6 in the open profile: `x0` only (11.4 (c)).
    pub fn boundary_slot_data_open(lay: &EndLayout, x0: &[B]) -> Result<SlotData, String> {
        let mut out = SlotData::new();
        let s = lay.slot("x0", ORACLE_BOUNDARY).ok_or("no slot x0")?;
        put(&mut out, lay, ORACLE_BOUNDARY, "x0", s.offset, x0)?;
        Ok(out)
    }

    /// What `O_end` leaves for the writer.
    pub struct EndOut {
        pub model_root: [u8; 32],
        pub boundary_root: [u8; 32],
        pub wire: Vec<u8>,
        /// Claims routed to `Lambda`: oracle 5, oracle 6.
        pub counts: (usize, usize),
        /// Mode 7: the root of the `O_end` mask (oracle 7), also in the container (11.7 (b)).
        pub mask_root: Option<[u8; 32]>,
    }

    struct State {
        lay: EndLayout,
        mr: RootRecord,
        br: RootRecord,
        /// Private profile: the oracle-6 root is computed after the forward (`commit_boundary`).
        br_pending: bool,
        head: u8,
        mode: EndMode,
        out: Option<EndOut>,
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        gpu: Gpu,
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    struct Gpu {
        seed: &'static crate::c2p_gpu::GpuSeed,
        model_seed: Option<(&'static crate::c2p_gpu::ModelSeed, u8)>,
        sb14: Vec<u8>,
        hiding: u8,
        model: SlotGuard,
        boundary: SlotGuard,
        kept_model: Option<crate::c2p_gpu::GpuCommitment<'static>>,
        kept_boundary: Option<crate::c2p_gpu::GpuCommitment<'static>>,
    }

    thread_local! {
        static END: RefCell<Option<State>> = const { RefCell::new(None) };
    }

    pub fn on() -> bool {
        END.with(|e| e.borrow().is_some())
    }

    /// The proof-end layout of this proof (after `begin`).
    pub fn layout() -> Option<EndLayout> {
        END.with(|e| e.borrow().as_ref().map(|s| s.lay.clone()))
    }

    /// `(seq, layers, statement hiding byte)` of this proof (after `begin`): the replay hand-off inputs.
    pub fn replay_shape() -> Option<(u32, u32, u8)> {
        END.with(|e| e.borrow().as_ref().map(|s| (s.lay.seq, s.lay.layers, s.gpu.hiding)))
    }

    /// Private profile: is the oracle-6 root still to be committed (`commit_boundary`)?
    pub fn boundary_pending() -> bool {
        END.with(|e| e.borrow().as_ref().is_some_and(|s| s.br_pending))
    }

    /// Oracle-6 (`BR14`) root after `commit_boundary` has committed the boundary.
    pub fn boundary_root() -> Option<[u8; 32]> {
        END.with(|e| e.borrow().as_ref().and_then(|s| (!s.br_pending).then_some(s.br.root)))
    }

    /// Private profile: `msc/root6` is framed on `t` (BR14 absorbed).
    pub fn root6_framed() -> bool {
        END.with(|e| e.borrow().as_ref().is_some_and(|s| s.mode == EndMode::Private && s.head >= 2))
    }

    /// `MR14` and `BR14` of the committed heads (mode 0), once `begin` ran.
    pub fn records() -> Option<(RootRecord, RootRecord)> {
        END.with(|e| e.borrow().as_ref().map(|s| (s.mr.clone(), s.br.clone())))
    }

    /// `MR14`: right after `SB14` on `t`, before P1 (O-D1).
    pub fn absorb_mr14(t: &mut Transcript) {
        END.with(|e| {
            if let Some(s) = e.borrow_mut().as_mut() {
                assert_eq!(s.head, 0, "version 4: MR14 out of order");
                s.head = 1;
                t.absorb_bytes(&s.mr.bytes());
            }
        });
    }

    /// `BR14`: the first P2 event on `t` (O-D1).
    pub fn absorb_br14(t: &mut Transcript) {
        END.with(|e| {
            if let Some(s) = e.borrow_mut().as_mut() {
                assert!(!s.br_pending, "version 4: BR14 before commit_boundary (private profile)");
                assert_eq!(s.head, 1, "version 4: BR14 out of order");
                s.head = 2;
                t.absorb_bytes(&s.br.bytes());
                if s.mode == EndMode::Private {
                    // E-11: `msc/root6` is 1 frame on `t` right after BR14 (private profile).
                    use zkml_reduction::fasr_next::fs::FsChain;
                    zkml_reduction::fasr_next::tview::TView::new(t).absorb(zkml_reduction::fasr_next::tags::MSC_ROOT6, &s.br.root);
                }
            }
        });
    }

    /// The row-scale vectors bound by RS14 (E-14): every row-scale reduce of the proof takes its
    /// operand from this copy (1 source).
    pub struct Rs14 {
        pub final_rf: Vec<B>,
        pub attn_r: Vec<Vec<B>>,
        pub mlp_rf: Vec<Vec<B>>,
    }

    thread_local! {
        static RS14_DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Did this proof absorb RS14? (The writer refuses a version-4 open file without it.)
    pub fn rs14_done() -> bool {
        RS14_DONE.with(|d| d.get())
    }

    /// RS14 (erratum E-14, RED-FS1): at statement version 4, open profile, ONE `absorb_bytes` on `t`
    /// right after BR14 and before the seeding of `C_0`: `"FASRRS14" ++ u32 n_vec ++ u32 rows ++` the
    /// `2 L + 1` vectors in port slot order (`final_rf`, then `attn_r[l]`, `mlp_rf[l]` per layer), each
    /// value 1 canonical base element, `u64` LE. `None` when no version-4 proof-end runs or in the
    /// private profile (RS14 is absent there: the row scales are slots of oracle 6).
    pub fn absorb_rs14(
        t: &mut Transcript,
        final_rf: &[B],
        attn_r: &[Vec<B>],
        mlp_rf: &[Vec<B>],
    ) -> Result<Option<Rs14>, String> {
        const SHAPE: &str = "row-scale vectors not of the statement's shape";
        let lay = END.with(|e| e.borrow().as_ref().map(|s| (s.lay.layers as usize, s.lay.seq as usize, s.br.mode)));
        let Some((layers, rows, mode)) = lay else { return Ok(None) };
        if mode != MODE_OPEN {
            return Ok(None);
        }
        let ok = |v: &[B]| v.len() == rows && zkml_reduction::resident::attn::sound::row_scales_are_positive_dyadics(v);
        if attn_r.len() != layers || mlp_rf.len() != layers || !ok(final_rf) || !attn_r.iter().all(|v| ok(v)) || !mlp_rf.iter().all(|v| ok(v)) {
            return Err(SHAPE.to_string());
        }
        let n_vec = 2 * layers + 1;
        let mut rec = Vec::with_capacity(16 + 8 * n_vec * rows);
        rec.extend_from_slice(b"FASRRS14");
        rec.extend_from_slice(&(n_vec as u32).to_le_bytes());
        rec.extend_from_slice(&(rows as u32).to_le_bytes());
        let mut put = |v: &[B]| {
            for x in v {
                rec.extend_from_slice(&zkml_reduction::fasr_next::field::canon(*x).to_le_bytes());
            }
        };
        put(final_rf);
        for l in 0..layers {
            put(&attn_r[l]);
            put(&mlp_rf[l]);
        }
        t.absorb_bytes(&rec);
        RS14_DONE.with(|d| d.set(true));
        Ok(Some(Rs14 { final_rf: final_rf.to_vec(), attn_r: attn_r.to_vec(), mlp_rf: mlp_rf.to_vec() }))
    }

    /// A copy of the finished proof-end bytes: model root, boundary root and
    /// the `O_end` wire (the writer runs twice: self check and file).
    pub fn out_parts() -> Option<([u8; 32], [u8; 32], Vec<u8>)> {
        END.with(|e| {
            let g = e.borrow();
            let o = g.as_ref()?.out.as_ref()?;
            Some((o.model_root, o.boundary_root, o.wire.clone()))
        })
    }

    /// Mode 7: the `O_end` mask root for the container (after `o_end`).
    pub fn out_mask_root() -> Option<[u8; 32]> {
        END.with(|e| e.borrow().as_ref()?.out.as_ref()?.mask_root)
    }

    /// CC-17 (S4-08): the seed record of this run, to read BEFORE [`clear`]: the registered root
    /// (`MR14`) and the public mask root. `Ok(None)` off exact `0xF6`, with no registration env
    /// (nothing to log under), or before `begin`.
    pub fn seed_journal_capture(stmt: u8) -> Result<Option<(crate::hide_seed::ProveSeedRecord, std::path::PathBuf)>, String> {
        if !zkml_verifier::fasr_next::is_v6zk(stmt) {
            return Ok(None);
        }
        let Some(cfg) = super::registered::cfg_from_env()? else { return Ok(None) };
        let Some((mr, _)) = records() else { return Ok(None) };
        let rec = crate::hide_seed::ProveSeedRecord { r_r: mr.root, mask_root: out_mask_root() };
        Ok(Some((rec, cfg.dirs.ledger_dir)))
    }

    /// The finished proof-end (after `o_end`); the writer takes it once.
    pub fn take_out() -> Option<EndOut> {
        END.with(|e| e.borrow_mut().as_mut().and_then(|s| s.out.take()))
    }

    /// Overwrite the slot cells (parallel explicit_bzero / volatile), then drop them.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn zero_slots(d: &mut SlotData) {
        use rayon::prelude::*;
        const CHUNK: usize = 1 << 19;
        debug_assert_eq!(std::mem::size_of::<B>(), 8);
        debug_assert_eq!(unsafe { *(&B::from(0u64) as *const B as *const u64) }, 0u64);
        let zero_chunk = |ch: &mut [B]| {
            #[cfg(target_os = "linux")]
            {
                unsafe extern "C" {
                    fn explicit_bzero(s: *mut core::ffi::c_void, n: usize);
                }
                // SAFETY: `ch` is contiguous plain 8-byte `B` cells where 0 == `B::from(0u64)`.
                unsafe { explicit_bzero(ch.as_mut_ptr() as *mut core::ffi::c_void, std::mem::size_of_val(ch)) };
            }
            #[cfg(not(target_os = "linux"))]
            for c in ch.iter_mut() {
                // SAFETY: `c` is a valid, aligned `&mut` cell.
                unsafe { std::ptr::write_volatile(c, B::from(0u64)) };
            }
        };
        if std::thread::panicking() {
            // No rayon fan-out during unwind.
            for (_, cells) in d.iter_mut() {
                for ch in cells.chunks_mut(CHUNK) {
                    zero_chunk(ch);
                }
            }
        } else {
            d.par_iter_mut().for_each(|(_, cells)| {
                cells.par_chunks_mut(CHUNK).for_each(|ch| zero_chunk(ch));
            });
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        *d = Vec::new();
    }

    /// Zero passes run since start (the open profile must leave it at 0).
    pub static ZERO_PASSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// Private: zero then drop. Open: the weights are public, drop only.
    fn release_slots(mode: EndMode, d: &mut SlotData) {
        if mode == EndMode::Private {
            ZERO_PASSES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            zero_slots(d);
        } else {
            *d = Vec::new();
        }
    }

    /// Drop kept host-side `O_end` commitments while preserving `out` on normal completion (G-14).
    pub fn drop_kept_commitments() {
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        END.with(|e| {
            if let Some(st) = e.borrow_mut().as_mut() {
                st.gpu.kept_model = None;
                st.gpu.kept_boundary = None;
            }
        });
    }

    /// Clear `END` (dropping any kept `O_end` commitments) before a seed wipe (G-14).
    pub fn drop_state() {
        END.with(|e| *e.borrow_mut() = None);
    }

    /// Drop the state (the next proof starts clean) and wipe the seed.
    pub fn clear() {
        // Drop kept O_end commitments, PinRing, dcache, and front-cache before seed wipe (G-3/G-10/G-14).
        END.with(|e| *e.borrow_mut() = None);
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        {
            crate::c2p_gpu::GpuCommitment::free_staging();
            crate::c2p_gpu::drain_dcache();
        }
        crate::skel::full::evict_front_cache();
        if let Err(e) = crate::skel::attempt::wipe() {
            eprintln!("[SEED] {e}");
        }
        zkml_reduction::skel::v4port::set_heads(None);
        RS14_DONE.with(|d| d.set(false));
        crate::v4_route::clear_staged();
        crate::resident::head::sound::clear_staged_logit();
    }

    /// 1 term of the `O_end` claim check: oracle index (0 model, 1 boundary), first cell, log size,
    /// point (variable 0 = bit 0) and coefficient.
    pub struct ChkTerm<'a> {
        pub x: usize,
        pub offset: u64,
        pub log_size: u32,
        pub point: &'a [E],
        pub coef: E,
    }

    /// Diag `ZKML_OEND_CLAIMCHK`: the indices of the claims whose terms on the host cells miss their
    /// value. Prints only the index, the term layout and the count (no cell or value).
    /// Secret-class note: reads the Secret cells of the `O_end` slot guards in place (no copy, no D2H);
    /// each claim sum is zeroed after its compare. DEV diag, off by default, never in a row of record.
    pub fn oend_claim_check(tag: &str, claims: &[(Vec<ChkTerm<'_>>, E)], data: [&SlotData; 2]) -> Vec<usize> {
        use ark_ff::{Field, One, Zero};
        let cell = |x: usize, i: u64| -> B {
            let Some(d) = data.get(x) else { return B::zero() };
            let k = d.partition_point(|(o, _)| *o <= i);
            k.checked_sub(1).and_then(|k| d[k].1.get((i - d[k].0) as usize).copied()).unwrap_or_else(B::zero)
        };
        let term = |t: &ChkTerm<'_>| -> E {
            let mut e = vec![E::one()];
            for (k, z) in t.point.iter().enumerate() {
                let n = 1usize << k;
                e.resize(2 * n, E::zero());
                for i in 0..n {
                    let v = e[i];
                    e[i + n] = v * z;
                    e[i] = v * (E::one() - z);
                }
            }
            let s = e.iter().enumerate().fold(E::zero(), |s, (i, w)| s + *w * E::from_base_prime_field(cell(t.x, t.offset + i as u64)));
            s * t.coef
        };
        let bad: Vec<usize> = claims
            .iter()
            .enumerate()
            .filter(|(_, (ts, v))| {
                if ts.iter().any(|t| t.point.len() != t.log_size as usize) {
                    return true;
                }
                let mut sum = ts.iter().map(term).fold(E::zero(), |a, b| a + b);
                let bad = sum != *v;
                // SAFETY: `sum` is a valid local; the Secret-derived sum is zeroed before it drops.
                unsafe { std::ptr::write_volatile(&mut sum, E::zero()) };
                bad
            })
            .map(|(i, _)| i)
            .collect();
        for &i in bad.iter().take(32) {
            let lay: Vec<(usize, u64, u32)> = claims[i].0.iter().map(|t| (t.x, t.offset, t.log_size)).take(8).collect();
            eprintln!("[OEND_CLAIMCHK] {tag} claim {i} eq 0 terms {} (x, offset, log_size) {lay:?}", claims[i].0.len());
        }
        let sig = |i: usize| {
            let mut s: Vec<(usize, u32)> = claims[i].0.iter().map(|t| (t.x, t.log_size)).collect();
            s.sort_unstable();
            s
        };
        let mut by: std::collections::BTreeMap<Vec<(usize, u32)>, (usize, usize)> = std::collections::BTreeMap::new();
        (0..claims.len()).for_each(|i| by.entry(sig(i)).or_default().0 += 1);
        bad.iter().for_each(|&i| by.entry(sig(i)).or_default().1 += 1);
        for (s, (n, b)) in &by {
            eprintln!("[OEND_CLAIMCHK] {tag} shape (x, log_size) {s:?} claims {n} bad {b}");
        }
        for (class, [n, b, nohome]) in oend_home_split(claims, &bad, &term) {
            eprintln!("[OEND_CLAIMCHK] {tag} home {class} claims {n} bad {b} holds_without_home {nohome}");
        }
        eprintln!("[OEND_CLAIMCHK] {tag} claims {} bad {}", claims.len(), bad.len());
        bad
    }

    /// Diag: the cells of `cells` that differ from `col` (as field words); a length difference
    /// counts every cell of the longer side past the shorter. Count only.
    pub fn rs_col_mismatches(col: &[u64], cells: &[B]) -> usize {
        let n = col.len().min(cells.len());
        let diff = (0..n).filter(|&i| B::from(col[i]) != cells[i]).count();
        diff + col.len().max(cells.len()) - n
    }

    /// The `O_end` home group of each named class at the record slot (`MSC_SLOT_OFFSET`), by first
    /// oracle-6 cell: the C6 receivers (`wo`, `down`, `gate`, `wv`), class C, `n3` and `x0`.
    pub fn oend_home_cells() -> std::collections::BTreeMap<u64, &'static str> {
        use zkml_reduction::skel::mask_slot as ms;
        let base = zkml_reduction::fasr_next::c2p::msc::MSC_SLOT_OFFSET;
        let at = |q: u64| ms::oend_v6_scal_rel_cell(0xF6, q, 0).ok().map(|r| base + r);
        let mut m = std::collections::BTreeMap::new();
        let mut put = |q: u64, c: &'static str| {
            if let Some(x) = at(q) {
                m.insert(x, c);
            }
        };
        for l in 0..ms::OEND_T39B_LAYERS {
            (0..ms::OEND_T39B_HEADS).for_each(|h| put(ms::q_splits_head_at(l, h), "wo"));
            put(ms::q_splits_mlp_out_to_down(l), "down");
            put(ms::q_v6_gate_to_gate(l), "gate");
            (0..ms::OEND_T39B_KV_HEADS).for_each(|g| put(ms::q_v6_v_to_wv(l, g), "wv"));
        }
        (ms::Q_C0..ms::Q_C0 + 656).for_each(|q| put(q, "class_c"));
        (ms::Q_N3_0..ms::Q_RTIE_BLIND0).for_each(|q| put(q, "n3"));
        put(zkml_reduction::class_a_v6::x0_home_q(), "x0");
        m
    }

    /// Per home class: `[claims, bad, bad claims that hold once their home term is dropped]` (the
    /// last: the run carried no offset for the home, e.g. a DS whose target was not set). Claims
    /// with 0 or 2+ classed log-2 boundary terms go to `none` / `multi`. Counts only.
    pub fn oend_home_split(
        claims: &[(Vec<ChkTerm<'_>>, E)],
        bad: &[usize],
        term: &dyn Fn(&ChkTerm<'_>) -> E,
    ) -> std::collections::BTreeMap<&'static str, [usize; 3]> {
        let cells = oend_home_cells();
        let mut out: std::collections::BTreeMap<&'static str, [usize; 3]> = std::collections::BTreeMap::new();
        for (i, (ts, v)) in claims.iter().enumerate() {
            let homes: Vec<(usize, &'static str)> =
                ts.iter().enumerate().filter(|(_, t)| t.x == 1 && t.log_size == 2).filter_map(|(k, t)| cells.get(&t.offset).map(|c| (k, *c))).collect();
            let class = match homes.len() {
                0 => "none",
                1 => homes[0].1,
                _ => "multi",
            };
            let e = out.entry(class).or_default();
            e[0] += 1;
            if bad.binary_search(&i).is_ok() {
                e[1] += 1;
                if let [(k, _)] = homes[..] {
                    let mut rest = ts.iter().enumerate().filter(|(j, _)| *j != k).map(|(_, t)| term(t)).fold(E::from(0u64), |a, b| a + b);
                    e[2] += usize::from(rest == *v);
                    // SAFETY: `rest` is a valid local; the Secret-derived sum is zeroed before it drops.
                    unsafe { std::ptr::write_volatile(&mut rest, E::from(0u64)) };
                }
            }
        }
        out
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    mod gpu_impl {
        use super::*;
        use crate::c2p_gpu::{GpuSeed, Slot};
        use zkml_reduction::fasr_next::c2p::params::Params;
        use zkml_reduction::fasr_next::c2p_verify::{self as cv, Statement};
        use zkml_reduction::fasr_next::fs::FsChain;
        use zkml_reduction::skel::v4v::{end_chain, SYNC};

        fn slots(d: &SlotData) -> Vec<Slot<'_>> {
            d.iter().map(|(o, c)| Slot { offset: *o, cells: c }).collect()
        }

        /// Commit oracle 5, then oracle 6, for their roots only: the device
        /// state is freed at once and `o_end` redoes both (11.4 (k)).
        pub fn begin(lay: EndLayout, mode: EndMode, sb14: Vec<u8>, hiding: u8, model: SlotData, boundary: SlotData) -> Result<(), String> {
            // The cells scrub themselves on every path below (`?`, unwind, a later abort of the state).
            let secret = mode == EndMode::Private;
            let (model, boundary) = (SlotGuard::new(model, secret), SlotGuard::new(boundary, secret));
            lay.check_mode(mode)?;
            // CC-17 (S4-08): arm the seed journal of this run at exact 0xF6, before the seed draw and
            // before `charge_open`. `seed_journal_capture` + `record_prove_seed` close it.
            if sb14.get(8).is_some_and(|&b| zkml_verifier::fasr_next::is_v6zk(b)) {
                crate::hide_seed::seed_journal_begin();
            }
            // CC-53: a digest of an earlier run never reaches this transcript; `prebind` installs it.
            zkml_reduction::fasr_next::v6_guards::install_ew_digest(None);
            let seed = crate::skel::attempt::seed().map_err(|e| format!("seed: {e}"))?;
            // Private profile: oracle 6 holds the row scales and the logit row, known only after
            // the forward, so its root is computed later by `commit_boundary`, still before the
            // BR14 event (O-D1: MR14 before P1, BR14 the first P2 event).
            let pending = mode == EndMode::Private;

            let stmt_byte = *sb14.get(8).ok_or("SB14 shorter than 9 bytes")?;
            if std::env::var_os(registered::ENV_MR14).is_some()
                && !zkml_verifier::fasr_next::is_v6zk(stmt_byte)
            {
                return Err(zkml_reduction::fasr_next::c2p_verify::v4::NAME_REG_END_BYTE.into());
            }
            let model_seed = match registered::cfg_from_env()? {
                Some(cfg) => {
                    let rv = registered::prebind(&cfg, &sb14, mode)?;
                    let key = registered::ModelKey::load(&registered::key_from_env()?)?;
                    let sd = key.oracle_seed(ORACLE_MODEL, rv)?;
                    Some((crate::skel::attempt::model_seed(sd.as_array())?, rv))
                }
                None => {
                    if zkml_verifier::fasr_next::is_v6zk(stmt_byte)
                        && mode == EndMode::Private
                        && !registered::allow_unreg_f6_active()
                    {
                        return Err(registered::NAME_REG_F6_UNREG.into());
                    }
                    None
                }
            };
            let leaf_domain = match model_seed {
                Some((_, rv)) => registered::model_leaf_domain(sb14[8], Some(rv))?,
                None => registered::PROVER_MODEL_LEAF_DOMAIN,
            };
            let (mr, br, kept_model, kept_boundary) = {
                let mut pr = EndProver::new(seed, Params::SETTLED, lay.clone(), mode);
                if let Some((ms, rv)) = model_seed {
                    pr = pr.with_model_seed(ms, rv);
                }
                let mr = pr.commit_host(ORACLE_MODEL, &slots(&model))?;
                registered::gate(&sb14, mode, &lay, &mr, leaf_domain)?;
                let km = Some(pr.take_dropped(ORACLE_MODEL)?);
                let (br, kb) = if pending {
                    (root_record(&lay, mode, ORACLE_BOUNDARY, [0u8; 32]), None)
                } else {
                    let br = pr.commit_host(ORACLE_BOUNDARY, &slots(&boundary))?;
                    (br, Some(pr.take_dropped(ORACLE_BOUNDARY)?))
                };
                (mr, br, km, kb)
            };
            if !pending {
                zkml_reduction::skel::v4port::set_heads(Some((mr.bytes(), br.bytes())));
            }
            let st = State {
                lay,
                mr,
                br,
                br_pending: pending,
                head: 0,
                mode,
                out: None,
                gpu: Gpu { seed, model_seed, sb14, hiding, model, boundary, kept_model, kept_boundary },
            };
            END.with(|e| *e.borrow_mut() = Some(st));
            Ok(())
        }

        /// Private profile: commit oracle 6 with the slots staged from the forward (row scales, logit
        /// row; `extra`, sorted, no overlap) and the MSC mask cells (from the layout and the seed),
        /// right before the BR14 event. The slot list is the layout's.
        pub fn commit_boundary(extra: SlotData) -> Result<(), String> {
            // `extra` and `b` (home scalars, m_u words, head scalars) are Secret cells of this path:
            // guarded from here, so every `?` and every unwind zeroes them (S0, P2-2, P2-6).
            let mut extra = SlotGuard::new(extra, true);
            let mut st = END.with(|e| e.borrow_mut().take()).ok_or("commit_boundary before begin")?;
            let res = (|| -> Result<(), String> {
                if !st.br_pending {
                    return Err("commit_boundary: the boundary is already committed".into());
                }
                // Z2-B: at 0xF5 the buffer is allocated once at the whole slot (the head units' round
                // blocks and home scalars go after the weight rounds), so no growth frees a mask buffer
                let mut slot = crate::skel::msc_route::head_slot_cells(st.lay.seq, st.lay.layers)?;
                #[cfg(all(feature = "cuda_kernels", feature = "skel", feature = "field_k3"))]
                if slot.is_none() && zkml_reduction::skel::v4v::rtie_c1b::rtie_masked_now() {
                    slot = Some(usize::try_from(crate::skel::msc_route::head_geo()?.cells).map_err(|_| "rtie frame: slot size".to_string())?);
                }
                // `cells` scrubs itself on drop: every `?` below and every unwind
                let mut cells = crate::skel::msc_route::mask_slot_cells(st.lay.layers, slot)?;
                crate::skel::msc_route::head_slot_fill(st.lay.seq, st.lay.layers, &mut cells)?;
                #[cfg(all(feature = "cuda_kernels", feature = "skel"))]
                crate::resident::reduce::rslink::rsl_slot_fill(st.lay.layers, &mut cells)?;
                #[cfg(all(feature = "cuda_kernels", feature = "skel", feature = "field_k3"))]
                crate::gpu_ft_rtie::rtie_slot_fill(st.lay.seq, st.lay.layers, &mut cells)?;
                #[cfg(all(feature = "cuda_kernels", feature = "skel", feature = "field_k3"))]
                crate::gpu_ft_rtie::headft_slot_fill(st.lay.seq, st.lay.layers, &mut cells)?;
                #[cfg(all(feature = "cuda_kernels", feature = "skel", feature = "field_k3"))]
                crate::gpu1to1::t39b_live::oend_slot_fill(st.gpu.sb14.get(8).copied().unwrap_or(0), &mut cells)?;
                crate::skel::msc_route::head_live_slot_fill(st.lay.seq, st.lay.layers, &mut cells)?;
                // H3 (T39_LIVE_N3): write Mode T `m_col[0]` at q = 1394 and verify reserved q /
                // OE-N3A hold fresh uniform words at exact 0xF6 (0 words written off 0xF6).
                let stmt_byte = st.gpu.sb14.get(8).copied().unwrap_or(0);
                // The boundary commits before layers stage Mode T: stage the O_end n3 band from the
                // seed here (the same words the Mode T / x0 proofs mask their finals with).
                let is_v7 = zkml_verifier::fasr_next::is_v7zk(stmt_byte);
                let n3_live = zkml_reduction::fasr_next::n3_iface::live_at(stmt_byte, st.lay.layers.saturating_sub(1), st.lay.layers);
                #[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
                if is_v7 {
                    crate::resident::layer_sound::stage_v7_oend_from_seed(stmt_byte, st.lay.layers)?;
                } else if n3_live {
                    crate::resident::layer_sound::stage_layer15_oend_from_seed(stmt_byte, st.lay.layers - 1)?;
                }
                let n3_words = crate::skel::n3_fill::n3_oend_slot_fill(stmt_byte, &mut cells)?;
                if (n3_live || is_v7) && n3_words == 0 {
                    return Err(format!("{}: O_end n3 band unstaged at the boundary commit", zkml_reduction::skel::v4v::n3_oend_c1b::NAME_N3_SLOT));
                }

                #[cfg(feature = "field_k3")]
                crate::skel::msc_route::x0_home_slot_fill(st.lay.seq, st.lay.layers, &mut cells)?;
                let mut b = SlotGuard::one(st.lay.msc_base(), cells.iter().map(|&x| B::from(x)).collect(), true);
                drop(cells);
                let msc = st.lay.msc_base();
                for (off, cells) in extra.iter() {
                    let s = st.lay.slots.iter().find(|s| s.oracle == ORACLE_BOUNDARY && *off >= s.offset && *off < s.offset + (1u64 << s.log_size));
                    if s.is_none() || *off == msc {
                        return Err(format!("commit_boundary: slot data at cell {off} is not a slot of the layout ({} cells)", cells.len()));
                    }
                }
                st.gpu.boundary.extend(extra.take());
                st.gpu.boundary.extend(b.take());
                st.gpu.boundary.sort_by_key(|x| x.0);
                let mut pr = EndProver::new(st.gpu.seed, Params::SETTLED, st.lay.clone(), st.mode);
                let br = pr.commit_host(ORACLE_BOUNDARY, &slots(&st.gpu.boundary))?;
                st.gpu.kept_boundary = Some(pr.take_dropped(ORACLE_BOUNDARY)?);
                st.br = br;
                st.br_pending = false;
                eprintln!("[V4] BR14 (private, after the forward): root {}..", st.br.root.iter().take(8).map(|x| format!("{x:02x}")).collect::<String>());
                zkml_reduction::skel::v4port::set_heads(Some((st.mr.bytes(), st.br.bytes())));
                Ok(())
            })();
            END.with(|e| *e.borrow_mut() = Some(st));
            res
        }

        /// `O_end` (11.4 (f)): after the last claim on oracle 5 or 6. The
        /// claims come from the route sink; `C_end` is built from `t`.
        pub fn o_end(t: &mut Transcript) {
            let Some(mut st) = END.with(|e| e.borrow_mut().take()) else { return };
            crate::skel::attempt::abort_point("before_o_end");
            assert_eq!(st.head, 2, "version 4: O_end before MR14 and BR14");
            let c2_lin = route::take_lin();
            let claims = route::take().expect("version 4: O_end without the claim sink");
            let counts = claims.counts();
            if st.mode == EndMode::Open {
                let want = route::schedule_open(st.lay.layers);
                assert_eq!(counts, want, "claim count differs from the schedule: got {counts:?}, schedule {want:?}");
            }
            let (km, kb) = (st.gpu.kept_model.take(), st.gpu.kept_boundary.take());
            let g = &st.gpu;
            let mut pr = EndProver::new(g.seed, Params::SETTLED, st.lay.clone(), st.mode);
            if let Some((ms, rv)) = g.model_seed {
                pr = pr.with_model_seed(ms, rv);
            }
            let mr = match km {
                Some(kept) => pr.restore_host(ORACLE_MODEL, kept, &slots(&g.model)),
                None => pr.commit_host(ORACLE_MODEL, &slots(&g.model)),
            }
            .unwrap_or_else(|e| panic!("O_end restore model: {e}"));
            let br = match kb {
                Some(kept) => pr.restore_host(ORACLE_BOUNDARY, kept, &slots(&g.boundary)),
                None => pr.commit_host(ORACLE_BOUNDARY, &slots(&g.boundary)),
            }
            .unwrap_or_else(|e| panic!("O_end restore boundary: {e}"));
            assert_eq!((&mr, &br), (&st.mr, &st.br), "version 4: the redone model or boundary root differs");
            pr.claims = claims;
            if st.mode == EndMode::Private {
                // The closing claims of the masked weight sum-checks (11.6 (b), (d)) and the
                // (c2) claims, terms and claims sorted by their T2 bytes (11.6 (b) canonical order).
                let (mut msc, _msgs) = crate::skel::msc_route::take().unwrap_or_else(|e| panic!("O_end: {e}"));
                // Z2-B: 1 sigma claim per masked head unit joins the oracle 6 list (0xF5 only)
                msc.extend(crate::skel::msc_route::head_sigma_claims().unwrap_or_else(|e| panic!("O_end: {e}")));
                let mut lin: Vec<cv::verify::LinClaim> = msc.iter().map(super::super::c2::msc_to_cv).collect();
                lin.extend(c2_lin);
                for c in lin.iter_mut() {
                    c.terms.sort_by_key(|t| t.bytes());
                }
                lin.sort_by_key(|c| c.bytes());
                eprintln!("{}", zkml_reduction::skel::v4v::den_p10_c1b::oend_digest_line("prover", &lin));
                pr.lin = lin
                    .iter()
                    .map(|c| crate::c2p_gpu::LinClaim {
                        terms: c
                            .terms
                            .iter()
                            .map(|t| crate::c2p_gpu::LinTerm {
                                x: (t.oracle - ORACLE_MODEL) as usize,
                                offset: t.offset,
                                log_size: t.log_size,
                                point: t.point.iter().map(super::super::c2::from_gf).collect(),
                                coef: super::super::c2::from_gf(&t.coef),
                            })
                            .collect(),
                        value: super::super::c2::from_gf(&c.value),
                    })
                    .collect();
            }
            if crate::gpu1to1::t39b_c6_notes::oend_claimchk_on() {
                let data: [&SlotData; 2] = [&g.model, &g.boundary];
                for (x, list) in pr.claims.singles.iter().enumerate() {
                    let cl: Vec<_> = list
                        .iter()
                        .map(|c| (vec![ChkTerm { x, offset: c.slot.offset, log_size: c.slot.log_size, point: &c.point, coef: E::from(1u64) }], c.value))
                        .collect();
                    oend_claim_check(if x == 0 { "point model" } else { "point boundary" }, &cl, data);
                }
                let cl: Vec<_> = pr
                    .lin
                    .iter()
                    .map(|c| (c.terms.iter().map(|t| ChkTerm { x: t.x, offset: t.offset, log_size: t.log_size, point: &t.point, coef: t.coef }).collect(), c.value))
                    .collect();
                oend_claim_check("lin", &cl, data);
                #[cfg(feature = "cuda_kernels")]
                for (class, [ok, none, other, norun]) in crate::gpu1to1::t39b_c6_notes::c6_target_diag_take() {
                    eprintln!("[OEND_CLAIMCHK] c6 target {class}: note {ok} untargeted {none} other {other} no_run {norun}");
                }
                let rs = format!("rowscale_vec_{}", 2 * st.lay.layers);
                let at = st.lay.slots.iter().find(|s| s.oracle == ORACLE_BOUNDARY && s.name == rs).map(|s| s.offset);
                let cells = at.and_then(|o| g.boundary.iter().find(|(x, _)| *x == o)).map(|(_, c)| &c[..]);
                match (crate::skel::n3_fill::diag_take_rs(), cells) {
                    (Some(col), Some(c)) => eprintln!("[OEND_CLAIMCHK] xclose_b0 {rs} vs Mode T Rs: cells {} mismatched {}", c.len(), rs_col_mismatches(&col, c)),
                    (col, c) => eprintln!("[OEND_CLAIMCHK] xclose_b0 {rs}: mode_t_col {} slot {}", col.is_some(), c.is_some()),
                }
            }
            let cst = Statement::proof_end_at(st.lay.model, st.lay.boundary, st.mode.byte());
            let mut ch = end_chain(&t.digest(), &cst, &cv::verify::SETTLED, g.hiding, &g.sb14);
            let ep = pr.finish(&mut ch).unwrap_or_else(|e| panic!("O_end: {e}"));
            crate::skel::v4::mode7_complete(st.mode, ep.mask_root.is_some()).unwrap_or_else(|e| panic!("O_end: {e}"));
            t.absorb_bytes(SYNC);
            t.absorb_bytes(&ch.digest());
            eprintln!("[V4] O_end: wire {} B, claims model {} boundary {}", ep.wire.len(), counts.0, counts.1);
            st.out = Some(EndOut { model_root: ep.model_root, boundary_root: ep.boundary_root, wire: ep.wire, counts, mask_root: ep.mask_root });
            release_slots(st.mode, &mut st.gpu.model);
            release_slots(st.mode, &mut st.gpu.boundary);
            crate::c2p_gpu::GpuCommitment::free_staging();
            crate::skel::mask_audit::print(std::env::var_os(registered::ENV_MR14).is_some(), st.gpu.model_seed.is_some());
            // The opening wire is complete: the attempt's seed is wiped here (L5).
            #[cfg(feature = "seed_probe")]
            let wiped = crate::skel::attempt::wipe_strict();
            #[cfg(not(feature = "seed_probe"))]
            let wiped = crate::skel::attempt::wipe();
            if let Err(e) = wiped {
                panic!("O_end: {e}");
            }
            crate::skel::attempt::report("o_end");
            crate::skel::attempt::abort_point("after_o_end");
            END.with(|e| *e.borrow_mut() = Some(st));
        }
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    pub use gpu_impl::{begin, commit_boundary, o_end};

    /// Without a GPU build there is no proof-end: the sink stays and the
    /// caller refuses by name.
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    pub fn o_end(_: &mut Transcript) {}

    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    pub fn commit_boundary(_: SlotData) -> Result<(), String> {
        Err("statement version 4 needs a build with cuda_kernels".into())
    }

}

/// 11.4 (c2), private profile: the port's committed row-scale and logit-row columns and their
/// multiplicities as oracle-6 slots (staged from the forward, before BR14), and the joined
/// openings as linear claims built by the shared (c2) builder from the prover's own `(z*, y)`.
pub mod c2 {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    use zkml_reduction::fasr_next::field::canon;

    fn slot(lay: &EndLayout, name: &str) -> Result<(u64, u32), String> {
        lay.slot(name, ORACLE_BOUNDARY).map(|s| (s.offset, s.log_size)).ok_or_else(|| format!("(c2): no oracle-6 slot {name}"))
    }

    /// Port slot of row-scale vector `v` (`v = 2 l` attention norm, `2 l + 1` MLP norm, `2 L` final).
    pub fn rowscale_port_slot(v: usize, layers: usize) -> usize {
        if v == 2 * layers { 0 } else { v + 1 }
    }

    /// The `2 L + 1` mantissa vectors of the port message (`msg[p 2^ns + i]`) into `rowscale_vec_v`.
    pub fn rowscale_slots(lay: &EndLayout, msg: &[B], ns: usize) -> Result<Vec<(u64, Vec<B>)>, String> {
        let l = lay.layers as usize;
        (0..2 * l + 1)
            .map(|v| {
                let (off, log) = slot(lay, &format!("rowscale_vec_{v}"))?;
                if log as usize != ns {
                    return Err(format!("(c2): rowscale_vec_{v} holds 2^{log} rows, the port 2^{ns}"));
                }
                let p = rowscale_port_slot(v, l) << ns;
                let cells = msg.get(p..p + (1 << ns)).ok_or("(c2): row-scale message shorter than its slots")?;
                Ok((off, cells.to_vec()))
            })
            .collect()
    }

    /// Port slot of logit column `k` (`k = 0` mantissas, `k = 1 .. 4` limbs `k - 1`).
    pub fn logit_port_slot(k: usize) -> usize {
        if k == 0 { 0 } else { 3 + k }
    }

    /// The 5 live logit columns (row `i = 0`; `R = 1`) into `logit_col_k`; rows `i >= 1` must be 0.
    pub fn logit_slots(lay: &EndLayout, msg: &[B], n_v: usize, n_r: usize) -> Result<Vec<(u64, Vec<B>)>, String> {
        (0..5)
            .map(|k| {
                let (off, log) = slot(lay, &format!("logit_col_{k}"))?;
                if log as usize != n_v {
                    return Err(format!("(c2): logit_col_{k} holds 2^{log} cells, the port row 2^{n_v}"));
                }
                let p = logit_port_slot(k) << (n_v + n_r);
                let all = msg.get(p..p + (1 << (n_v + n_r))).ok_or("(c2): logit message shorter than its slots")?;
                if all[1 << n_v..].iter().any(|x| canon(*x) != 0) {
                    return Err("(c2): a logit row other than i = 0 is nonzero (R = 1 only at statement version 4)".into());
                }
                Ok((off, all[..1 << n_v].to_vec()))
            })
            .collect()
    }

    /// Refusal of [`mult_slot`]: a looked-up value is past its table (the text holds no value).
    pub const NAME_MULT_SLOT_RANGE: &str = "(c2): a lookup value is outside its slot table";

    /// Raw canonical `u64` values placed directly into oracle-6 slot `name` (length must equal `2^log`).
    pub fn raw_slot(lay: &EndLayout, name: &str, vals: &[u64]) -> Result<(u64, Vec<B>), String> {
        let (off, log) = slot(lay, name)?;
        let want = 1usize << log;
        if vals.len() != want {
            return Err(format!("(c2): slot {name} holds 2^{log} ({want}) cells, got {}", vals.len()));
        }
        Ok((off, vals.iter().copied().map(B::from).collect()))
    }

    /// Data-oblivious, scrubbed multiplicities of secret integer values `vals` over `{0 .. 2^log - 1}`
    /// into oracle-6 slot `name` (`S4-17e`): zero secret-indexed host table accesses and `SecretVec`
    /// scrubbing on return, error, and unwind.
    pub fn mult_slot_secret(
        lay: &EndLayout,
        name: &str,
        vals: &[u64],
    ) -> Result<(u64, zkml_reduction::wipe::SecretVec<B>), String> {
        use zkml_reduction::wipe::SecretVec;

        let (off, log) = slot(lay, name)?;
        let counts = crate::resident::model::sound::oblivious_histogram_u64(vals, log, || {
            format!("{NAME_MULT_SLOT_RANGE}: {name} (2^{log})")
        })?;
        let mut out = SecretVec::with_capacity(counts.len());
        for &c in counts.iter() {
            out.push(B::from(c));
        }
        drop(counts);
        Ok((off, out))
    }

    /// Multiplicities of the integer values `vals` over the table `{0 .. 2^log - 1}` into slot `name`.
    /// Delegates to [`mult_slot_secret`] so no caller can hit a secret-indexed host table (`S4-17e`).
    pub fn mult_slot(lay: &EndLayout, name: &str, vals: impl Iterator<Item = u64>) -> Result<(u64, Vec<B>), String> {
        let vals_sec = zkml_reduction::wipe::SecretVec::new(vals.collect::<Vec<u64>>());
        let (off, out) = mult_slot_secret(lay, name, &vals_sec)?;
        drop(vals_sec);
        Ok((off, out.into_inner()))
    }

    /// Row-scale range-table index `(u - 1) / 2` of each committed mantissa (ones filler included).
    pub fn rowscale_range_vals(msg: &[B]) -> impl Iterator<Item = u64> + '_ {
        msg.iter().map(|u| (canon(*u) - 1) / 2)
    }

    use zkml_reduction::fasr_next::c2p_verify::{gf, verify as cvv};

    /// The prover's GF(p^3) element in the (c2) builder's field type (same bytes).
    pub fn to_gf(x: E) -> gf::E {
        use zkml_reduction::fasr_next::field::ChallengeField;
        let mut b = [0u8; 24];
        x.write_le(&mut b);
        gf::E::from_bytes(&b).expect("a canonical GF(p^3) element")
    }

    pub fn from_gf(x: &gf::E) -> E {
        use zkml_reduction::fasr_next::field::ChallengeField;
        E::read_le(&(*x).to_bytes()).expect("a canonical GF(p^3) element")
    }

    /// An MSC closing claim in the T2 claim type (same terms, same bytes).
    pub fn msc_to_cv(c: &zkml_reduction::fasr_next::msc::LinClaim<zkml_reduction::goldilocks::Ext>) -> cvv::LinClaim {
        let e = |x: &zkml_reduction::goldilocks::Ext| to_gf(route_e(*x));
        cvv::LinClaim {
            terms: c
                .terms
                .iter()
                .map(|t| cvv::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point: t.point.iter().map(e).collect(), coef: e(&t.coef) })
                .collect(),
            value: e(&c.value),
        }
    }

    #[cfg(feature = "field_k3")]
    fn route_e(x: zkml_reduction::goldilocks::Ext) -> E {
        x
    }
    #[cfg(not(feature = "field_k3"))]
    fn route_e(_: zkml_reduction::goldilocks::Ext) -> E {
        unreachable!("statement version 4 needs a field_k3 build")
    }

    #[cfg(feature = "field_k3")]
    fn route_ext(x: E) -> zkml_reduction::goldilocks::Ext {
        x
    }
    #[cfg(not(feature = "field_k3"))]
    fn route_ext(_: E) -> zkml_reduction::goldilocks::Ext {
        unreachable!("statement version 4 needs a field_k3 build")
    }

    /// The row-scale joined opening as 1 linear claim (rule 1 (a)): value `y - c0`.
    pub fn rowscale_joined(lay: &EndLayout, z: &[E], y: E) -> Result<(), String> {
        let zg: Vec<gf::E> = z.iter().map(|x| to_gf(*x)).collect();
        let mut c = zkml_reduction::fasr_next::c2p_verify::v4::rowscale_claim((1, lay.seq, lay.layers), &zg, to_gf(y))
            .map_err(|e| format!("(c2) row scales: {e:?}"))?;
        head_term(&mut c, crate::skel::msc_route::HEAD_SITE_ROWSCALE, y)?;
        route::lin_claim(c);
        Ok(())
    }

    /// Z2-B (E-32 form A): at a masked head unit the joined claim carries the masked final `y` and
    /// gets the scalar-group term of the unit's closing (see `V4Verifier::head_final`). Other sites
    /// and bytes: the claim as is.
    fn head_term(c: &mut cvv::LinClaim, site: &str, y: E) -> Result<(), String> {
        let Some(t) = crate::skel::msc_route::head_final_term(site, route_ext(y))? else { return Ok(()) };
        c.terms.push(cvv::LinTerm {
            oracle: t.oracle,
            offset: t.offset,
            log_size: t.log_size,
            point: t.point.iter().map(|x| to_gf(route_e(*x))).collect(),
            coef: to_gf(route_e(t.coef)),
        });
        Ok(())
    }

    /// The logit-row joined opening as 1 linear claim (rule 1 (b)): value `y`.
    pub fn logit_joined(lay: &EndLayout, z: &[E], y: E) -> Result<(), String> {
        let zg: Vec<gf::E> = z.iter().map(|x| to_gf(*x)).collect();
        let mut c = zkml_reduction::fasr_next::c2p_verify::v4::logit_claim((1, lay.seq, lay.layers), &zg, to_gf(y))
            .map_err(|e| format!("(c2) logit row: {e:?}"))?;
        head_term(&mut c, crate::skel::msc_route::HEAD_SITE_LOGIT, y)?;
        route::lin_claim(c);
        Ok(())
    }

    /// A port joined opening (`rowscale` or `logit`) as its linear claim, on this proof's layout.
    pub fn joined(which: &str, point: &[zkml_reduction::goldilocks::Ext], value: zkml_reduction::goldilocks::Ext) -> Result<(), String> {
        let lay = end::layout().ok_or("(c2): no proof-end layout")?;
        let z: Vec<E> = point.iter().map(|x| route_e(*x)).collect();
        match which {
            "rowscale" => rowscale_joined(&lay, &z, route_e(value)),
            "logit" => logit_joined(&lay, &z, route_e(value)),
            _ => Err(format!("(c2): no joined opening {which}")),
        }
    }

    /// Push live C1b head O_end linear claims (parts 3+12 and 4) into the proof-end route.
    pub fn push_head_live_lin(claims: &[zkml_reduction::fasr_next::msc::LinClaim<zkml_reduction::goldilocks::Ext>]) {
        for c in claims {
            route::lin_claim(msc_to_cv(c));
        }
    }
}

/// Host-staged `mlp.h` cast DS at statement version 4 (spec 11.3 (e)): the
/// witness of D1's reference, refused by name before any commitment, and the
/// full DS (cast `delta_t` terms and the 11 B1 terms under 1 lambda).
pub mod mlph_v4 {
    use zkml_reduction::cast_exact_ref::b1::{self, B1Wit, Ext, DsFail, N_TERMS};
    use zkml_reduction::cast_exact_ref::mlph::{self, CastCols, FullProof, FullPub};
    use zkml_reduction::cast_exact_ref::CastSpec;
    use zkml_reduction::fasr_next::field::lift_centred;
    use zkml_reduction::goldilocks::Goldilocks as B;

    /// `w = h 2^h_an` as signed integers of the cells (`h` base elements).
    pub fn w_ints(h: &[B], h_an: u32) -> Vec<i128> {
        h.iter().map(|&x| lift_centred(x * B::from(1u64 << h_an))).collect()
    }

    /// The B1 witness and the cast columns; `Err` is the refusal name.
    pub fn stage(spec: CastSpec, n_c: usize, w: &[i128]) -> Result<(B1Wit, CastCols), &'static str> {
        let wit = b1::build(spec, n_c, w).map_err(|e| e.name())?;
        let cc = mlph::cast_cols(spec, &wit);
        Ok((wit, cc))
    }

    /// The statement of the DS from the challenges the caller squeezed after
    /// `zeta` (`cast/batch` x 2k for `delta`).
    pub fn full_pub<E: Ext>(wit: &B1Wit, cc: &CastCols, zeta: Vec<E>, delta: Vec<E>) -> FullPub<E> {
        let c = &wit.cols;
        let lam_t = mlph::honest_lambda_t(cc, &zeta);
        let b1 = b1::B1Pub { n_c: c.n_c, n_b: c.n_b, zeta, f: c.f, f_lo: c.f_lo };
        FullPub { b1, k: cc.k, delta, lam_t }
    }

    /// The DS prover; `ch` absorbs each `[s(0), s(2), s(3)]` and squeezes.
    pub fn prove<E: Ext>(
        p: &FullPub<E>,
        wit: &B1Wit,
        cc: &CastCols,
        lam: &[E; N_TERMS],
        ch: &mut dyn FnMut(&[E; 3]) -> E,
    ) -> FullProof<E> {
        mlph::ds_prove_full(p, &wit.cols, cc, lam, None, ch)
    }

    pub fn verify<E: Ext>(p: &FullPub<E>, lam: &[E; N_TERMS], pr: &FullProof<E>) -> Result<(), DsFail> {
        let sent: Vec<[E; 3]> = (0..pr.evals.len()).map(|j| pr.sent(j)).collect();
        mlph::ds_verify_full(p, lam, &sent, &pr.rho, &pr.finals)
    }
}
