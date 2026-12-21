//! Auditor side of statement version 4 (spec v1.4.4 11.1, 11.4): the registered
//! proof-end layout `PE(1, S, L)`, the mode rule, and the pins `MR14` and
//! `BR14` an expectation file holds.
//!
//! Mode 0 (open profile): both oracles are unsalted with no pads, so each root
//! is a function of the cells; the auditor commits them with the CPU reference
//! (`c2p::pcs::commit`, settled `Params`, layer `END_LAYER`). Mode 7 (private):
//! the roots are the prover's own; the pins are 32 zero bytes and the fields.
//! Slot contents follow the port's committed vectors in the port's MLE index
//! order (11.4 (b), (c)) [I: RPCS owes the per-slot KAT].
//!
//! No `skel` or GPU item is used: the producer must be a plain build.

use crate::goldilocks::Goldilocks as B;
use crate::toy_model::ToyModel;
use zkml_reduction::fasr_next::c2p::params::Params;
use zkml_reduction::fasr_next::c2p::pcs::{commit, CommitCfg, Shape, END_LAYER};
use zkml_verifier::expectation::V4Pins;
use zkml_verifier::sound_inference::HidingPolicy;
use zkml_verifier::statement_v14::{
    policy_byte_refusal, Refusal14, RootKind, RootRecord, MODE_7, MODE_OPEN,
};

const ORACLE_MODEL: u32 = 5;
const ORACLE_BOUNDARY: u32 = 6;
/// Pad coefficients per row of a mode-7 commitment (10.21); sizes the shapes.
const PADS_OPEN: u64 = 512;
const X0_ROW_LOG: u32 = 11;

/// 1 slot: cells `[offset, offset + 2^log_size)` of oracle 5 or 6.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot14 {
    pub oracle: u32,
    pub name: String,
    pub offset: u64,
    pub log_size: u32,
}

/// A registered proof-end layout (11.4 (a), (c), (l)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout14 {
    pub slots: Vec<Slot14>,
    /// `(log_n, log_m)` of oracle 5 and of oracle 6.
    pub model: (u32, u32),
    pub boundary: (u32, u32),
}

fn ceil_log2(n: u64) -> u32 {
    64 - n.saturating_sub(1).leading_zeros()
}

impl Layout14 {
    /// Only the layouts of the verifier's list (`c2p_verify::pe_shapes`).
    pub fn registered(batch: u32, seq: u32, layers: u32) -> Result<Layout14, String> {
        Self::registered_at(batch, seq, layers, 0xF4)
    }

    pub fn registered_at(batch: u32, seq: u32, layers: u32, stmt: u8) -> Result<Layout14, String> {
        if zkml_reduction::fasr_next::c2p_verify::pe_shapes((batch, seq, layers)).is_none() {
            return Err(format!("proof-end layout PE({batch}, {seq}, {layers}) is not registered"));
        }
        let mut slots = Vec::new();
        let mut put = |oracle: u32, name: String, offset: u64, log_size: u32| {
            slots.push(Slot14 { oracle, name, offset, log_size });
        };
        let l = layers as u64;
        put(ORACLE_MODEL, "embedding".into(), 0, 28);
        put(ORACLE_MODEL, "unembedding".into(), 1 << 28, 28);
        let g0 = 1u64 << 29;
        for i in 0..l {
            for (j, n) in ["gate", "up", "down"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), g0 + (3 * i + j as u64) * (1 << 24), 24);
            }
        }
        let q0 = g0 + 3 * l * (1 << 24);
        for i in 0..l {
            for (j, n) in ["wq", "wo"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), q0 + (2 * i + j as u64) * (1 << 22), 22);
            }
        }
        let k0 = q0 + 2 * l * (1 << 22);
        for i in 0..l {
            for (j, n) in ["wk", "wv"].iter().enumerate() {
                put(ORACLE_MODEL, format!("{n}_{i}"), k0 + (2 * i + j as u64) * (1 << 20), 20);
            }
        }
        // Boundary: decreasing size; ties keep the listed order (stable sort).
        let slog = ceil_log2(seq as u64);
        let mut b: Vec<(String, u32)> =
            vec![("x0".into(), slog + X0_ROW_LOG), ("rowscale_mult".into(), 19), ("msc".into(), 18)];
        b.extend((0..5).map(|j| (format!("logit_col_{j}"), 17)));
        b.push(("logit_limb_mult".into(), 15));
        b.extend((0..2 * l + 1).map(|r| (format!("rowscale_vec_{r}"), slog)));
        b.sort_by_key(|s| std::cmp::Reverse(s.1));
        let mut at = 0u64;
        let mut boundary_slots = Vec::with_capacity(b.len());
        for (n, ls) in b {
            boundary_slots.push((n, at, ls));
            at += 1 << ls;
        }
        if zkml_verifier::fasr_next::is_v6_exact(stmt) {
            let (off, log) = zkml_reduction::fasr_next::c2p::oend::rowscale_mult_for(stmt, at);
            for s in boundary_slots.iter_mut().filter(|s| s.0 == "rowscale_mult") {
                s.1 = off;
                s.2 = log;
            }
        } else if zkml_verifier::fasr_next::is_v7zk(stmt) {
            boundary_slots.retain(|s| s.0 != "rowscale_mult");
            let n_w = zkml_reduction::fasr_next::c2p::oend::rowscale_n_w_for_pe(seq, layers);
            let mut cc22_end = at;
            for (name, off, log) in zkml_reduction::fasr_next::c2p::oend::rowscale_v7_slots_for(at, n_w) {
                cc22_end = cc22_end.max(off + (1u64 << log));
                boundary_slots.push((name.into(), off, log));
            }
            for (name, off, log) in zkml_reduction::fasr_next::c2p::oend::x0_v7_slots_for(cc22_end, slog) {
                boundary_slots.push((name, off, log));
            }
        }
        for (n, off, ls) in boundary_slots {
            put(ORACLE_BOUNDARY, n, off, ls);
        }
        let cells = |o: u32| {
            slots.iter().filter(|s| s.oracle == o).map(|s| s.offset + (1 << s.log_size)).max().unwrap_or(0)
        };
        let mut lm = 6u32;
        let mut ln = ceil_log2(cells(ORACLE_MODEL) + (PADS_OPEN << lm));
        if ln - 25 > lm {
            lm = ln - 25;
            ln = ceil_log2(cells(ORACLE_MODEL) + (PADS_OPEN << lm));
        }
        let boundary = (ceil_log2(cells(ORACLE_BOUNDARY) + (PADS_OPEN << 3)), 3);
        Ok(Layout14 { slots, model: (ln, lm), boundary })
    }

    pub fn slot(&self, oracle: u32, name: &str) -> Option<&Slot14> {
        self.slots.iter().find(|s| s.oracle == oracle && s.name == name)
    }

    /// Cells of oracle 5 or 6 in slots (the extent of the last slot).
    pub fn cells(&self, oracle: u32) -> u64 {
        self.slots.iter().filter(|s| s.oracle == oracle).map(|s| s.offset + (1 << s.log_size)).max().unwrap_or(0)
    }

    pub fn shape(&self, oracle: u32) -> (u32, u32) {
        if oracle == ORACLE_MODEL { self.model } else { self.boundary }
    }
}

/// The C2' mode of every opening from the hiding-policy byte: 0 for 0x00, 7 for
/// 0x07, else the named refusal (erratum 9).
pub fn mode_of_policy(h: HidingPolicy) -> Result<u8, Refusal14> {
    if let Some(r) = policy_byte_refusal(zkml_verifier::statement_v14::STMT_V14, h) {
        return Err(r);
    }
    Ok(if h.0 == 0x07 { MODE_7 } else { MODE_OPEN })
}

fn to_u64(b: B) -> u64 {
    use ark_ff::PrimeField;
    b.into_bigint().0[0]
}

/// Write `data` into the slot `name` of `cells` (a canonical-cell array of the
/// oracle); `data` shorter than the slot leaves zeros after it.
fn fill(cells: &mut [u64], lay: &Layout14, oracle: u32, name: &str, data: &[B]) -> Result<(), String> {
    let s = lay.slot(oracle, name).ok_or_else(|| format!("no slot {name} in oracle {oracle}"))?;
    if data.len() as u64 > 1 << s.log_size {
        return Err(format!("slot {name}: {} cells, the slot holds 2^{}", data.len(), s.log_size));
    }
    for (d, c) in data.iter().zip(&mut cells[s.offset as usize..]) {
        *c = to_u64(*d);
    }
    Ok(())
}

/// Fused head matrix: heads concatenated in the low-to-high order, head index
/// in the high variables (as the port commits it).
fn fused(cells: &mut [u64], lay: &Layout14, name: &str, heads: &[Vec<B>]) -> Result<(), String> {
    let s = lay.slot(ORACLE_MODEL, name).ok_or_else(|| format!("no slot {name}"))?;
    let hv = heads.len().next_power_of_two().trailing_zeros();
    let per = heads.first().map_or(0, Vec::len);
    if heads.iter().any(|h| h.len() != per) || !per.is_power_of_two() || per.trailing_zeros() + hv != s.log_size {
        return Err(format!("slot {name}: the fused head matrix is not 2^{} cells", s.log_size));
    }
    for (h, e) in heads.iter().enumerate() {
        fill_at(cells, s.offset + (h * per) as u64, e);
    }
    Ok(())
}

fn fill_at(cells: &mut [u64], at: u64, data: &[B]) {
    for (d, c) in data.iter().zip(&mut cells[at as usize..]) {
        *c = to_u64(*d);
    }
}

/// The cells of oracle 5 (the model) from the auditor's own weights.
pub fn model_cells(lay: &Layout14, m: &ToyModel) -> Result<Vec<u64>, String> {
    let mut cells = vec![0u64; 1usize << lay.model.0];
    fill(&mut cells, lay, ORACLE_MODEL, "embedding", &m.w_embed)?;
    fill(&mut cells, lay, ORACLE_MODEL, "unembedding", &m.w_unemb)?;
    let fw = m.field_weights();
    if fw.len() as u64 * 7 + 2 != lay.slots.iter().filter(|s| s.oracle == ORACLE_MODEL).count() as u64 {
        return Err(format!("{} layers do not fit the layout", fw.len()));
    }
    for (i, lw) in fw.iter().enumerate() {
        fill(&mut cells, lay, ORACLE_MODEL, &format!("gate_{i}"), &lw.gate)?;
        fill(&mut cells, lay, ORACLE_MODEL, &format!("up_{i}"), &lw.up)?;
        fill(&mut cells, lay, ORACLE_MODEL, &format!("down_{i}"), &lw.down)?;
        fused(&mut cells, lay, &format!("wq_{i}"), &lw.wq)?;
        fused(&mut cells, lay, &format!("wo_{i}"), &lw.wo)?;
        fused(&mut cells, lay, &format!("wk_{i}"), &lw.wk)?;
        fused(&mut cells, lay, &format!("wv_{i}"), &lw.wv)?;
    }
    Ok(cells)
}

/// The cells of oracle 6 in the open profile: `x0` only, the rest 0 (11.4 (c)).
pub fn boundary_cells_open(lay: &Layout14, x0: &[B]) -> Result<Vec<u64>, String> {
    let mut cells = vec![0u64; 1usize << lay.boundary.0];
    fill(&mut cells, lay, ORACLE_BOUNDARY, "x0", x0)?;
    Ok(cells)
}

/// The mode-0 root of oracle 5 or 6: C2' commit, unsalted, no pads. Root is
/// independent of any seed.
pub fn mode0_root(oracle: u32, shape: (u32, u32), cells: &[u64]) -> Result<[u8; 32], String> {
    let cfg = CommitCfg { layer: END_LAYER, oracle, salted: false, zk: false, zk_e: false };
    let c = commit(cells, Shape { log_n: shape.0, log_m: shape.1 }, cfg, &[0u8; 32], &Params::SETTLED)
        .map_err(|e| format!("commit oracle {oracle}: {e:?}"))?;
    Ok(c.root())
}

/// Mode 7 only at the layouts H1-ZK-E covers (the verifier's rule).
pub fn mode7_layout_check(batch: u32, seq: u32, layers: u32) -> Result<(), String> {
    use zkml_reduction::fasr_next::c2p_verify::{pe_mode7_ok, NAME_PE_MODE7};
    if pe_mode7_ok((batch, seq, layers)) {
        return Ok(());
    }
    Err(format!("{NAME_PE_MODE7}: PE({batch}, {seq}, {layers})"))
}

/// The version-4 pins at statement byte `stmt`. `mode` 7 needs no cells (zero roots); mode 0
/// commits the 2 oracles from `m` (the model) and `m.x0`.
pub fn pins(m: &ToyModel, batch: u32, mode: u8, stmt: u8) -> Result<V4Pins, String> {
    let d = m.dims;
    let (seq, layers) = (d.s() as u32, d.n_layers as u32);
    let lay = Layout14::registered_at(batch, seq, layers, stmt)?;
    if mode == MODE_7 {
        mode7_layout_check(batch, seq, layers)?;
    }
    let rec = |kind: RootKind, root: [u8; 32], (log_n, log_m): (u32, u32)| RootRecord { kind, root, log_n, log_m, mode };
    let (mr, br) = if mode == MODE_7 {
        ([0u8; 32], [0u8; 32])
    } else {
        let mc = model_cells(&lay, m)?;
        let mr = mode0_root(ORACLE_MODEL, lay.model, &mc)?;
        drop(mc);
        let bc = boundary_cells_open(&lay, &m.x0)?;
        (mr, mode0_root(ORACLE_BOUNDARY, lay.boundary, &bc)?)
    };
    Ok(V4Pins {
        mode,
        shape: (batch, seq, layers),
        model: rec(RootKind::Model, mr, lay.model),
        boundary: rec(RootKind::Boundary, br, lay.boundary),
    })
}
