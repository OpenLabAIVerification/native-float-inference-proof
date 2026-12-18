//! Statement version 4 (spec v1.4.3 11.4, 11.5, 11.6 (b), 11.7 (d)): the
//! proof-end opening `O_end` over the model (oracle 5) and boundary (oracle
//! 6) commitments with its mask (oracle 7), the linear claim, and deferred
//! layer openings (a prefix per layer, 1 group end per `n_g` layers).
//!
//! Versions 2 and 3 do not reach this module: [`super::verify::verify`]
//! keeps their bytes and verdicts.

use super::gf::{self, E};
use super::verify::{
    base_domain, base_srcs, batch_of, canonical, canonical_lin, challenge, check_field_regime, check_header,
    check_settled, end_base_domain, end_tail_domain, is_hiding, live, mask_index, mask_log_m, prefix_events,
    records, refuse, reg_base_domain, rounds_t7_t11, row_count, rule, schedule, schedule_end, schedule_reg, sizes, t2_sections,
    tags::*, RegOpen,
    tail_domain, with_mask_claims, BaseSrc, Claim, Commitment, Layout, LinClaim, LinTerm, Params, Reader,
    Refusal, Regime, Rule, Schedule, Shape, Site, Statement, END_LAYER_FIELD, FIELD_GF3, MODE_H1, MODE_H1K3E, MODE_OPEN,
    MODE_SALTED,
    ORACLE_BOUNDARY, ORACLE_END_MASK, ORACLE_MASK, ORACLE_MODEL, SETTLED,
};
use crate::fasr_next::fs::FsChain;

/// Largest layer count: `C2P_MAIN(l)` has 8 layer bits (11.1).
pub const MAX_LAYERS: u32 = 256;

/// Sequence lengths of the registered proof-end layouts `PE(1, S, L)` and
/// their layer counts (11.4 (l)): `S = 4096` is the settled shape (every `L`
/// in 1 to 16); `S = 128` holds the test shapes.
const PE_SEQ_LAYERS: [(u32, &[u32]); 2] = [
    (4096, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]),
    (128, &[1, 2, 3, 4, 16]),
];

fn ceil_log2(n: u64) -> u32 {
    64 - n.saturating_sub(1).leading_zeros()
}

/// Model and boundary `(log_n, log_m)` of `PE(B, S, L)` by the rule of 11.4
/// (l) from the cell census of 11.4 (b), (c); `None` if not registered.
pub fn pe_shapes((b, s, l): (u32, u32, u32)) -> Option<((u32, u32), (u32, u32))> {
    if b != 1 || !PE_SEQ_LAYERS.iter().any(|&(q, ls)| q == s && ls.contains(&l)) {
        return None;
    }
    let (l, slog) = (l as u64, ceil_log2(s as u64));
    let model = (1u64 << 29) + l * (3 * (1 << 24) + 2 * (1 << 22) + 2 * (1 << 20));
    let boundary = (1u64 << (slog + 11)) + (1 << 19) + (1 << 18) + 5 * (1 << 17) + (1 << 15) + (2 * l + 1) * (1 << slog);
    let (mut lm, mut ln) = (6u32, ceil_log2(model + (512 << 6)));
    if ln.saturating_sub(25) > lm {
        lm = ln - 25;
        ln = ceil_log2(model + (512 << lm));
    }
    Some(((ln, lm), (ceil_log2(boundary + (512 << 3)), 3)))
}

pub fn pe_shapes_at(shape: (u32, u32, u32), stmt: u8) -> Option<((u32, u32), (u32, u32))> {
    let (model, boundary) = pe_shapes(shape)?;
    let (_, s, l) = shape;
    let (l64, slog) = (l as u64, ceil_log2(s as u64));
    let legacy = (1u64 << (slog + 11)) + (1 << 19) + (1 << 18) + 5 * (1 << 17) + (1 << 15) + (2 * l64 + 1) * (1 << slog);
    if zkml_verifier::fasr_next::is_v6_exact(stmt) {
        let (rm_off, rm_log) = crate::fasr_next::c2p::oend::rowscale_mult_for(stmt, legacy);
        let cells = legacy.max(rm_off + (1u64 << rm_log));
        return Some((model, (ceil_log2(cells + (512 << 3)), 3)));
    }
    if zkml_verifier::fasr_next::is_v7zk(stmt) {
        let n_w = crate::fasr_next::c2p::oend::rowscale_n_w_for_pe(s, l);
        let cc22_end = crate::fasr_next::c2p::oend::rowscale_v7_slots_for(legacy, n_w)
            .into_iter()
            .map(|(_, off, ls)| off + (1u64 << ls))
            .max()
            .unwrap_or(legacy)
            .max(legacy);
        let x0_end = crate::fasr_next::c2p::oend::x0_v7_slots_for(cc22_end, slog)
            .into_iter()
            .map(|(_, off, ls)| off + (1u64 << ls))
            .max()
            .unwrap_or(cc22_end);
        let cells = cc22_end.max(x0_end);
        return Some((model, (ceil_log2(cells + (2_048 << 3)), 3)));
    }
    Some((model, boundary))
}

/// Refusal name of mode 7 at a layout H1-ZK-E does not cover.
pub const NAME_PE_MODE7: &str = "mode 7 at a proof-end layout without a hiding lemma";

/// May a mode-7 run use this layout? The 3 first layouts only (11.4 (i),
/// (l)); prover, auditor and verifier refuse the others alike.
pub fn pe_mode7_ok(shape: (u32, u32, u32)) -> bool {
    matches!(shape, (1, 128, 1) | (1, 128, 16) | (1, 4096, 16))
}

/// The registered proof-end layouts (11.4 (l)): `((B, S, L), model
/// (log_n, log_m), boundary (log_n, log_m))`.
pub fn pe_registered() -> Vec<((u32, u32, u32), (u32, u32), (u32, u32))> {
    let mut v = Vec::new();
    for (s, ls) in PE_SEQ_LAYERS {
        for &l in ls {
            let sh = (1, s, l);
            let (m, b) = pe_shapes(sh).expect("registered");
            v.push((sh, m, b));
        }
    }
    v
}

impl Statement {
    /// `O_end` at the registered layout `PE(1, 4096, 16)` (11.4 (a)): model
    /// `(31, 6)` oracle 5, boundary `(24, 3)` oracle 6, layer field
    /// `0x00010000`; mode 7 adds the mask `(ell_max + 1, 1)` = `(26, 1)`
    /// as oracle 7.
    pub fn proof_end(mode: u8) -> Statement {
        Statement::proof_end_at((31, 6), (24, 3), mode)
    }

    /// `O_end` with the model and boundary shapes of a layout of
    /// [`pe_registered`]; the mask is `(ell_max + 1, 1)` in mode 7.
    pub fn proof_end_at(model: (u32, u32), boundary: (u32, u32), mode: u8) -> Statement {
        let sh = |log_n, log_m, oracle| Shape { log_n, log_m, oracle };
        let mut shapes = vec![sh(model.0, model.1, ORACLE_MODEL), sh(boundary.0, boundary.1, ORACLE_BOUNDARY)];
        if is_hiding(mode) {
            let ell_max = shapes.iter().map(|s| s.log_n - s.log_m).max().expect("2 shapes");
            let lm = mask_log_m(mode);
            shapes.push(sh(ell_max + lm, lm, ORACLE_END_MASK));
        }
        Statement { field_id: FIELD_GF3, regime: Regime::Unique, params: SETTLED, layer: END_LAYER_FIELD, mode, shapes }
    }
}

/// A registered private end statement and the `rv` of its `MR14` record (P2-3).
/// `rv` is part of the model leaf `tree_domain` (`0xC2000005 | rv << 8`), so a
/// registered root only equals a tree built at that `rv`. It is returned beside
/// the statement, never dropped: [`check_registered_model_leaf`] is the R3-8
/// check that the leaf domain of the proof's model tree is the one of `rv`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisteredEnd {
    pub est: EndStatement,
    pub rv: u8,
}

impl RegisteredEnd {
    /// The `tree_domain` of every leaf of the registered model tree.
    pub fn model_leaf_domain(&self) -> u32 {
        0xC200_0005 | (u32::from(self.rv) << 8)
    }
}

/// **R3-8 (P2-3).** The leaf `tree_domain` that a proof's model tree was hashed
/// under must be the one of the registered `rv`. Another `rv` makes another root
/// for the same weights, and the compare of [`check_end_roots`] alone would not
/// say why; this refuses by name before any root is read.
pub fn check_registered_model_leaf(reg: &RegisteredEnd, leaf_tree_domain: u32) -> Result<(), Refusal> {
    if leaf_tree_domain != reg.model_leaf_domain() {
        return refuse(Site::Statement, "root mismatch: model leaf domain differs from the registered rv");
    }
    Ok(())
}

/// The auditor's side of `O_end`: the shapes, the 2 roots that `MR14` and
/// `BR14` absorbed on `t` (mode 0: the model root is the auditor's own), and
/// whether a single claim on a weight slot is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndStatement {
    pub st: Statement,
    pub model_root: [u8; 32],
    pub boundary_root: [u8; 32],
    /// "weight claim in clear" (11.6 (b)): the statement's hiding policy has
    /// the WEIGHTS bit, so a single claim on oracle 5 is refused.
    pub weights_hidden: bool,
}

impl EndStatement {
    /// The open profile: mode 0, the auditor-held model root.
    pub fn open(model_root: [u8; 32], boundary_root: [u8; 32]) -> EndStatement {
        EndStatement { st: Statement::proof_end(MODE_OPEN), model_root, boundary_root, weights_hidden: false }
    }
    /// The private profile: mode 7, the prover's per-proof model root; the
    /// weight claims close as linear claims (D-1: MSC is in version 4).
    pub fn private(model_root: [u8; 32], boundary_root: [u8; 32]) -> EndStatement {
        EndStatement { st: Statement::proof_end(MODE_H1K3E), model_root, boundary_root, weights_hidden: true }
    }

    /// The private profile with the model root of a REGISTERED `MR14` record (the
    /// 53 B of E-16 (2), written only from an accepted registration, Z3A-1).
    /// The per-proof comparison of [`check_end_roots`] then runs against `R_R`:
    /// a proof under another model root is refused "root mismatch: model root
    /// differs from MR14". The model shape of `st` must equal the `(log_n, log_m)`
    /// of the record, and `rv` of its `tree_domain` must be in `[2, 255]`. `rv` is
    /// returned beside the statement (P2-3), for [`check_registered_model_leaf`].
    pub fn private_registered(st: Statement, mr14: &[u8; 53], boundary_root: [u8; 32]) -> Result<RegisteredEnd, Refusal> {
        const LOW: u32 = 0xC200_0005;
        let word = |i: usize| u32::from_le_bytes([mr14[i], mr14[i + 1], mr14[i + 2], mr14[i + 3]]);
        let domain = word(8);
        let (log_n, log_m) = (word(44), word(48));
        let ok = &mr14[..8] == b"FASRMR14"
            && domain & 0xFFFF_00FF == LOW
            && (domain >> 8) & 0xFF >= 2
            && mr14[52] == 7
            && mr14[12..44] != [0u8; 32];
        if !ok {
            return refuse(Site::Statement, "MR14 record malformed or not a registered mode-7 record");
        }
        if st.mode != MODE_H1K3E || !st.shapes.iter().any(|s| s.oracle == ORACLE_MODEL && (s.log_n, s.log_m) == (log_n, log_m)) {
            return refuse(Site::Statement, "root mismatch: model shape differs from MR14");
        }
        let mut model_root = [0u8; 32];
        model_root.copy_from_slice(&mr14[12..44]);
        let rv = ((domain >> 8) & 0xFF) as u8;
        Ok(RegisteredEnd { est: EndStatement { st, model_root, boundary_root, weights_hidden: true }, rv })
    }
}

/// Proof level: `O_end` runs at a registered layout in mode 0 or 7 only.
pub fn check_end(est: &EndStatement) -> Result<(), Refusal> {
    let m = est.st.mode;
    if m != MODE_OPEN && m != MODE_H1K3E {
        return refuse(Site::Statement, format!("mode {m} is not a proof-end mode (0 or 7)"));
    }
    if !pe_registered().iter().any(|&(_, mo, bo)| est.st == Statement::proof_end_at(mo, bo, m)) {
        return refuse(Site::Statement, "statement is not a registered proof-end layout (v1.4.4 11.4 (l))");
    }
    Ok(())
}

/// [`check_end`] at statement byte `stmt`: the registered list read through [`pe_shapes_at`] (the
/// `0xF6` hole slot moves the `S = 128` boundary to `(23, 3)`); only this byte's list, never a union.
pub fn check_end_at(est: &EndStatement, stmt: u8) -> Result<(), Refusal> {
    let m = est.st.mode;
    if m != MODE_OPEN && m != MODE_H1K3E {
        return refuse(Site::Statement, format!("mode {m} is not a proof-end mode (0 or 7)"));
    }
    let at = |&(sh, _, _): &((u32, u32, u32), (u32, u32), (u32, u32))| pe_shapes_at(sh, stmt);
    if !pe_registered().iter().filter_map(at).any(|(mo, bo)| est.st == Statement::proof_end_at(mo, bo, m)) {
        return refuse(Site::Statement, "statement is not a registered proof-end layout (v1.4.4 11.4 (l))");
    }
    Ok(())
}

/// The T1 roots of `O_end` against `MR14` and `BR14` (O-D1, O-D9).
fn check_end_roots(est: &EndStatement, cs: &[Commitment]) -> Result<(), Refusal> {
    for c in cs {
        if c.oracle == ORACLE_MODEL && c.root != est.model_root {
            return refuse(
                Site::Statement,
                if est.st.mode == MODE_OPEN {
                    "model root differs from the statement"
                } else {
                    "root mismatch: model root differs from MR14"
                },
            );
        }
        if c.oracle == ORACLE_BOUNDARY && c.root != est.boundary_root {
            return refuse(Site::Statement, "root mismatch: boundary root differs from BR14");
        }
    }
    Ok(())
}

/// Verify `O_end` (11.4 (f), 11.6 (b)) against the auditor's statement,
/// which must be [`check_end`]'s. `singles`: the single claims per
/// commitment (empty for the mask); `lin`: the linear claims. Both are the
/// verifier's own list `Lambda` (11.4 (g)). On a `Statement` or `Input`
/// refusal, or a `Shape` refusal in wire items 0-6, `ch` is untouched.
pub fn verify_end<C: FsChain>(
    ch: &mut C,
    est: &EndStatement,
    p: &Params,
    cs: &[Commitment],
    singles: &[Vec<Claim>],
    lin: &[LinClaim],
    proof: &[u8],
) -> Result<(), Refusal> {
    check_end(est)?;
    run_end(ch, est, p, cs, singles, lin, proof, None, None)
}

/// Refusal name of a registered `O_end` at a statement byte other than `0xF6`.
pub const NAME_REG_END_BYTE: &str = "registered O_end only at statement byte 0xF6";

pub fn end_base_domain_at(oracle: u32, rv: Option<u8>) -> u32 {
    match rv {
        Some(rv) if oracle == ORACLE_MODEL => reg_base_domain(oracle, rv),
        _ => end_base_domain(oracle),
    }
}

pub fn bind_registered_end(
    stmt_byte: u8,
    mr14: &[u8; 53],
    model: (u32, u32),
    boundary: (u32, u32),
    boundary_root: [u8; 32],
    proof_model_root: &[u8; 32],
    leaf_tree_domain: u32,
) -> Result<RegisteredEnd, Refusal> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt_byte) {
        return refuse(Site::Statement, NAME_REG_END_BYTE);
    }
    let reg = EndStatement::private_registered(Statement::proof_end_at(model, boundary, MODE_H1K3E), mr14, boundary_root)?;
    check_registered_model_leaf(&reg, leaf_tree_domain)?;
    if *proof_model_root != reg.est.model_root {
        return refuse(Site::Statement, "root mismatch: model root differs from MR14");
    }
    Ok(reg)
}

/// [`verify_end`] at the registered model: byte `0xF6` only, oracle 5 leaves at `rv`, the model
/// root of `cs` equal to `R_R` of the `MR14` the statement came from. The caller builds `reg`
/// with [`EndStatement::private_registered`] from the registration file it holds, never from
/// the proof. `wire_stmt_byte` is the statement byte of the proof header.
#[allow(clippy::too_many_arguments)]
pub fn verify_end_registered<C: FsChain>(
    wire_stmt_byte: u8,
    ch: &mut C,
    reg: &RegisteredEnd,
    p: &Params,
    cs: &[Commitment],
    singles: &[Vec<Claim>],
    lin: &[LinClaim],
    proof: &[u8],
) -> Result<(), Refusal> {
    if !zkml_verifier::fasr_next::is_v6zk(wire_stmt_byte) {
        return refuse(Site::Statement, NAME_REG_END_BYTE);
    }
    check_end_at(&reg.est, wire_stmt_byte)?;
    eprintln!("[S2-5] verify_end_registered: check_end PASS (record door)");
    run_end(ch, &reg.est, p, cs, singles, lin, proof, None, Some(reg.rv))
}

/// [`verify_end_registered`] for test shapes: `0xF6`, settled `Params`, `rv` leaf domain, and
/// `MR14` root binding stay enforced; the shapes may be test shapes. Not in a build of record.
#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub fn verify_end_registered_test<C: FsChain>(
    wire_stmt_byte: u8,
    ch: &mut C,
    reg: &RegisteredEnd,
    p: &Params,
    cs: &[Commitment],
    singles: &[Vec<Claim>],
    lin: &[LinClaim],
    proof: &[u8],
) -> Result<(), Refusal> {
    if !zkml_verifier::fasr_next::is_v6zk(wire_stmt_byte) {
        return refuse(Site::Statement, NAME_REG_END_BYTE);
    }
    if reg.est.st.params != SETTLED {
        return refuse(Site::Statement, format!("Params {:?} are not the settled point", reg.est.st.params));
    }
    if let Some((rec_m, rec_b)) = pe_shapes_at((1, 4096, 16), wire_stmt_byte) {
        let model = reg.est.st.shapes.iter().find(|s| s.oracle == ORACLE_MODEL).map(|s| (s.log_n, s.log_m));
        let boundary = reg.est.st.shapes.iter().find(|s| s.oracle == ORACLE_BOUNDARY).map(|s| (s.log_n, s.log_m));
        if model == Some(rec_m) || boundary == Some(rec_b) {
            check_end_at(&reg.est, wire_stmt_byte)?;
            eprintln!(
                "[S2-5] verify_end_registered_test: check_end PASS (model={model:?}, boundary={boundary:?})"
            );
        }
    }
    run_end(ch, &reg.est, p, cs, singles, lin, proof, None, Some(reg.rv))
}

/// [`verify_end`] for test shapes: the settled `Params`, GF(p^3) and
/// Unique stay required, the shapes may differ. Not in a build of record.
#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub fn verify_end_test<C: FsChain>(
    ch: &mut C,
    est: &EndStatement,
    p: &Params,
    cs: &[Commitment],
    singles: &[Vec<Claim>],
    lin: &[LinClaim],
    proof: &[u8],
) -> Result<(), Refusal> {
    if est.st.params != SETTLED {
        return refuse(Site::Statement, format!("Params {:?} are not the settled point", est.st.params));
    }
    run_end(ch, est, p, cs, singles, lin, proof, None, None)
}

/// [`verify_end`] with no statement door (KAT `Params`), recording the wire.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_end_rec<C: FsChain>(
    ch: &mut C,
    est: &EndStatement,
    p: &Params,
    cs: &[Commitment],
    singles: &[Vec<Claim>],
    lin: &[LinClaim],
    proof: &[u8],
    rec: Option<&mut Layout>,
) -> Result<(), Refusal> {
    run_end(ch, est, p, cs, singles, lin, proof, rec, None)
}

#[allow(clippy::too_many_arguments)]
/// Report only (feature `wire-classify`): the O_end wire item ranges of the last parse.
#[cfg(feature = "wire-classify")]
static OEND_ITEMS: std::sync::Mutex<Option<Vec<(&'static str, usize, usize)>>> = std::sync::Mutex::new(None);

/// The O_end wire item ranges `(item, start, end)` of the last `run_end` parse, then forgets them:
/// the 7 C2' items in wire order and `openings` (the rest). Feeds no check.
#[cfg(feature = "wire-classify")]
pub fn take_oend_items() -> Option<Vec<(&'static str, usize, usize)>> {
    OEND_ITEMS.lock().ok()?.take()
}

#[cfg(feature = "wire-classify")]
fn note_oend_items(lay: &Layout, items_end: usize) {
    let v = vec![
        ("zk_vals", 0, lay.sc_reduce),
        ("sc_reduce", lay.sc_reduce, lay.row_vals),
        ("row_vals", lay.row_vals, lay.tail_roots),
        ("tail_roots", lay.tail_roots, lay.ood_ans),
        ("ood_ans", lay.ood_ans, lay.final_msg),
        ("final_msg", lay.final_msg, lay.sc_tail),
        ("sc_tail", lay.sc_tail, items_end),
        ("openings", items_end, lay.len),
    ];
    if let Ok(mut g) = OEND_ITEMS.lock() {
        *g = Some(v);
    }
}

#[cfg(feature = "test-support")]
struct OEndTraceTap<'a, C: FsChain>(&'a mut C);

#[cfg(feature = "test-support")]
impl<C: FsChain> FsChain for OEndTraceTap<'_, C> {
    fn absorb(&mut self, tag: crate::fasr_next::fs::Tag, payload: &[u8]) {
        if tag == CLAIMS {
            crate::a14_trace::note(crate::a14_trace::Stream::C, crate::a14_trace::Kind::Absorb, b"oend/claims");
        }
        self.0.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: crate::fasr_next::fs::Tag, k: u32) -> Vec<crate::fasr_next::field::B> {
        if tag == GAMMA {
            crate::a14_trace::note(crate::a14_trace::Stream::C, crate::a14_trace::Kind::Squeeze, b"oend/gamma");
        }
        self.0.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: crate::fasr_next::fs::Tag, n: u64) -> u64 {
        self.0.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.0.digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.0.tx_state()
    }
}

fn run_end<C: FsChain>(
    ch: &mut C,
    est: &EndStatement,
    p: &Params,
    cs: &[Commitment],
    singles: &[Vec<Claim>],
    lin_in: &[LinClaim],
    proof: &[u8],
    rec: Option<&mut Layout>,
    rv: Option<u8>,
) -> Result<(), Refusal> {
    let st = &est.st;
    check_field_regime(st)?;
    let s = schedule_end(p, cs, singles, lin_in)?;
    if est.weights_hidden
        && cs.iter().zip(singles).any(|(c, l)| c.oracle == ORACLE_MODEL && !l.is_empty())
    {
        return refuse(Site::Input, "weight claim in clear");
    }
    check_header(st, p, cs)?;
    check_end_roots(est, cs)?;
    let h1 = is_hiding(cs[0].mode);

    let mut rd = Reader { b: proof, at: 0 };
    let mut lay = Layout { len: proof.len(), ..Layout::default() };
    let pw = rd.prefix_items(h1, s.ell_max as usize, row_count(cs), &mut lay)?;
    let tw = rd.tail_items(p, &s, &mut lay)?;
    #[cfg(feature = "wire-classify")]
    note_oend_items(&lay, rd.at);

    let claims = canonical(&with_mask_claims(cs, singles, pw.zk_vals(), ORACLE_END_MASK));
    let lin = canonical_lin(lin_in);
    let t2 = t2_sections(cs, &claims, h1, ORACLE_END_MASK, Some(&lin));
    let terms: Vec<(Vec<(usize, &LinTerm)>, E)> = lin
        .iter()
        .map(|c| {
            let ts = c.terms.iter().map(|t| (oracle_x(cs, t.oracle), t)).collect();
            (ts, c.value)
        })
        .collect();
    let (slots, values) = batch_of(&claims, &terms, mask_index(cs, ORACLE_END_MASK));
    let pre = {
        #[cfg(feature = "test-support")]
        {
            let mut tap = OEndTraceTap(ch);
            prefix_events(&mut tap, p, cs, &s, &t2, &slots, &values, &pw)?
        }
        #[cfg(not(feature = "test-support"))]
        {
            prefix_events(ch, p, cs, &s, &t2, &slots, &values, &pw)?
        }
    };
    let srcs = base_srcs(cs, &s, pre.alpha, E::ONE, |o| end_base_domain_at(o, rv));
    rounds_t7_t11(ch, p, &s, &srcs, &tw, end_tail_domain, &pre.r, pre.v, cs[0].salted(), &mut rd, lay, rec)
}

/// The auditor's statement of the registration opening (`0xF6`): the oracle shapes
/// in ascending id order, mode 7, layer field `0x00010000`, the settled `Params`.
/// `shapes` is `(oracle, log_n, log_m)` per commitment, the mask last.
pub fn reg_statement(shapes: &[(u32, u32, u32)]) -> Statement {
    Statement {
        field_id: FIELD_GF3,
        regime: Regime::Unique,
        params: SETTLED,
        layer: END_LAYER_FIELD,
        mode: MODE_H1K3E,
        shapes: shapes.iter().map(|&(oracle, log_n, log_m)| Shape { log_n, log_m, oracle }).collect(),
    }
}

pub fn verify_reg<C: FsChain>(
    ch: &mut C,
    which: RegOpen,
    rv: u8,
    st: &Statement,
    cs: &[Commitment],
    singles: &[Vec<Claim>],
    lin: &[LinClaim],
    proof: &[u8],
) -> Result<(), Refusal> {
    if rv < 2 {
        return refuse(Site::Statement, "registration opening: rv below 2");
    }
    if st.params != SETTLED {
        return refuse(Site::Statement, format!("Params {:?} are not the settled point", st.params));
    }
    if st.mode != MODE_H1K3E {
        return refuse(Site::Statement, format!("mode {} is not the registration mode 7", st.mode));
    }
    check_field_regime(st)?;
    let p = &st.params;
    let s = schedule_reg(which, p, cs, singles, lin)?;
    if cs.iter().zip(singles).any(|(c, l)| c.oracle == ORACLE_MODEL && !l.is_empty()) {
        return refuse(Site::Input, "weight claim in clear");
    }
    check_header(st, p, cs)?;
    let mask_id = which.mask();
    let h1 = is_hiding(cs[0].mode);
    let mut rd = Reader { b: proof, at: 0 };
    let mut lay = Layout { len: proof.len(), ..Layout::default() };
    let pw = rd.prefix_items(h1, s.ell_max as usize, row_count(cs), &mut lay)?;
    let tw = rd.tail_items(p, &s, &mut lay)?;

    let claims = canonical(&with_mask_claims(cs, singles, pw.zk_vals(), mask_id));
    let lin = canonical_lin(lin);
    let t2 = t2_sections(cs, &claims, h1, mask_id, Some(&lin));
    let terms: Vec<(Vec<(usize, &LinTerm)>, E)> = lin
        .iter()
        .map(|c| {
            let ts = c.terms.iter().map(|t| (oracle_x(cs, t.oracle), t)).collect();
            (ts, c.value)
        })
        .collect();
    let (slots, values) = batch_of(&claims, &terms, mask_index(cs, mask_id));
    let pre = prefix_events(ch, p, cs, &s, &t2, &slots, &values, &pw)?;
    let srcs = base_srcs(cs, &s, pre.alpha, E::ONE, |o| reg_base_domain(o, rv));
    rounds_t7_t11(ch, p, &s, &srcs, &tw, end_tail_domain, &pre.r, pre.v, cs[0].salted(), &mut rd, lay, None)
}

/// The commitment index of `oracle` (the input check placed every term).
fn oracle_x(cs: &[Commitment], oracle: u32) -> usize {
    cs.iter().position(|c| c.oracle == oracle).expect("term oracle checked")
}

/// The auditor's C2' schedule (11.7 (d) item 1): `L` layers, `n_g` layers
/// per group (`SB14` row 13), the statement's mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct C2pSchedule {
    pub layers: u32,
    pub n_g: u32,
    pub mode: u8,
}

impl C2pSchedule {
    /// The 3 schedule refusals of 11.1, at `Statement`, before any event.
    pub fn check(&self) -> Result<(), Refusal> {
        let bad = |w: String| refuse::<()>(Site::Statement, w);
        if self.layers > MAX_LAYERS {
            return bad(format!("layer index above 255 in the C2' main frame: L = {}", self.layers));
        }
        let differ = "C2' schedule differs from the statement";
        if self.layers == 0 || self.n_g == 0 || self.layers % self.n_g != 0 {
            return bad(format!("{differ}: n_g = {} with L = {}", self.n_g, self.layers));
        }
        if self.n_g > 1 && self.mode != MODE_OPEN && self.mode != MODE_H1K3E {
            return bad(format!("C2' schedule not allowed in a hiding mode: n_g = {} in mode {}", self.n_g, self.mode));
        }
        Ok(())
    }

    /// `l_b` of the group of layer `l`: its smallest layer, the last in P4
    /// order; the group is `l_b .. l_b + n_g`.
    pub fn l_b(&self, l: u32) -> u32 {
        l - l % self.n_g
    }

    /// A group end runs on `C_l` right after the prefix of `l`.
    pub fn runs_group_end(&self, l: u32) -> bool {
        self.n_g >= 2 && l % self.n_g == 0
    }
}

/// The deferred record of 1 layer (11.7 (d) item 2, V-M5): the T1 records
/// its prefix absorbed on `C_l`, and the verifier's own `r_l`, `alpha_l`,
/// `v_l` (DF-8). Built only by [`verify_prefix`]: never from the proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeferRecord {
    layer: u32,
    params: Params,
    cs: Vec<Commitment>,
    ell_max: u32,
    r: Vec<E>,
    alpha: E,
    v: E,
}

impl DeferRecord {
    pub fn layer(&self) -> u32 {
        self.layer
    }
    pub fn commitments(&self) -> &[Commitment] {
        &self.cs
    }
    pub fn r(&self) -> &[E] {
        &self.r
    }
    pub fn alpha(&self) -> E {
        self.alpha
    }
    pub fn v(&self) -> E {
        self.v
    }
    pub fn mode(&self) -> u8 {
        self.cs[0].mode
    }
    /// `u32 K ++` the T1 records: the `c2p/open` payload of the prefix after
    /// its 24 B of `Params` (the guard's `open_record()`, hook H1).
    pub fn open_record(&self) -> Vec<u8> {
        records(&self.cs)
    }
    /// The layer's block of `c2p/defer`: `open_record() ++ pt(ell_max) of
    /// r_l ++ alpha_l ++ v_l`.
    pub fn defer_block(&self) -> Vec<u8> {
        let mut b = self.open_record();
        for e in &self.r {
            b.extend_from_slice(&e.to_bytes());
        }
        b.extend_from_slice(&self.alpha.to_bytes());
        b.extend_from_slice(&self.v.to_bytes());
        b
    }
    /// A record from other hands (tests of the store wiring, F-ML14, F8).
    #[cfg(any(test, feature = "test-support"))]
    pub fn for_test(layer: u32, params: Params, cs: Vec<Commitment>, r: Vec<E>, alpha: E, v: E) -> DeferRecord {
        let ell_max = cs.iter().map(|c| c.log_n - c.log_m).max().unwrap_or(0);
        DeferRecord { layer, params, cs, ell_max, r, alpha, v }
    }
}

/// E1: the `c2p/defer` payload, `u32 n_g ++` the blocks in ascending `l`.
pub fn defer_payload(n_g: u32, recs: &[DeferRecord]) -> Vec<u8> {
    let mut b = n_g.to_le_bytes().to_vec();
    for r in recs {
        b.extend_from_slice(&r.defer_block());
    }
    b
}

/// A version-4 layer statement: settled shapes in mode 0 or mode 7 (11.4:
/// mode 7 at every opening of the private profile). Modes 1 and 3 are
/// refused by name (v1.4.4 11.1), before any event.
pub fn check_layer_v4(st: &Statement) -> Result<(), Refusal> {
    match st.mode {
        MODE_H1 => return refuse(Site::Statement, "mode 3 at statement version 4"),
        MODE_SALTED => return refuse(Site::Statement, "mode 1 at statement version 4"),
        _ => {}
    }
    if [false, true].iter().any(|&a| *st == Statement::settled_mode(st.layer, MODE_H1K3E, a)) {
        return Ok(());
    }
    check_settled(st)
}

/// Bytes of the prefix wire (10.7 wire items 0-2) of a layer of `st`.
pub fn prefix_len(st: &Statement) -> usize {
    let ell_max = st.shapes.iter().filter(|s| s.oracle != ORACLE_MASK).map(|s| s.log_n - s.log_m).max().unwrap_or(0);
    let rows: usize = st.shapes.iter().map(|s| 1usize << s.log_m).sum();
    let zk = if is_hiding(st.mode) { 72 } else { 0 };
    zk + 72 * ell_max as usize + 24 * rows
}

/// Statement version 4 at `n_g = 1`: the layer opening of 10.7, with the
/// version-4 statement door ([`check_layer_v4`]).
pub fn verify_layer_v4<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    proof: &[u8],
) -> Result<(), Refusal> {
    check_layer_v4(st)?;
    super::verify::run_layer(ch, st, p, cs, claims, proof)
}

/// Statement version 4 at `n_g = 1` with linear claims (d0 D17-D20, MC-8):
/// `n_lin_sched` is the schedule's count of linear claims (d0 D21).
/// `wire` is the claim list the caller holds, `derived` the list the verifier
/// built from the public instance. At the Record n_g 1 arm (`skel::v4v`) no
/// list is on the proof bytes: wire = derived. `check_forms_in` (:465) stays
/// a live structural check on the derived list; `check_matches` (:471) and
/// the value check, except where it differs, are vacuous there. The opening
/// (`run_layer_lin`, :477) binds the derived list to the committed oracle (a
/// changed round message or final is refused there). `items` are the slot groups it derives. The
/// forms, the value equation of the layer-mask slot, the match and the read
/// counts run first; the opening then runs on the DERIVED list, so the
/// committed copy is checked against the verifier's own value. A refusal
/// of the tie names `copy tie` in `why` (site `Input`: production has no
/// finer site; tests read `site::last_reject() == CopyTie`).
#[allow(clippy::too_many_arguments)]
pub fn verify_layer_v4_lin<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    wire: &[super::verify::LinClaim],
    derived: &[super::verify::LinClaim],
    items: &[crate::fasr_next::msc::TieItem],
    n_lin_sched: usize,
    proof: &[u8],
) -> Result<(), Refusal> {
    check_layer_v4(st)?;
    lin_tie_open(ch, st, p, cs, claims, wire, derived, items, n_lin_sched, proof)
}

/// [`verify_layer_v4_lin`] without the statement door (test shapes).
#[allow(clippy::too_many_arguments)]
pub fn lin_tie_open<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    wire: &[super::verify::LinClaim],
    derived: &[super::verify::LinClaim],
    items: &[crate::fasr_next::msc::TieItem],
    n_lin_sched: usize,
    proof: &[u8],
) -> Result<(), Refusal> {
    use crate::fasr_next::msc as m;
    use crate::goldilocks::Goldilocks3 as G3;
    let no = |w: &str| refuse::<()>(Site::Input, w.to_string());
    // Before any event: N_l = the claims, the 3 mask claims and the lin list.
    let n_all = claims.iter().map(|c| c.len() as u64).sum::<u64>() + 3 + wire.len() as u64;
    if m::check_layer_count(n_all, wire.len(), n_lin_sched).is_none() {
        return no(if n_all > m::N_BOUND_LAYER { "layer claim count above bound" } else { "layer n_lin differs from the schedule count" });
    }
    let Some(c1) = cs.iter().find(|c| c.oracle == 1) else {
        return no("copy tie: no oracle 1 commitment in the layer opening");
    };
    let Some(slot) = m::layer_slot(c1.log_n) else {
        return no("copy tie: oracle 1 too small for the layer mask slot");
    };
    let Some(groups) = m::groups_from_items(slot, items) else {
        return no("copy tie: empty or misplaced group list");
    };
    let conv = |l: &[super::verify::LinClaim]| l.iter().map(m::from_vf::<G3>).collect::<Option<Vec<_>>>();
    let (Some(w), Some(d)) = (conv(wire), conv(derived)) else {
        return no("copy tie: claim limbs");
    };
    if m::check_forms_in(m::OpeningKind::Layer, &w).is_none() {
        return no("lin form: the wire list breaks a form of the layer opening");
    }
    if m::check_copy_values(slot, &w, &d).is_none() {
        return no("copy tie: a slot claim value differs from the derived one");
    }
    if m::check_matches(&w, &d).is_none() {
        return no("lin match: the wire list differs from the derived list");
    }
    if m::check_copy_tie(slot, &groups, &d).is_none() {
        return no("copy tie: read counts of the slot groups");
    }
    super::verify::run_layer_lin(ch, st, p, cs, claims, derived, proof)
}

/// The prefix of a deferred layer (`n_g >= 2`, 11.7 (d) item 2, DF-2): 10.7
/// T1-T6 and the checks V2, V3 on `C_l`; `wire` is exactly the prefix wire
/// (bytes left over: `Shape`, before T1). Returns the deferred record.
pub fn verify_prefix<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    wire: &[u8],
) -> Result<DeferRecord, Refusal> {
    check_layer_v4(st)?;
    run_prefix(ch, st, p, cs, claims, wire)
}

/// [`verify_prefix`] with no statement door (KAT `Params`).
#[cfg(test)]
pub(crate) fn verify_prefix_rec<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    wire: &[u8],
) -> Result<DeferRecord, Refusal> {
    run_prefix(ch, st, p, cs, claims, wire)
}

/// [`verify_prefix`] for test shapes (settled `Params` kept).
#[cfg(any(test, feature = "test-support"))]
pub fn verify_prefix_test<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    wire: &[u8],
) -> Result<DeferRecord, Refusal> {
    if st.params != SETTLED {
        return refuse(Site::Statement, format!("Params {:?} are not the settled point", st.params));
    }
    run_prefix(ch, st, p, cs, claims, wire)
}

fn run_prefix<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims_in: &[Vec<Claim>],
    wire: &[u8],
) -> Result<DeferRecord, Refusal> {
    check_field_regime(st)?;
    let s = schedule(p, cs, claims_in)?;
    check_header(st, p, cs)?;
    let h1 = is_hiding(cs[0].mode);
    let mut rd = Reader { b: wire, at: 0 };
    let mut lay = Layout { len: wire.len(), ..Layout::default() };
    let pw = rd.prefix_items(h1, s.ell_max as usize, row_count(cs), &mut lay)?;
    if rd.at != wire.len() {
        return refuse(Site::Shape, format!("{} bytes left over after the prefix", wire.len() - rd.at));
    }
    let claims = canonical(&with_mask_claims(cs, claims_in, pw.zk_vals(), ORACLE_MASK));
    let t2 = t2_sections(cs, &claims, h1, ORACLE_MASK, None);
    let (slots, values) = batch_of(&claims, &[], mask_index(cs, ORACLE_MASK));
    let pre = prefix_events(ch, p, cs, &s, &t2, &slots, &values, &pw)?;
    Ok(DeferRecord { layer: st.layer, params: *p, cs: cs.to_vec(), ell_max: s.ell_max, r: pre.r, alpha: pre.alpha, v: pre.v })
}

/// The group end of the group of `l_b` (11.7 (d) item 3) on `C_(l_b)`,
/// right after the prefix of `l_b`: E1 from `recs` (the store's own records
/// of the group, ascending `l`; never from the proof: DF-8, H4), E2-E5,
/// then 10.7 T7-T11 on `H = sum_s delta^s h_(l_s)`. `wire`: the group-end
/// wire (item 7).
pub fn verify_group_end<C: FsChain>(
    ch: &mut C,
    sch: &C2pSchedule,
    l_b: u32,
    recs: &[DeferRecord],
    wire: &[u8],
) -> Result<(), Refusal> {
    run_group_end(ch, sch, l_b, recs, wire, None, None)
}

/// [`verify_group_end`] recording the wire, or (a T-D2 mutant) taking each
/// `v_l` from `v_from_proof` in place of the record.
#[cfg(test)]
pub(crate) fn verify_group_end_with<C: FsChain>(
    ch: &mut C,
    sch: &C2pSchedule,
    l_b: u32,
    recs: &[DeferRecord],
    wire: &[u8],
    rec: Option<&mut Layout>,
    v_from_proof: Option<&[E]>,
) -> Result<(), Refusal> {
    run_group_end(ch, sch, l_b, recs, wire, rec, v_from_proof)
}

/// `eq(a, b) = prod_i (a_i b_i + (1 - a_i)(1 - b_i))`.
fn eq_pts(a: &[E], b: &[E]) -> E {
    a.iter().zip(b).fold(E::ONE, |acc, (&x, &y)| acc * gf::eq1(x, y))
}

/// Powers `c^s` for `s < n`; `s` counts in ascending `l` (descending in
/// a test with the rule off).
fn group_powers(c: E, n: usize) -> Vec<E> {
    let mut v = Vec::with_capacity(n);
    let mut a = E::ONE;
    for _ in 0..n {
        v.push(a);
        a = a * c;
    }
    if !rule(Rule::Ascending) {
        v.reverse();
    }
    v
}

#[allow(clippy::too_many_arguments)]
fn run_group_end<C: FsChain>(
    ch: &mut C,
    sch: &C2pSchedule,
    l_b: u32,
    recs: &[DeferRecord],
    wire: &[u8],
    rec: Option<&mut Layout>,
    v_from_proof: Option<&[E]>,
) -> Result<(), Refusal> {
    // Statement and records, before any event.
    sch.check()?;
    let differ = "C2' schedule differs from the statement";
    let bad = |w: String| refuse::<()>(Site::Statement, w);
    if sch.n_g < 2 {
        return bad(format!("{differ}: no group end at n_g = {}", sch.n_g));
    }
    if l_b % sch.n_g != 0 || l_b + sch.n_g > sch.layers {
        return bad(format!("{differ}: layer {l_b} does not end a group"));
    }
    let n_g = sch.n_g as usize;
    if recs.len() != n_g || recs.iter().zip(l_b..).any(|(r, l)| r.layer != l) {
        return bad(format!("{differ}: the records are not the group of layer {l_b} in ascending l"));
    }
    let r0 = &recs[0];
    if recs.iter().any(|r| r.params != r0.params || r.ell_max != r0.ell_max) {
        return bad(format!("{differ}: layers of 1 group differ in Params or ell_max"));
    }
    if recs.iter().any(|r| r.mode() != sch.mode) {
        return bad(format!("{differ}: a record's mode is not the statement's"));
    }
    let p = r0.params;
    let ell_max = r0.ell_max as usize;
    let s: Schedule = sizes(&p, r0.ell_max)?;

    // Group-end wire: E3 rounds, E4 values, then 10.7 items 3-6; openings later.
    let mut rd = Reader { b: wire, at: 0 };
    let mut lay = Layout { len: wire.len(), ..Layout::default() };
    lay.sc_reduce = rd.at;
    let (dred_raw, dred) = rd.es(3 * ell_max, "dred_round")?;
    lay.row_vals = rd.at;
    let (dvals_raw, w) = rd.es(n_g, "dvals")?;
    let tw = rd.tail_items(&p, &s, &mut lay)?;

    // E1, E2.
    ch.absorb(DEFER, &defer_payload(sch.n_g, recs));
    let beta = challenge(ch, BETA);
    let bp = group_powers(beta, n_g);
    let v: Vec<E> = match v_from_proof {
        Some(v) => v.to_vec(),
        None => recs.iter().map(|r| r.v).collect(),
    };
    let mut claim = E::ZERO;
    for (b, vs) in bp.iter().zip(&v) {
        claim = claim + *b * *vs;
    }
    // E3: sum_x sum_s beta^s eq(r_s, x) h_s(x), degree 2, to r*.
    let mut rstar = Vec::with_capacity(ell_max);
    for i in 0..ell_max {
        let sr = [dred[3 * i], dred[3 * i + 1], dred[3 * i + 2]];
        if live(Site::DeferReduce) && sr[0] + sr[1] != claim {
            return refuse(Site::DeferReduce, format!("round {i}"));
        }
        ch.absorb(DRED_ROUND, &dred_raw[72 * i..72 * i + 72]);
        rstar.push(challenge(ch, DRED_CH));
        claim = gf::interp2(&sr, rstar[i]);
    }
    // E4, E5 (DF-6: the `w` values before `delta`).
    let delta = if rule(Rule::DeltaAfterDvals) {
        ch.absorb(DVALS, dvals_raw);
        challenge(ch, DELTA)
    } else {
        let d = challenge(ch, DELTA);
        ch.absorb(DVALS, dvals_raw);
        d
    };
    let mut fin = E::ZERO;
    for ((b, ws), r) in bp.iter().zip(&w).zip(recs) {
        fin = fin + *b * eq_pts(&r.r, &rstar) * *ws;
    }
    if live(Site::DeferFinal) && fin != claim {
        return refuse(Site::DeferFinal, "sum beta^s eq(r_s, r*) w_s != last round value");
    }
    let dp = group_powers(delta, n_g);
    let mut sigma = E::ZERO;
    for (d, ws) in dp.iter().zip(&w) {
        sigma = sigma + *d * *ws;
    }
    // T7-T11 on H: base openings of every layer in ascending l, each with
    // its own alpha powers times delta^s.
    let layer_s: Vec<Schedule> = recs
        .iter()
        .map(|r| {
            let mut sl = s.clone();
            sl.ell = r.cs.iter().map(|c| c.log_n - c.log_m).collect();
            sl
        })
        .collect();
    let mut srcs: Vec<BaseSrc> = Vec::new();
    for ((r, sl), d) in recs.iter().zip(&layer_s).zip(&dp) {
        srcs.extend(base_srcs(&r.cs, sl, r.alpha, *d, base_domain));
    }
    let salted = r0.cs[0].salted();
    rounds_t7_t11(ch, &p, &s, &srcs, &tw, tail_domain, &rstar, sigma, salted, &mut rd, lay, rec)
}

/// The openings of 1 proof (O-D5; 11.7 (d) item 6), kept by the caller:
/// [`OpenLedger::open`] before T1 of every layer opening, prefix and `O_end`
/// refuses a 2nd opening of a commitment; after `O_end`, a claim on oracle 5
/// or 6 is refused.
#[derive(Clone, Debug, Default)]
pub struct OpenLedger {
    opened: std::collections::BTreeSet<(u32, u32)>,
    end_done: bool,
}

impl OpenLedger {
    /// Notes the commitments `(layer field, oracle)` of 1 opening.
    pub fn open(&mut self, cs: &[Commitment]) -> Result<(), Refusal> {
        if cs.iter().any(|c| self.opened.contains(&(c.layer, c.oracle))) {
            return refuse(Site::Input, "2nd opening of a commitment");
        }
        self.opened.extend(cs.iter().map(|c| (c.layer, c.oracle)));
        if cs.iter().any(|c| c.layer == END_LAYER_FIELD) {
            self.end_done = true;
        }
        Ok(())
    }
    /// A new claim on `oracle`: refused on a registration oracle (`Y`, `H`; C-10),
    /// and on 5 or 6 once `O_end` ran. The C-10 test is inert for the ids 1 to 7.
    pub fn claim(&self, oracle: u32) -> Result<(), Refusal> {
        if let Err(name) = zkml_verifier::reg_oracle_guard::check(self.end_done, oracle) {
            return refuse(Site::Input, name);
        }
        if self.end_done && (oracle == ORACLE_MODEL || oracle == ORACLE_BOUNDARY) {
            return refuse(Site::Input, "claim after the proof-end opening");
        }
        Ok(())
    }
}

impl OpenLedger {
    /// A linear claim of a producer (11.6 (b)): refused once `O_end` ran,
    /// like [`Self::claim`] (C2-4: the port batch that fixes `z*` and `y`
    /// is closed before `T2` of `O_end`).
    pub fn lin_claim(&self) -> Result<(), Refusal> {
        self.claim(ORACLE_BOUNDARY)
    }
}

// ---- (c2): the port's joined openings as linear claims (spec 11.4 (c2))

/// The joined point does not have the arity the statement gives.
pub const NAME_C2_ARITY: &str = "joined point arity differs from the statement";
/// The layout has no slot table, or a slot of the wrong size.
pub const NAME_C2_LAYOUT: &str = "boundary slot table does not fit the joined message";

/// A slot of oracle 6.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundarySlot {
    pub name: String,
    pub offset: u64,
    pub log_size: u32,
}

/// The boundary slots of `PE(1, seq, layers)` by the rule of 11.4 (c), (l):
/// `x0`, `rowscale_mult`, `msc`, 5 logit columns, `logit_limb_mult`, then
/// `2 L + 1` row-scale vectors; decreasing size, ties in this order, no
/// gap. `None` if the layout is not registered.
pub fn boundary_slot_table(seq: u32, layers: u32) -> Option<Vec<BoundarySlot>> {
    boundary_slot_table_at(seq, layers, active_boundary_stmt())
}

fn active_boundary_stmt() -> u8 {
    crate::skel::mask_slot::active_oend_stmt_byte()
}

pub fn boundary_slot_table_at(seq: u32, layers: u32, stmt: u8) -> Option<Vec<BoundarySlot>> {
    pe_shapes((1, seq, layers))?;
    let slog = ceil_log2(seq as u64);
    let mut want: Vec<(String, u32)> =
        vec![("x0".into(), slog + 11), ("rowscale_mult".into(), 19), ("msc".into(), 18)];
    want.extend((0..5).map(|j| (format!("logit_col_{j}"), 17)));
    want.push(("logit_limb_mult".into(), 15));
    want.extend((0..=2 * layers).map(|i| (format!("rowscale_vec_{i}"), slog)));
    let mut idx: Vec<usize> = (0..want.len()).collect();
    idx.sort_by_key(|&i| (std::cmp::Reverse(want[i].1), i));
    let mut at = 0u64;
    let mut out = Vec::with_capacity(want.len());
    for i in idx {
        let (name, log_size) = &want[i];
        out.push(BoundarySlot { name: name.clone(), offset: at, log_size: *log_size });
        at += 1u64 << log_size;
    }
    if zkml_verifier::fasr_next::is_v6_exact(stmt) {
        let (off, log) = crate::fasr_next::c2p::oend::rowscale_mult_for(stmt, at);
        for s in out.iter_mut().filter(|s| s.name == "rowscale_mult") {
            s.offset = off;
            s.log_size = log;
        }
    } else if zkml_verifier::fasr_next::is_v7zk(stmt) {
        out.retain(|s| s.name != "rowscale_mult");
        let n_w = crate::fasr_next::c2p::oend::rowscale_n_w_for_pe(seq, layers);
        for (name, off, log_size) in crate::fasr_next::c2p::oend::rowscale_v7_slots_for(at, n_w) {
            out.push(BoundarySlot { name: name.into(), offset: off, log_size });
        }
        let cc22_end = out.iter().map(|s| s.offset + (1u64 << s.log_size)).max().unwrap_or(0);
        for (name, off, log_size) in crate::fasr_next::c2p::oend::x0_v7_slots_for(cc22_end, slog) {
            out.push(BoundarySlot { name, offset: off, log_size });
        }
    }
    Some(out)
}

/// `(offset, log_size)` of a named slot of `PE(1, seq, layers)`.
fn slot_lookup(seq: u32, layers: u32) -> Option<impl Fn(&str) -> Option<(u64, u32)>> {
    let t = boundary_slot_table(seq, layers)?;
    Some(move |n: &str| t.iter().find(|s| s.name == n).map(|s| (s.offset, s.log_size)))
}

/// `prod (1 - z_j)` over the pad coordinates (rule 2).
fn pad_factor(z_pad: &[E]) -> E {
    z_pad.iter().fold(E::ONE, |a, &z| a * (E::ONE - z))
}

/// `eq(z, bin(p))`, bit `j` of `p` against `z[j]`.
fn eq_bin(z: &[E], p: u64) -> E {
    z.iter().enumerate().fold(E::ONE, |a, (j, &zj)| a * if (p >> j) & 1 == 1 { zj } else { E::ONE - zj })
}

/// The linear claim of the row-scale joined opening (11.4 (c2) row 1), from
/// the verifier's own joined point `z*` (row coordinates, slot coordinates,
/// then the pad coordinates, whose count is the layout's, never an input) and the opening's value `y` (the port
/// batch final). `y - c0` is never an input: `c0 = 1 - P S` is computed
/// here, `P = prod (1 - z_pad)` and `S = sum_{p < 2 L + 1} eq(z_hi, bin(p))`.
/// 1 term per vector `v = 0 .. 2 L`: the port slot is `v + 1` (`v = 2 l`
/// attention norm of layer `l`, `v = 2 l + 1` its MLP norm) and 0 for the
/// final norm `v = 2 L`.
pub fn rowscale_claim(shape: (u32, u32, u32), z: &[E], y: E) -> Result<LinClaim, Refusal> {
    let Some(n_pad) = n_pad_vars_rowscale(shape) else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: PE{shape:?} is not a mode-7 layout"));
    };
    rowscale_claim_pad(shape, n_pad, z, y)
}

/// [`rowscale_claim`] with the pad count given (KAT cases with a forced pad).
pub(crate) fn rowscale_claim_pad(shape: (u32, u32, u32), n_pad_vars: u32, z: &[E], y: E) -> Result<LinClaim, Refusal> {
    let (b, seq, layers) = shape;
    let (Some(find), 1) = (slot_lookup(seq, layers), b) else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: PE({b}, {seq}, {layers})"));
    };
    rowscale_claim_in(&find, ceil_log2(seq as u64), layers, n_pad_vars, z, y)
}

/// Pad coordinates of the row-scale joined message at a mode-7 layout (E-12):
/// public, from the shape: 4 at `PE(1, 128, 1)`, 0 at the other 2. `None`
/// at a layout that has no mode 7.
pub fn n_pad_vars_rowscale(shape: (u32, u32, u32)) -> Option<u32> {
    pe_mode7_ok(shape).then_some(if shape == (1, 128, 1) { 4 } else { 0 })
}

/// Pad coordinates of the logit-row joined message (E-12): 0 at every
/// mode-7 layout.
pub fn n_pad_vars_logit(shape: (u32, u32, u32)) -> Option<u32> {
    pe_mode7_ok(shape).then_some(0)
}

/// [`rowscale_claim`] on any slot table (test layouts).
pub(crate) fn rowscale_claim_in(
    find: &dyn Fn(&str) -> Option<(u64, u32)>,
    n_row: u32,
    layers: u32,
    n_pad_vars: u32,
    z: &[E],
    y: E,
) -> Result<LinClaim, Refusal> {
    let n_slots = 2 * layers as u64 + 1;
    let n_slot_vars = ceil_log2(n_slots) as usize;
    let (r, s) = (n_row as usize, n_slot_vars);
    if z.len() != r + s + n_pad_vars as usize {
        return refuse(Site::Input, format!("{NAME_C2_ARITY}: {} coordinates, {} expected", z.len(), r + s + n_pad_vars as usize));
    }
    let (z_lo, rest) = z.split_at(r);
    let (z_hi, z_pad) = rest.split_at(s);
    let p = pad_factor(z_pad);
    let live = (0..n_slots).fold(E::ZERO, |a, q| a + eq_bin(z_hi, q));
    let c0 = E::ONE - p * live;
    let mut terms = Vec::with_capacity(n_slots as usize);
    for v in 0..n_slots {
        let slot = if v == 2 * layers as u64 { 0 } else { v + 1 };
        let Some((offset, log_size)) = find(&format!("rowscale_vec_{v}")) else {
            return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: rowscale_vec_{v}"));
        };
        if log_size != n_row {
            return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: rowscale_vec_{v} has {log_size} variables"));
        }
        terms.push(LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size, point: z_lo.to_vec(), coef: p * eq_bin(z_hi, slot) });
    }
    Ok(LinClaim { terms, value: y - c0 })
}

/// CC-22 (`0xF7` only): single Oracle-6 linear claim proving
/// `u~(z_recomb) - 2 * lo~(z_recomb) - 2^18 * hi~(z_recomb) = 1` over all `2^n_w` entries at
/// verifier-squeezed `z_recomb in GF(p^3)^{n_w}` (`n_w = 18` at `PE(1, 4096, 16)`).
///
/// Uses the exact `rowscale_vec_0..=2L` off-by-one layout (`slot = if v == 2*L { 0 } else { v + 1 }`),
/// filler `u = 1` on unused/padded entries, and `lo = 0, hi = 0` on padded entries, so
/// `sum_v (P * eq(z_hi, slot(v))) * rowscale_vec_v~(z_lo) - 2 * lo~(z) - 2^18 * hi~(z) = 1 - c0 = P * S`.
/// Soundness error `<= n_w / p^3 < 2^-187`; zero-knowledge leak = 0 bits (public RHS `1`).
pub fn rowscale_recomb_claim(shape: (u32, u32, u32), z_recomb: &[E]) -> Result<LinClaim, Refusal> {
    let Some(n_pad) = n_pad_vars_rowscale(shape) else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: PE{shape:?} is not a mode-7 layout"));
    };
    let (b, seq, layers) = shape;
    if b != 1 {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: PE({b}, {seq}, {layers})"));
    }
    let Some(t) = boundary_slot_table_at(seq, layers, zkml_verifier::fasr_next::STMT_DEV_V7ZK) else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: PE({b}, {seq}, {layers})"));
    };
    let find = |n: &str| t.iter().find(|s| s.name == n).map(|s| (s.offset, s.log_size));
    rowscale_recomb_claim_in(&find, ceil_log2(seq as u64), layers, n_pad, z_recomb)
}

/// [`rowscale_recomb_claim`] on any slot table (test layouts).
pub(crate) fn rowscale_recomb_claim_in(
    find: &dyn Fn(&str) -> Option<(u64, u32)>,
    n_row: u32,
    layers: u32,
    n_pad_vars: u32,
    z_recomb: &[E],
) -> Result<LinClaim, Refusal> {
    let mut rc = rowscale_claim_in(find, n_row, layers, n_pad_vars, z_recomb, E::ONE)?;
    let want_log = z_recomb.len() as u32;
    let Some((off_lo, log_lo)) = find("rowscale_lo") else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: rowscale_lo"));
    };
    if log_lo != want_log {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: rowscale_lo has {log_lo} variables, want {want_log}"));
    }
    let Some((off_hi, log_hi)) = find("rowscale_hi") else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: rowscale_hi"));
    };
    if log_hi != want_log {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: rowscale_hi has {log_hi} variables, want {want_log}"));
    }
    let neg_two = -E::from_base(gf::F::reduce(2u64));
    let neg_two18 = -E::from_base(gf::F::reduce(1u64 << 18));
    rc.terms.push(LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: off_lo,
        log_size: log_lo,
        point: z_recomb.to_vec(),
        coef: neg_two,
    });
    rc.terms.push(LinTerm {
        oracle: ORACLE_BOUNDARY,
        offset: off_hi,
        log_size: log_hi,
        point: z_recomb.to_vec(),
        coef: neg_two18,
    });
    Ok(rc)
}

/// The linear claim of the committed logit row's joined opening (11.4 (c2)
/// row 2): point `[v (n_v) | i (1) | slot (3) | pad]`, `R = 1`, filler zero,
/// so the value is `y`. 5 terms `(logit_k, z_v, P (1 - z_i) eq(z_s,
/// bin(p_k)))` with `p_0 = 0` and `p_k = 3 + k` for `k = 1 .. 4`.
pub fn logit_claim(shape: (u32, u32, u32), z: &[E], y: E) -> Result<LinClaim, Refusal> {
    let Some(n_pad) = n_pad_vars_logit(shape) else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: PE{shape:?} is not a mode-7 layout"));
    };
    logit_claim_pad(shape, n_pad, z, y)
}

/// [`logit_claim`] with the pad count given (KAT cases with a forced pad).
pub(crate) fn logit_claim_pad(shape: (u32, u32, u32), n_pad_vars: u32, z: &[E], y: E) -> Result<LinClaim, Refusal> {
    let (b, seq, layers) = shape;
    let (Some(find), 1) = (slot_lookup(seq, layers), b) else {
        return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: PE({b}, {seq}, {layers})"));
    };
    logit_claim_in(&find, 17, n_pad_vars, z, y)
}

/// [`logit_claim`] on any slot table and vocabulary width (test layouts).
pub(crate) fn logit_claim_in(
    find: &dyn Fn(&str) -> Option<(u64, u32)>,
    n_v: u32,
    n_pad_vars: u32,
    z: &[E],
    y: E,
) -> Result<LinClaim, Refusal> {
    let nv = n_v as usize;
    let want = nv + 1 + 3 + n_pad_vars as usize;
    if z.len() != want {
        return refuse(Site::Input, format!("{NAME_C2_ARITY}: {} coordinates, {want} expected", z.len()));
    }
    let (z_v, rest) = z.split_at(nv);
    let (z_i, rest) = (rest[0], &rest[1..]);
    let (z_s, z_pad) = rest.split_at(3);
    let p = pad_factor(z_pad);
    let mut terms = Vec::with_capacity(5);
    for k in 0..5u64 {
        let slot = if k == 0 { 0 } else { 3 + k };
        let Some((offset, log_size)) = find(&format!("logit_col_{k}")) else {
            return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: logit_col_{k}"));
        };
        if log_size != n_v {
            return refuse(Site::Input, format!("{NAME_C2_LAYOUT}: logit_col_{k} has {log_size} variables"));
        }
        let coef = p * (E::ONE - z_i) * eq_bin(z_s, slot);
        terms.push(LinTerm { oracle: ORACLE_BOUNDARY, offset, log_size, point: z_v.to_vec(), coef });
    }
    Ok(LinClaim { terms, value: y })
}
