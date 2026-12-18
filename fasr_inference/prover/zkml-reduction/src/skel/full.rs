use std::sync::{Arc, Mutex};

use ark_ff::{One, Zero};

use crate::fasr_next::cast_exact::{
    CastClaim, CastInst, ColSlot, CommitId, LayerP2, LayerProof, LayerStmt, LayerV, Pcs, Root, C2P_CAST_Y, C2P_EXP_Y,
};
use crate::fasr_next::exp::ExpLayer;
use crate::fasr_next::field::{ChallengeField, B};
use crate::fasr_next::order::{GuardTap, OrderGuard};
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};
use crate::fasr_next::range;
use crate::fasr_next::requant::{pow2, ReqInst};
use crate::goldilocks::Ext as E;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::proof_wire::ProofWire;
use crate::transcript::Transcript;
use zkml_verifier::fasr_next::{
    cast_kind, CastParams, ReqParams, REQ_DMB, REQ_FORM_H, REQ_QB, WMODE_COMMITTED, WMODE_VIRTUAL,
};
use zkml_verifier::wire::{self, Reader, WireError};

use super::stack_wire::get_layer_v4;
use super::{absorb_open_frame, absorb_p2, get_layer, p2_ids, put_layer, put_layer_v4, same_arity, POLICY};

/// Section version of the full-layer path (the per-site skeleton is 2).
pub const FULL_VERSION: u32 = 3;
/// Chain label of `C` (spec 2.2 init label).
pub const FULL_LABEL: &[u8] = b"fasr-skel/v1/full";
/// `C` absorbs the port transcript's digest under this tag.
pub const PORT_SYNC: Tag = Tag::new(b"skel/port_sync");

/// Public inputs of the layer statement (attention half, 1 layer).
#[derive(Clone, Debug)]
pub struct FullIn {
    /// The layer index (C2' T1 and salt labels carry it).
    pub layer: u16,
    pub ns: usize,
    pub nm: usize,
    pub nd: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub n1_frac: u32,
    pub rope_out_frac: u32,
    pub v_pre_frac: u32,
    /// Requant output frac: `avn` (head domain) or `attn` (`U` domain).
    pub out_frac: u32,
    pub order: u8,
    pub num_fracs: Vec<u32>,
    pub cfg: crate::wide_exp::WideExpConfig,
    pub max_d: u64,
    /// `D_b[r]` per head, per block of the causal cover, per row.
    pub denoms: Vec<Vec<Vec<u64>>>,
    /// Option (c) at `mlp.h` (statement version 3 only).
    pub mlph: Option<MlpHIn>,
    /// The 5 MLP-half sites besides `mlp.h` (statement version 4 only).
    pub mlp_half: Option<super::v4sites::MlpHalfIn>,
    /// Form B1 at `mlp.h` (statement version 4 only; 11.3 (e)).
    pub h_b1: Option<MlpHB1In>,
}

/// Public inputs of the form B1 `mlp.h` instance (P1 rows `mlp.h_lo`, `mlp.h_op`).
#[derive(Clone, Copy, Debug)]
pub struct MlpHB1In {
    pub h_an: u32,
    pub n_vars: usize,
    pub n_c: u32,
    pub f_lo: u32,
    pub f: u32,
}

/// The `mlp.h` instance of form B1 from its public inputs.
pub fn mlph_b1_inst(m: &MlpHB1In) -> Option<CastInst> {
    let mh = crate::fasr_next::mlph::MlpH::for_b1(m.h_an, m.n_c, m.f_lo, m.f)?;
    Some(CastInst::mlp_h_v4(0, u32::try_from(m.n_vars).ok()?, m.h_an, m.f_lo, m.f, mh))
}

/// Public inputs of the option (c) `mlp.h` instance (spec 10.18).
#[derive(Clone, Debug)]
pub struct MlpHIn {
    /// The analytic frac of `h` (rule L6'): the port's ledger row derives it
    /// from the leaves and the validated operand frac and holds `h_frac` to it.
    pub h_an: u32,
    /// `h` has `2^n_vars` cells in blocks of `2^n_c`.
    pub n_vars: usize,
    pub n_c: u32,
    /// The P2 `hfracs`, 1 per block in block order.
    pub hfracs: Vec<u32>,
}

/// The `mlp.h` instance (instance 0), from its public inputs.
pub fn mlph_inst(m: &MlpHIn) -> Option<CastInst> {
    // `MlpH` adds the operand frac 9 to its leaf inputs: hand it `h_an - 9`.
    let lf = m.h_an.checked_sub(zkml_verifier::fasr_next::OPERAND_F)?;
    let mh = crate::fasr_next::mlph::MlpH::new(lf, 0, m.n_c, m.hfracs.clone())?;
    Some(CastInst::mlp_h_v3(0, u32::try_from(m.n_vars).ok()?, m.h_an, mh))
}

/// R2' gate: the V cast table is capped from statement version 4 on.
pub fn r2p_on(sv: u8) -> bool {
    zkml_verifier::fasr_next::base_version(sv) >= zkml_verifier::fasr_next::STMT_V4
}

/// R2' per KV group: the largest V code magnitude `k_cap(g)` whose cells
/// cannot alias at the group's largest denominator `D_max(g)`. Query head `h`
/// belongs to group `h / (n_q / n_kv)`. `None` if the heads do not split over
/// the groups or no code passes (the statement is refused).
pub fn v_group_caps(fi: &FullIn) -> Option<Vec<u32>> {
    v_group_caps_at(super::stmt_version(), fi)
}

/// [`v_group_caps`] keyed strictly on statement version byte `sv`: at exact `0xF6`,
/// `fi.denoms` MUST be empty and `fi.max_d` MUST lie in `1..=2^32`, and every KV group
/// receives the uniform `2^32` V-cap without reading any clear `D_b`.
pub fn v_group_caps_at(sv: u8, fi: &FullIn) -> Option<Vec<u32>> {
    if fi.n_kv == 0 || fi.n_q % fi.n_kv != 0 {
        return None;
    }
    if zkml_verifier::fasr_next::is_v6zk(sv) {
        if !fi.denoms.is_empty()
            || fi.max_d == 0
            || fi.max_d > crate::fasr_next::exp::MAX_D_CAP
        {
            return None;
        }
        let cap = crate::fasr_next::exp::v_cap_code_at(
            sv,
            crate::fasr_next::exp::MAX_D_CAP,
            fi.out_frac,
            REQ_QB,
        )?;
        return Some(vec![cap; fi.n_kv]);
    }
    if fi.denoms.len() != fi.n_q {
        return None;
    }
    let per = fi.n_q / fi.n_kv;
    (0..fi.n_kv)
        .map(|g| {
            let d_max = fi.denoms[g * per..(g + 1) * per].iter().flatten().flatten().copied().max()?;
            crate::fasr_next::requant::v_cap_code(d_max, fi.out_frac, REQ_QB)
        })
        .collect()
}

fn cast_inst_at(sv: u8, kind: u8, instance: u16, n_vars: usize, f: u32) -> Option<CastInst> {
    let committed = kind == cast_kind::N1_WIDE || kind == cast_kind::NORMED;
    let p = CastParams {
        kind,
        instance,
        q: super::fp8_quantizer_at(sv, f, super::fp8_saturable(kind, sv)),
        wide_frac: f,
        w_mode: if committed { WMODE_COMMITTED } else { WMODE_VIRTUAL },
        n_vars: u32::try_from(n_vars).ok()?,
    };
    if !p.site_ok_at(sv) {
        return None;
    }
    CastInst::new(p)
}

fn v_cast_inst_at(sv: u8, g: u16, n_vars: usize, f: u32, kcap: Option<u32>) -> Option<CastInst> {
    let kind = cast_kind::V;
    let p = CastParams {
        kind,
        instance: g,
        q: super::fp8_quantizer_at(sv, f, super::fp8_saturable(kind, sv)),
        wide_frac: f,
        w_mode: WMODE_VIRTUAL,
        n_vars: u32::try_from(n_vars).ok()?,
    };
    if !p.site_ok_at(sv) {
        return None;
    }
    match kcap {
        Some(k) => CastInst::new_capped(p, k),
        None => CastInst::new(p),
    }
}

/// The layer statement from public data: casts `n1_wide`, `q_roped[h]`,
/// `k[g]`, `v[g]` (in that instance order), 1 requant and 1 exp head per
/// query head.
pub fn full_stmt(fi: &FullIn) -> Option<LayerStmt> {
    full_stmt_at(super::stmt_version(), fi)
}

/// [`full_stmt`] at explicit statement byte `sv`. At exact `0xF6` (`is_v6zk`), refuses
/// non-empty `fi.denoms` and `max_d == 0 || max_d > 2^32`, uses the uniform `2^32` V-cap,
/// and leaves `ex.d` and `reqs[h].d` empty (zero clear `D_b` in the statement).
pub fn full_stmt_at(sv: u8, fi: &FullIn) -> Option<LayerStmt> {
    let (ns, nm, nd) = (fi.ns, fi.nm, fi.nd);
    let v6 = zkml_verifier::fasr_next::is_v6zk(sv);
    if fi.n_q == 0 || fi.n_kv == 0 || fi.num_fracs.len() != fi.n_q {
        return None;
    }
    if v6 {
        if !fi.denoms.is_empty()
            || fi.max_d == 0
            || fi.max_d > crate::fasr_next::exp::MAX_D_CAP
        {
            return None;
        }
    } else if fi.denoms.len() != fi.n_q {
        return None;
    }
    let mut casts = vec![cast_inst_at(sv, cast_kind::N1_WIDE, 0, ns + nm, fi.n1_frac)?];
    for h in 0..fi.n_q {
        casts.push(cast_inst_at(sv, cast_kind::Q_ROPED, u16::try_from(h).ok()?, ns + nd, fi.rope_out_frac)?);
    }
    for g in 0..fi.n_kv {
        casts.push(cast_inst_at(sv, cast_kind::K, u16::try_from(g).ok()?, ns + nd, fi.rope_out_frac)?);
    }
    let vcaps = if r2p_on(sv) { Some(v_group_caps_at(sv, fi)?) } else { None };
    for g in 0..fi.n_kv {
        let kcap = vcaps.as_ref().map(|c| c[g]);
        casts.push(v_cast_inst_at(sv, u16::try_from(g).ok()?, ns + nd, fi.v_pre_frac, kcap)?);
    }
    if let Some(m) = &fi.mlph {
        if sv != zkml_verifier::fasr_next::STMT_V3 || fi.mlp_half.is_some() {
            return None;
        }
        casts.push(mlph_inst(m)?);
    }
    if let Some(m) = &fi.mlp_half {
        if zkml_verifier::fasr_next::base_version(sv) != zkml_verifier::fasr_next::STMT_V4 {
            return None;
        }
        let [x2, normed, gate, out, x3] = super::v4sites::mlp_half_insts(sv, ns, nm, m)?;
        casts.extend([x2, normed, gate]);
        if let Some(b) = &fi.h_b1 {
            casts.push(mlph_b1_inst(b)?);
        }
        casts.extend([out, x3]);
    } else if fi.h_b1.is_some() {
        return None;
    }
    let c = super::exp_cfg(&fi.cfg);
    let tab = super::tab_exp(c)?;
    let sh = crate::cast_exact_ref::exp::ExpShape::new(c, nd, tab.lb).ok()?;
    let blocks = crate::resident::attn::sound::causal_blocks(ns, nd);
    if !v6 {
        let ok_d = |d: &Vec<Vec<u64>>| {
            d.len() == blocks.len() && d.iter().zip(&blocks).all(|(r, &(nrv, _, _))| r.len() == 1usize << nrv)
        };
        if !fi.denoms.iter().all(ok_d) {
            return None;
        }
    }
    let ex = ExpLayer {
        log_s: ns,
        depth: blocks.len().checked_sub(1)?,
        lb: sh.lb,
        hb: sh.hb,
        span: sh.span,
        frac: fi.cfg.frac_bits,
        max_d: fi.max_d,
        tab: super::tab_exp_b(c)?,
        d: if v6 { Vec::new() } else { fi.denoms.clone() },
    };
    if ex.blocks() != blocks {
        return None;
    }
    let nc = match fi.order {
        zkml_verifier::fasr_next::REQ_ORDER_AVN => nd,
        zkml_verifier::fasr_next::REQ_ORDER_NONE => nm,
        _ => return None,
    };
    let mut reqs = Vec::with_capacity(fi.n_q);
    for h in 0..fi.n_q {
        let p = ReqParams {
            head: u16::try_from(h).ok()?,
            out_frac: fi.out_frac,
            num_frac: fi.num_fracs[h],
            dmb: REQ_DMB,
            qb: REQ_QB,
            n_vars: u32::try_from(ns + nc).ok()?,
            order: fi.order,
            form: REQ_FORM_H,
        };
        reqs.push(ReqInst {
            p,
            row_vars: u32::try_from(ns).ok()?,
            d: if v6 { Vec::new() } else { ex.d_rows(h) },
        });
    }
    let c2p = super::stages().c2p;
    Some(LayerStmt { layer: fi.layer, rt: range::RT, policy: POLICY, casts, reqs, exp: Some(ex), c2p, version: sv })
}

/// The index of cast `(kind, instance)` in the statement.
pub fn cast_index(st: &LayerStmt, kind: u8, instance: u16) -> Option<usize> {
    st.casts.iter().position(|c| c.p.kind == kind && c.p.instance == instance)
}

/// Parameter digest of `C`: the port transcript state at P2 and every
/// instance's public parameters.
pub fn param_digest(seed: &[u8; 32], st: &LayerStmt) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"fasr-skel/v1/pd");
    h.update(seed);
    for c in &st.casts {
        h.update(&c.p.to_bytes());
    }
    for r in &st.reqs {
        h.update(&r.p.to_bytes());
    }
    if let Some(ex) = &st.exp {
        for v in [ex.log_s, ex.depth, ex.lb as usize, ex.hb as usize, ex.span as usize] {
            h.update(&(v as u64).to_le_bytes());
        }
        h.update(&ex.frac.to_le_bytes());
        h.update(&ex.max_d.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// The proof's chain `C`, shared between the staged layer and the glue.
#[derive(Clone)]
pub struct SharedChain(pub Arc<Mutex<Blake3Chain>>);

impl SharedChain {
    pub fn new(c: Blake3Chain) -> Self {
        SharedChain(Arc::new(Mutex::new(c)))
    }
    pub fn snapshot(&self) -> Blake3Chain {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl FsChain for SharedChain {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        taglog('A', tag, payload.len() as u64);
        self.0.lock().unwrap_or_else(|e| e.into_inner()).absorb(tag, payload)
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        taglog('S', tag, k as u64);
        self.0.lock().unwrap_or_else(|e| e.into_inner()).squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        taglog('I', tag, n);
        self.0.lock().unwrap_or_else(|e| e.into_inner()).index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).tx_state()
    }
}

// ---- T-SC1 instrumentation: the tag sequence of `C` (`SKEL_TAGLOG=<dir>`)

static TAGLOG: Mutex<Option<std::io::BufWriter<std::fs::File>>> = Mutex::new(None);
static TAGLOG_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// One line per event of `C` (kind, tag, payload length or count) into
/// `<dir>/taglog_<pid>.txt`; off unless `SKEL_TAGLOG` names a directory.
fn taglog(kind: char, tag: Tag, n: u64) {
    let on = *TAGLOG_ON.get_or_init(|| {
        let Ok(dir) = std::env::var("SKEL_TAGLOG") else { return false };
        let path = std::path::Path::new(&dir).join(format!("taglog_{}.txt", std::process::id()));
        match std::fs::File::create(&path) {
            Ok(f) => {
                *TAGLOG.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::io::BufWriter::new(f));
                true
            }
            Err(_) => false,
        }
    });
    if on {
        use std::io::Write;
        if let Some(w) = TAGLOG.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let _ = writeln!(w, "{kind} {} {n}", String::from_utf8_lossy(tag.bytes()));
        }
    }
}

/// Flush the tag log (layer end).
pub fn taglog_flush() {
    use std::io::Write;
    if let Some(w) = TAGLOG.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let _ = w.flush();
    }
}

/// A chain that logs its events (P2 runs on it before `C` is shared).
struct LogChain<'a>(&'a mut Blake3Chain);

impl FsChain for LogChain<'_> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        taglog('A', tag, payload.len() as u64);
        self.0.absorb(tag, payload)
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        taglog('S', tag, k as u64);
        self.0.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        taglog('I', tag, n);
        self.0.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.0.digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.0.tx_state()
    }
}

/// LEB128 length of `x`.
fn varint_len(mut x: u64) -> u64 {
    let mut n = 1;
    while x >= 0x80 {
        x >>= 7;
        n += 1;
    }
    n
}

/// Section bytes with the Ligero openings in full-path, fixed-width form
/// (T-SC1 length rule, lead D-b: the Merkle dedup table is counted out).
/// Returns (section bytes, dedup-variable bytes, canonical bytes).
pub fn section_census(sec: &FullSection) -> (u64, u64, u64) {
    let mut w = Vec::new();
    put_full(&mut w, sec);
    let total = w.len() as u64;
    let (mut var, mut fixed) = (0u64, 0u64);
    for o in &sec.opens {
        let (_, cols) = o.wire_parts();
        let (_, mask_cols) = o.mask_parts();
        let mut index: std::collections::HashMap<[u8; 32], u64> = std::collections::HashMap::new();
        let paths = cols.iter().map(|(_, _, p)| p).chain(mask_cols.iter().map(|(_, p)| p));
        let mut ent = 0u64;
        for p in paths.clone() {
            for n in p {
                let k = index.len() as u64;
                index.entry(*n).or_insert(k);
            }
        }
        var += varint_len(index.len() as u64) + 32 * index.len() as u64;
        for (idx, _, p) in cols {
            var += varint_len(*idx as u64) + varint_len(p.len() as u64);
            fixed += 16;
        }
        for (_, p) in mask_cols {
            var += varint_len(p.len() as u64);
            fixed += 8;
        }
        for p in paths {
            for n in p {
                var += varint_len(index[n]);
                ent += 1;
            }
        }
        fixed += 32 * ent;
    }
    (total, var, total - var + fixed)
}

/// `t` absorbs `C`'s digest.
pub fn sync_t(t: &mut Transcript, c: &[u8; 32]) {
    t.absorb_bytes(b"fasr-skel/v1/sync");
    t.absorb_bytes(c);
}

/// `C` absorbs `t`'s digest.
pub fn sync_c(c: &mut dyn FsChain, t: &Transcript) {
    c.absorb(PORT_SYNC, &t.digest());
}

/// A new chain `C` after P2 of `st` (roots in P2 order), seeded from `t`.
pub fn p2_chain(st: &LayerStmt, roots: &[(u32, Root)], t: &Transcript) -> Blake3Chain {
    let pd = param_digest(&t.digest(), st);
    let mut c = super::new_chain(FULL_LABEL, <E as ChallengeField>::FIELD_ID, &pd);
    absorb_p2(st, roots, &mut LogChain(&mut c));
    c
}

/// 1 C2' column claim on a `Y` commitment: `(oracle, column, point, value)`.
pub type YClaim = (u8, ColSlot, Vec<E>, E);

/// Records each opening the layer verifier asks for; the Ligero openings run
/// at the layer end, in this order. Under C2' the `Y` openings arrive as
/// column claims on oracles 2 and 3 (D2X `Pcs::claim`).
#[derive(Default)]
pub struct RecPcs {
    pub opens: Vec<(CommitId, Vec<E>, E)>,
    pub claims: Vec<YClaim>,
    nv: Vec<(CommitId, usize)>,
}

impl Pcs<E> for RecPcs {
    fn open(&mut self, id: CommitId, hiding: bool, point: &[E], value: E) -> bool {
        if hiding || !same_arity(&mut self.nv, id, point.len()) {
            return false;
        }
        self.opens.push((id, point.to_vec(), value));
        true
    }
    fn claim(&mut self, oracle: u8, col: &ColSlot, point: &[E], value: E) -> bool {
        if !matches!(oracle, C2P_CAST_Y | C2P_EXP_Y) || point.len() != col.log_size as usize {
            return false;
        }
        self.claims.push((oracle, *col, point.to_vec(), value));
        true
    }
}

/// Every root the layer opens: phase 1 by id, the cast `Y` stacks, `Y_lo`, `Y_hi`.
pub fn layer_roots(st: &LayerStmt, p1: &[(u32, Root)], pr: &LayerProof<E>) -> Option<Vec<(CommitId, Root)>> {
    super::bridge_roots(st, p1, pr)
}

// ---- the section (v3)

/// The C2' part of a section (S2 dev step: the main commitment only).
#[derive(Clone, Debug, PartialEq)]
pub struct C2pPart {
    pub main_root: Root,
    /// Mode 7 only (E-9): the layer's mask root (oracle 4), on the wire right after `main_root`.
    pub mask_root: Option<Root>,
    /// Per main-commitment opening, in the opening order: each column's value.
    pub vals: Vec<Vec<E>>,
    /// The C2' opening bytes (spec 10.7 wire).
    pub opening: Vec<u8>,
}

/// Section version of a full layer with a C2' part.
pub const FULL_VERSION_C2P: u32 = 4;
/// Section versions with the `hfracs` of an option (c) `mlp.h`.
pub const FULL_VERSION_H: u32 = 5;
pub const FULL_VERSION_C2P_H: u32 = 6;

/// What the `.zkp` carries for the full layer.
pub struct FullSection {
    pub roots: Vec<(u32, Root)>,
    pub denoms: Vec<Vec<Vec<u64>>>,
    /// The `mlp.h` block fracs (option (c)); empty without it.
    pub hfracs: Vec<u32>,
    pub proof: LayerProof<E>,
    /// Ligero openings in the deferred opening order.
    pub opens: Vec<LigeroProofExt>,
    /// With `c2p`: the main commitment's root, split values and opening.
    pub c2p: Option<C2pPart>,
}

#[cfg(any(test, feature = "test-support"))]
impl FullSection {
    /// Minimal empty `FullSection` fixture for wire container round-trip tests.
    pub fn empty_for_test() -> Self {
        Self {
            roots: Vec::new(),
            denoms: Vec::new(),
            hfracs: Vec::new(),
            proof: LayerProof {
                prologue: Vec::new(),
                casts: Vec::new(),
                reqs: Vec::new(),
                y_roots: Vec::new(),
                epilogue: Vec::new(),
                y_vals_zeta: Vec::new(),
                ip: Vec::new(),
                exp: None,
                stacks: Vec::new(),
            },
            opens: Vec::new(),
            c2p: None,
        }
    }
}

/// The section head up to the layer proof: version, roots, denominators and
/// the option (c) block fracs. Returns the offset of the first block frac.
fn put_head(w: &mut Vec<u8>, s: &FullSection) -> usize {
    let ver = match (s.c2p.is_some(), s.hfracs.is_empty()) {
        (false, true) => FULL_VERSION,
        (true, true) => FULL_VERSION_C2P,
        (false, false) => FULL_VERSION_H,
        (true, false) => FULL_VERSION_C2P_H,
    };
    wire::put_u32(w, ver);
    wire::put_vec(w, &s.roots, |w, (id, r)| {
        wire::put_u32(w, *id);
        wire::put_arr32(w, r);
    });
    wire::put_vec(w, &s.denoms, |w, h| {
        wire::put_vec(w, h, |w, b| wire::put_vec(w, b, |w, x| wire::put_u64(w, *x)))
    });
    let mut hf0 = w.len();
    if !s.hfracs.is_empty() {
        let mut n = Vec::new();
        wire::put_len(&mut n, s.hfracs.len());
        hf0 += n.len();
        wire::put_vec(w, &s.hfracs, |w, f| wire::put_u32(w, *f));
    }
    hf0
}

pub fn put_full(w: &mut Vec<u8>, s: &FullSection) {
    put_head(w, s);
    put_layer(w, &s.proof);
    wire::put_vec(w, &s.opens, |w, o| o.put(w));
    if let Some(c) = &s.c2p {
        wire::put_arr32(w, &c.main_root);
        wire::put_vec(w, &c.vals, |w, v| crate::proof_wire::put_es(w, v));
        wire::put_bytes(w, &c.opening);
    }
}

pub fn get_full(r: &mut Reader<'_>) -> Result<FullSection, WireError> {
    let ver = r.u32()?;
    if !matches!(ver, FULL_VERSION | FULL_VERSION_C2P | FULL_VERSION_H | FULL_VERSION_C2P_H) {
        return Err(WireError::BadFraming);
    }
    let roots = r.vec(|r| Ok((r.u32()?, r.arr32()?)))?;
    let denoms = r.vec(|r| r.vec(|r| r.vec(|r| r.u64())))?;
    let hfracs = if ver >= FULL_VERSION_H { r.vec(|r| r.u32())? } else { Vec::new() };
    if ver >= FULL_VERSION_H && hfracs.is_empty() {
        return Err(WireError::BadFraming);
    }
    let proof = get_layer(r)?;
    let opens = r.vec(LigeroProofExt::get)?;
    let c2p = if ver == FULL_VERSION_C2P || ver == FULL_VERSION_C2P_H {
        Some(C2pPart {
            main_root: r.arr32()?,
            mask_root: None,
            vals: r.vec(crate::proof_wire::get_es)?,
            opening: r.bytes()?,
        })
    } else {
        None
    };
    Ok(FullSection { roots, denoms, hfracs, proof, opens, c2p })
}

/// Statement version 4 (v1.4.4 11.7 (b) W1): the body of a format-4 section
/// after its `u32 4`, with each `D_b` on the wire as `u32` `D_b - 1`.
pub fn get_full_v4_body(r: &mut Reader<'_>) -> Result<FullSection, WireError> {
    get_full_v4_body_m(r, false)
}

/// [`get_full_v4_body`] at the auditor-held mode: in mode 7 the layer's mask
/// root follows `main_root` (E-9), in mode 0 it is absent. Parses and drops any
/// live FULL-unit `mu_t`s (used only by in-process `decode_f6_entries` and
/// leak-map inspection; verification uses `parse_f6_with_mu_ts` / `get_full_v4_body_m_at`).
pub fn get_full_v4_body_m(r: &mut Reader<'_>, mode7: bool) -> Result<FullSection, WireError> {
    let live = super::v4v::msc_ds::p13_receivers::full_units::form_live_now();
    get_full_v4_body_m_at(r, mode7, live).map(|(s, _)| s)
}

/// [`get_full_v4_body_m`] carrying L6 FULL-unit `mu_t`s when `live` is true (0 bytes when false).
pub fn get_full_v4_body_m_at(
    r: &mut Reader<'_>,
    mode7: bool,
    live: bool,
) -> Result<(FullSection, super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs), WireError> {
    let roots = r.vec(|r| Ok((r.u32()?, r.arr32()?)))?;
    let denoms = r.vec(|r| r.vec(|r| r.vec(|r| Ok(u64::from(r.u32()?) + 1))))?;
    let proof = get_layer_v4(r)?;
    let full_mu_t = crate::proof_wire::get_layer_full_mu_ts_at(
        r,
        live,
        proof.reqs.len(),
        crate::proof_wire::has_down_ip(&proof),
    )?;
    let opens = r.vec(LigeroProofExt::get)?;
    let main_root = r.arr32()?;
    let mask_root = if mode7 { Some(r.arr32()?) } else { None };
    let c2p = Some(C2pPart {
        main_root,
        mask_root,
        vals: r.vec(crate::proof_wire::get_es)?,
        opening: r.bytes()?,
    });
    Ok((FullSection { roots, denoms, hfracs: Vec::new(), proof, opens, c2p }, full_mu_t))
}

/// Writer of [`get_full_v4_body`] with its `u32 4` (tests build sections).
#[cfg(any(test, feature = "test-support"))]
pub fn put_full_v4(w: &mut Vec<u8>, s: &FullSection) {
    let empty = super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs::default();
    let _ = put_full_v4_with_mu_ts(w, s, false, &empty);
}

/// Writer of [`get_full_v4_body_m_at`] carrying L6 FULL-unit `mu_t`s when `live` is true (0 bytes when false).
#[cfg(any(test, feature = "test-support"))]
pub fn put_full_v4_with_mu_ts(
    w: &mut Vec<u8>,
    s: &FullSection,
    live: bool,
    mu: &super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs,
) -> Result<(), WireError> {
    let c = s.c2p.as_ref().expect("a version-4 section has a C2' part");
    wire::put_u32(w, FULL_VERSION_C2P);
    wire::put_vec(w, &s.roots, |w, (id, r)| {
        wire::put_u32(w, *id);
        wire::put_arr32(w, r);
    });
    wire::put_vec(w, &s.denoms, |w, h| {
        wire::put_vec(w, h, |w, b| wire::put_vec(w, b, |w, x| wire::put_u32(w, (*x - 1) as u32)))
    });
    put_layer_v4(w, &s.proof);
    crate::proof_wire::put_layer_full_mu_ts_at(
        w,
        live,
        s.proof.reqs.len(),
        crate::proof_wire::has_down_ip(&s.proof),
        mu,
    )?;
    wire::put_vec(w, &s.opens, |w, o| o.put(w));
    wire::put_arr32(w, &c.main_root);
    if let Some(m) = &c.mask_root {
        wire::put_arr32(w, m);
    }
    wire::put_vec(w, &c.vals, |w, v| crate::proof_wire::put_es(w, v));
    wire::put_bytes(w, &c.opening);
    Ok(())
}

/// Section version of an exact `0xF6` Den-masked layer: omits clear `FullSection.denoms`,
/// replaces clear DB finals and standalone `K_b` with [`V6LayerDenWire`].
pub const FULL_VERSION_V6_DEN: u32 = 9;

/// B4 refusal name when an exact `0xF6` proof carries a legacy (non-v9) container entry.
pub const NAME_F6_CONTAINER: &str = "0xF6 proof requires FULL_VERSION_V6_DEN (9) container";

/// B4 / compose refusal name for a zero or mismatched root in an exact `0xF6` container:
/// `c2p.main_root`, `c2p.mask_root`, `model_root`, `boundary_root`, and `c2p.main_root` against
/// `den.db_proof.main_root` (Track A reads this root as `C2P_MAIN(L - 1)`).
pub const NAME_F6_ROOT: &str = "0xF6 container root is zero or differs between c2p and the Den wire";

fn put_c3(w: &mut Vec<u8>, x: crate::goldilocks::Goldilocks3) {
    use ark_ff::PrimeField;
    for b in x.coords() {
        wire::put_u64(w, b.into_bigint().0[0]);
    }
}

fn get_c3(r: &mut Reader<'_>) -> Result<crate::goldilocks::Goldilocks3, WireError> {
    let _s = super::sc("fe");
    const P: u64 = 0xFFFF_FFFF_0000_0001u64;
    let mut cs = [B::from(0u64); 3];
    for c in &mut cs {
        let v = r.u64()?;
        if v >= P {
            return Err(WireError::NonCanonical);
        }
        *c = B::from(v);
    }
    crate::goldilocks::Goldilocks3::from_coords(&cs).ok_or(WireError::NonCanonical)
}

fn put_stack_c3(w: &mut Vec<u8>, s: &crate::fasr_next::ft_stack::StackProof<crate::goldilocks::Goldilocks3>) {
    wire::put_vec(w, &s.roots, |w, [p, q]| {
        put_c3(w, *p);
        put_c3(w, *q);
    });
    wire::put_vec(w, &s.layers, |w, l| {
        wire::put_vec(w, &l.rounds, |w, m| wire::put_vec(w, m.as_slice(), |w, x| put_c3(w, *x)));
        for c in l.children {
            put_c3(w, c);
        }
    });
    wire::put_vec(w, &s.unstack, |w, x| put_c3(w, *x));
}

fn get_stack_c3(
    r: &mut Reader<'_>,
) -> Result<crate::fasr_next::ft_stack::StackProof<crate::goldilocks::Goldilocks3>, WireError> {
    let roots = r.vec(|r| Ok([get_c3(r)?, get_c3(r)?]))?;
    let layers = r.vec(|r| {
        let rounds = r.vec(|r| r.vec(get_c3))?;
        let children = [get_c3(r)?, get_c3(r)?, get_c3(r)?, get_c3(r)?];
        Ok(crate::fasr_next::ft_stack::StackLayer { rounds, children })
    })?;
    let unstack = r.vec(get_c3)?;
    Ok(crate::fasr_next::ft_stack::StackProof { roots, layers, unstack })
}

fn put_ls_rag_c3(w: &mut Vec<u8>, lv: &crate::fasr_next::exp::ExpLsRaggedLevel<crate::goldilocks::Goldilocks3>) {
    put_c3(w, lv.mu_t);
    for &x in &lv.round {
        put_c3(w, x);
    }
    for &x in &lv.children {
        put_c3(w, x);
    }
}

fn get_ls_rag_c3(r: &mut Reader<'_>) -> Result<crate::fasr_next::exp::ExpLsRaggedLevel<crate::goldilocks::Goldilocks3>, WireError> {
    let mu_t = get_c3(r)?;
    let round = [get_c3(r)?, get_c3(r)?, get_c3(r)?, get_c3(r)?];
    let children = [get_c3(r)?, get_c3(r)?, get_c3(r)?];
    Ok(crate::fasr_next::exp::ExpLsRaggedLevel { mu_t, round, children })
}

fn put_ls_split_c3(w: &mut Vec<u8>, lv: &crate::fasr_next::exp::ExpLsSplitLevel<crate::goldilocks::Goldilocks3>) {
    put_c3(w, lv.mu_t);
    for &x in &lv.round {
        put_c3(w, x);
    }
    for &x in &lv.children {
        put_c3(w, x);
    }
}

fn get_ls_split_c3(r: &mut Reader<'_>) -> Result<crate::fasr_next::exp::ExpLsSplitLevel<crate::goldilocks::Goldilocks3>, WireError> {
    let mu_t = get_c3(r)?;
    let round = [get_c3(r)?, get_c3(r)?, get_c3(r)?, get_c3(r)?];
    let children = [get_c3(r)?, get_c3(r)?, get_c3(r)?, get_c3(r)?];
    Ok(crate::fasr_next::exp::ExpLsSplitLevel { mu_t, round, children })
}

fn put_ls_deep_c3(w: &mut Vec<u8>, lv: &crate::fasr_next::exp::ExpLsDeepLevel<crate::goldilocks::Goldilocks3>) {
    put_c3(w, lv.mu_t);
    wire::put_vec(w, &lv.rounds_mid, |w, m| {
        for &x in m {
            put_c3(w, x);
        }
    });
    for &x in &lv.round_last {
        put_c3(w, x);
    }
    for &x in &lv.children {
        put_c3(w, x);
    }
}

fn get_ls_deep_c3(r: &mut Reader<'_>) -> Result<crate::fasr_next::exp::ExpLsDeepLevel<crate::goldilocks::Goldilocks3>, WireError> {
    let mu_t = get_c3(r)?;
    let rounds_mid = r.vec(|r| Ok([get_c3(r)?, get_c3(r)?, get_c3(r)?]))?;
    let round_last = [get_c3(r)?, get_c3(r)?, get_c3(r)?, get_c3(r)?];
    let children = [get_c3(r)?, get_c3(r)?, get_c3(r)?, get_c3(r)?];
    Ok(crate::fasr_next::exp::ExpLsDeepLevel { mu_t, rounds_mid, round_last, children })
}

fn put_ls_pair_c3(w: &mut Vec<u8>, pair: &crate::fasr_next::exp::ExpLsPairMaskedProof<crate::goldilocks::Goldilocks3>) {
    put_c3(w, pair.wit.unit_root[0]);
    put_c3(w, pair.wit.unit_root[1]);
    put_ls_rag_c3(w, &pair.wit.rag_a);
    put_ls_rag_c3(w, &pair.wit.rag_b);
    wire::put_vec(w, &pair.wit.splits, put_ls_split_c3);
    wire::put_vec(w, &pair.wit.groups, |w, g| wire::put_vec(w, g, put_ls_deep_c3));
    put_c3(w, pair.tab.unit_root[0]);
    put_c3(w, pair.tab.unit_root[1]);
    put_ls_rag_c3(w, &pair.tab.rag_a);
    put_ls_rag_c3(w, &pair.tab.rag_b);
    wire::put_vec(w, &pair.tab.deep, put_ls_deep_c3);
}

fn get_ls_pair_c3(r: &mut Reader<'_>) -> Result<crate::fasr_next::exp::ExpLsPairMaskedProof<crate::goldilocks::Goldilocks3>, WireError> {
    let wit = crate::fasr_next::exp::ExpLsWitMaskedProof {
        unit_root: [get_c3(r)?, get_c3(r)?],
        rag_a: get_ls_rag_c3(r)?,
        rag_b: get_ls_rag_c3(r)?,
        splits: r.vec(get_ls_split_c3)?,
        groups: r.vec(|r| r.vec(get_ls_deep_c3))?,
    };
    let tab = crate::fasr_next::exp::ExpLsTabMaskedProof {
        unit_root: [get_c3(r)?, get_c3(r)?],
        rag_a: get_ls_rag_c3(r)?,
        rag_b: get_ls_rag_c3(r)?,
        deep: r.vec(get_ls_deep_c3)?,
    };
    Ok(crate::fasr_next::exp::ExpLsPairMaskedProof { wit, tab })
}

/// Canonical serializer for the exact `0xF6` Den + masked E3 + exp epilogue wire bundle.
/// Emits ZERO unsalted Den hashes and ZERO clear X4/X5 roots/leaves; refuses non-zero
/// `d_b_count`, non-empty `clear_finals`, missing masked X4/X5 pairs, or all-zero salted roots.
pub fn put_v6_den_wire(
    w: &mut Vec<u8>,
    den: &super::v4v::den_p10_c1b::V6LayerDenWire,
) -> Result<(), WireError> {
    if den.db_proof.d_b_count != 0
        || !den.db_proof.clear_finals.is_empty()
        || den.db_proof.main_root == [0u8; 32]
        || den.epi_proof.y_root == [0u8; 32]
    {
        return Err(WireError::BadFraming);
    }
    let ls_lo = den.epi_proof.ls_lo.as_ref().ok_or(WireError::BadFraming)?;
    let ls_hi = den.epi_proof.ls_hi.as_ref().ok_or(WireError::BadFraming)?;
    wire::put_u32(w, u32::from(den.layer));
    wire::put_arr32(w, &den.db_proof.main_root);
    put_stack_c3(w, &den.db_proof.stack);
    wire::put_vec(w, &den.db_proof.e3, |w, [u, c]| {
        put_c3(w, *u);
        put_c3(w, *c);
    });
    wire::put_vec(w, &den.db_proof.req, |w, [u, c]| {
        put_c3(w, *u);
        put_c3(w, *c);
    });
    wire::put_vec(w, &den.db_proof.rounds, |w, m| wire::put_vec(w, m, |w, x| put_c3(w, *x)));
    wire::put_vec(w, &den.db_proof.mask_sum, |w, x| put_c3(w, *x));
    wire::put_vec(w, &den.head_proofs, |w, hp| {
        wire::put_vec(w, &hp.split, |w, x| put_c3(w, *x));
        wire::put_vec(w, &hp.blocks, |w, bp| {
            put_c3(w, bp.mu_t);
            wire::put_vec(w, &bp.rounds, |w, m| wire::put_vec(w, m, |w, x| put_c3(w, *x)));
            for f in bp.masked_finals {
                put_c3(w, f);
            }
            put_c3(w, bp.dclaim[0]);
            put_c3(w, bp.dclaim[1]);
        });
    });
    wire::put_arr32(w, &den.epi_proof.y_root);
    put_ls_pair_c3(w, ls_lo);
    put_ls_pair_c3(w, ls_hi);
    put_c3(w, den.epi_proof.tab_mu_t);
    wire::put_vec(w, &den.epi_proof.tab_rounds, |w, m| wire::put_vec(w, m, |w, x| put_c3(w, *x)));
    Ok(())
}

/// Canonical deserializer for [`V6LayerDenWire`]. Sets `d_b_count = 0` and `clear_finals = []`;
/// refuses all-zero salted commitment roots or non-canonical field limbs.
pub fn get_v6_den_wire(
    r: &mut Reader<'_>,
) -> Result<super::v4v::den_p10_c1b::V6LayerDenWire, WireError> {
    use super::sc;
    let layer_u32 = {
        let _s = sc("layer");
        r.u32()?
    };
    let layer = u16::try_from(layer_u32).map_err(|_| WireError::NonCanonical)?;
    let main_root = {
        let _s = sc("main_root");
        r.arr32()?
    };
    if main_root == [0u8; 32] {
        return Err(WireError::BadFraming);
    }
    let stack = {
        let _s = sc("stack");
        get_stack_c3(r)?
    };
    let e3 = {
        let _s = sc("e3");
        r.vec(|r| Ok([get_c3(r)?, get_c3(r)?]))?
    };
    let req = {
        let _s = sc("req");
        r.vec(|r| Ok([get_c3(r)?, get_c3(r)?]))?
    };
    let rounds = {
        let _s = sc("rounds");
        r.vec(|r| r.vec(get_c3))?
    };
    let mask_sum = {
        let _s = sc("mask_sum");
        r.vec(get_c3)?
    };
    let db_proof = crate::den_stack::DbLayerFoldedProof {
        d_b_count: 0,
        clear_finals: Vec::new(),
        main_root,
        stack,
        e3,
        req,
        rounds,
        mask_sum,
    };
    let head_proofs = {
        let _s = sc("head_proofs");
        r.vec(|r| {
            let split = r.vec(get_c3)?;
            let blocks = r.vec(|r| {
                let mu_t = get_c3(r)?;
                let rounds = r.vec(|r| r.vec(get_c3))?;
                let masked_finals = [
                    get_c3(r)?, get_c3(r)?, get_c3(r)?, get_c3(r)?, get_c3(r)?, get_c3(r)?,
                ];
                let dclaim = {
                    let _s = sc("dclaim");
                    [get_c3(r)?, get_c3(r)?]
                };
                Ok(crate::fasr_next::exp::ExpBlockMaskedProof { mu_t, rounds, masked_finals, dclaim })
            })?;
            Ok(crate::fasr_next::exp::ExpHeadMaskedProof { split, blocks })
        })?
    };
    let y_root = {
        let _s = sc("y_root");
        r.arr32()?
    };
    if y_root == [0u8; 32] {
        return Err(WireError::BadFraming);
    }
    let ls_lo = {
        let _s = sc("ls_lo");
        Some(get_ls_pair_c3(r)?)
    };
    let ls_hi = {
        let _s = sc("ls_hi");
        Some(get_ls_pair_c3(r)?)
    };
    let tab_mu_t = {
        let _s = sc("tab_mu_t");
        get_c3(r)?
    };
    let tab_rounds = {
        let _s = sc("tab_rounds");
        r.vec(|r| r.vec(get_c3))?
    };
    let epi_proof = crate::fasr_next::exp::ExpEpiV6Proof { y_root, ls_lo, ls_hi, tab_mu_t, tab_rounds };
    Ok(super::v4v::den_p10_c1b::V6LayerDenWire { layer, db_proof, head_proofs, epi_proof })
}

/// Exact `0xF6` section writer: omits `FullSection.denoms` entirely (refuses non-empty `denoms`),
/// requires C2' mode-7 (`mask_root.is_some()`), and appends [`V6LayerDenWire`].
pub fn put_full_v6(
    w: &mut Vec<u8>,
    s: &FullSection,
    den: &super::v4v::den_p10_c1b::V6LayerDenWire,
) -> Result<(), WireError> {
    let empty = super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs::default();
    put_full_v6_with_mu_ts(w, s, den, false, &empty)
}

/// [`put_full_v6`] carrying L6 FULL-unit `mu_t`s when `live` is true (0 bytes when false).
pub fn put_full_v6_with_mu_ts(
    w: &mut Vec<u8>,
    s: &FullSection,
    den: &super::v4v::den_p10_c1b::V6LayerDenWire,
    live: bool,
    mu: &super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs,
) -> Result<(), WireError> {
    put_full_v6_with_all_mu_ts(w, s, den, live, false, mu, None)
}

/// B4 exact-`0xF6` section writer: emits `FULL_VERSION_V6_DEN = 9`, `roots`, `layer_v4`,
/// `full_mu_ts` (when `live`), 24 B `x7_fp8_mu_t` (iff `live && x7_live && has_fp8_ip`),
/// `opens`, `main_root`, `mask_root`, `vals`, `opening`, and `V6LayerDenWire`.
pub fn put_full_v6_with_all_mu_ts(
    w: &mut Vec<u8>,
    s: &FullSection,
    den: &super::v4v::den_p10_c1b::V6LayerDenWire,
    live: bool,
    x7_live: bool,
    mu: &super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs,
    x7_fp8_mu: Option<crate::goldilocks::Ext>,
) -> Result<(), WireError> {
    if !s.denoms.is_empty() || !s.hfracs.is_empty() {
        return Err(WireError::BadFraming);
    }
    let c = s.c2p.as_ref().ok_or(WireError::BadFraming)?;
    let mask_root = c.mask_root.as_ref().ok_or(WireError::BadFraming)?;
    wire::put_u32(w, FULL_VERSION_V6_DEN);
    wire::put_vec(w, &s.roots, |w, (id, r)| {
        wire::put_u32(w, *id);
        wire::put_arr32(w, r);
    });
    put_layer_v4(w, &s.proof);
    crate::proof_wire::put_layer_full_mu_ts_at(
        w,
        live,
        s.proof.reqs.len(),
        crate::proof_wire::has_down_ip(&s.proof),
        mu,
    )?;
    if live && x7_live && crate::skel::x7_place::has_fp8_ip(&s.proof) {
        let m = x7_fp8_mu.ok_or(WireError::BadFraming)?;
        crate::skel::x7_place::put_x7_mu_t(w, m);
    }
    wire::put_vec(w, &s.opens, |w, o| o.put(w));
    wire::put_arr32(w, &c.main_root);
    wire::put_arr32(w, mask_root);
    wire::put_vec(w, &c.vals, |w, v| crate::proof_wire::put_es(w, v));
    wire::put_bytes(w, &c.opening);
    put_v6_den_wire(w, den)
}

/// Exact `0xF6` section reader: decodes a `FULL_VERSION_V6_DEN` section with `denoms = []`
/// and refuses any trailing bytes (e.g. appended clear `D_b`, clear DB finals, or `K_b`).
pub fn get_full_v6(
    r: &mut Reader<'_>,
) -> Result<(FullSection, super::v4v::den_p10_c1b::V6LayerDenWire), WireError> {
    let (sec, den, _) = get_full_v6_with_mu_ts(r, false)?;
    Ok((sec, den))
}

/// [`get_full_v6`] carrying L6 FULL-unit `mu_t`s when `live` is true (0 bytes when false),
/// decoding the body after the leading `FULL_VERSION_V6_DEN` version word (for multi-layer containers).
pub fn get_full_v6_body_with_mu_ts(
    r: &mut Reader<'_>,
    live: bool,
) -> Result<
    (
        FullSection,
        super::v4v::den_p10_c1b::V6LayerDenWire,
        super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs,
    ),
    WireError,
> {
    let (sec, den, mu, _) = get_full_v6_body_with_all_mu_ts(r, live, false)?;
    Ok((sec, den, mu))
}

/// B4 exact-`0xF6` section body reader carrying both L6 `full_mu_t` and optional 24 B `x7_fp8_mu_t`
/// (read iff `live && x7_live && has_fp8_ip(&proof)` right after `full_mu_t`).
pub fn get_full_v6_body_with_all_mu_ts(
    r: &mut Reader<'_>,
    live: bool,
    x7_live: bool,
) -> Result<
    (
        FullSection,
        super::v4v::den_p10_c1b::V6LayerDenWire,
        super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs,
        Option<crate::goldilocks::Ext>,
    ),
    WireError,
> {
    use super::sc;
    let roots = {
        let _s = sc("roots");
        r.vec(|r| {
            let id = {
                let _s = sc("id");
                r.u32()?
            };
            let root = {
                let _s = sc("root");
                r.arr32()?
            };
            Ok((id, root))
        })?
    };
    let proof = {
        let _s = sc("layer_v4");
        get_layer_v4(r)?
    };
    let full_mu_t = {
        let _s = sc("full_mu_t");
        crate::proof_wire::get_layer_full_mu_ts_at(r, live, proof.reqs.len(), crate::proof_wire::has_down_ip(&proof))?
    };
    let x7_fp8_mu = if live && x7_live && crate::skel::x7_place::has_fp8_ip(&proof) {
        let _s = sc("x7_fp8_mu_t");
        Some(crate::skel::x7_place::get_x7_mu_t(r)?)
    } else {
        None
    };
    let opens = {
        let _s = sc("opens");
        r.vec(LigeroProofExt::get)?
    };
    let main_root = {
        let _s = sc("c2p_main_root");
        r.arr32()?
    };
    let mask_root = {
        let _s = sc("c2p_mask_root");
        Some(r.arr32()?)
    };
    let vals = {
        let _s = sc("c2p_vals");
        r.vec(super::get_es)?
    };
    let opening = {
        let _s = sc("c2p_opening");
        r.bytes()?
    };
    let c2p = Some(C2pPart { main_root, mask_root, vals, opening });
    let den = {
        let _s = sc("den");
        get_v6_den_wire(r)?
    };
    let sec = FullSection { roots, denoms: Vec::new(), hfracs: Vec::new(), proof, opens, c2p };
    Ok((sec, den, full_mu_t, x7_fp8_mu))
}

/// Container 9 section writer: the [`put_full_v6_with_all_mu_ts`] body, then the layer's
/// `T39bLayerWire` right after the Den wire (`u64` length, canonical `T39B` bytes, same layer).
#[allow(clippy::too_many_arguments)]
pub fn put_full_v6_t39b(
    w: &mut Vec<u8>,
    s: &FullSection,
    den: &super::v4v::den_p10_c1b::V6LayerDenWire,
    live: bool,
    x7_live: bool,
    mu: &super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs,
    x7_fp8_mu: Option<crate::goldilocks::Ext>,
    t39b: &crate::fasr_next::t39b_wire::T39bLayerWire<crate::goldilocks::Ext>,
) -> Result<(), WireError> {
    if t39b.layer != den.layer {
        return Err(WireError::BadFraming);
    }
    let bytes = t39b.encode().map_err(|_| WireError::BadFraming)?;
    put_full_v6_with_all_mu_ts(w, s, den, live, x7_live, mu, x7_fp8_mu)?;
    wire::put_bytes(w, &bytes);
    Ok(())
}

/// Container 9 section body reader: [`get_full_v6_body_with_all_mu_ts`], then the `T39bLayerWire`
/// of the same layer. The container reader runs `check_record_shape(n_layers)` on every layer.
#[allow(clippy::type_complexity)]
pub fn get_full_v6_body_t39b(
    r: &mut Reader<'_>,
    live: bool,
    x7_live: bool,
) -> Result<
    (
        FullSection,
        super::v4v::den_p10_c1b::V6LayerDenWire,
        super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs,
        Option<crate::goldilocks::Ext>,
        crate::fasr_next::t39b_wire::T39bLayerWire<crate::goldilocks::Ext>,
    ),
    WireError,
> {
    let (sec, den, mu, x7) = get_full_v6_body_with_all_mu_ts(r, live, x7_live)?;
    let bytes = {
        let _s = super::sc("t39b");
        r.bytes()?
    };
    let t39b = crate::fasr_next::t39b_wire::T39bLayerWire::<crate::goldilocks::Ext>::decode(&bytes)
        .map_err(|_| WireError::BadFraming)?;
    if t39b.layer != den.layer {
        return Err(WireError::BadFraming);
    }
    Ok((sec, den, mu, x7, t39b))
}

/// [`get_full_v6`] carrying L6 FULL-unit `mu_t`s when `live` is true (0 bytes when false).
pub fn get_full_v6_with_mu_ts(
    r: &mut Reader<'_>,
    live: bool,
) -> Result<
    (
        FullSection,
        super::v4v::den_p10_c1b::V6LayerDenWire,
        super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs,
    ),
    WireError,
> {
    let ver = r.u32()?;
    if ver != FULL_VERSION_V6_DEN {
        return Err(WireError::BadFraming);
    }
    let out = get_full_v6_body_with_mu_ts(r, live)?;
    if !r.is_empty() {
        return Err(WireError::TrailingBytes);
    }
    Ok(out)
}

/// Decoded exact-`0xF6` container 8 (`FORMAT_V4`, `n_g == 1`, per-layer `FULL_VERSION_V6_DEN = 9`).
pub struct F6V6Container {
    pub n_g: u16,
    pub sections: Vec<FullSection>,
    pub den_wires: Vec<super::v4v::den_p10_c1b::V6LayerDenWire>,
    pub full_mu_ts: std::collections::BTreeMap<u32, super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs>,
    pub x7_fp8_mu_ts: std::collections::BTreeMap<u32, crate::goldilocks::Ext>,
    pub model_root: [u8; 32],
    pub boundary_root: [u8; 32],
    pub mask_root: [u8; 32],
    pub end_wire: Vec<u8>,
    /// Container 9: the `T39bLayerWire` of each layer, in layer order (record shape checked).
    pub t39b_wires: Vec<crate::fasr_next::t39b_wire::T39bLayerWire<crate::goldilocks::Ext>>,
}

/// Retired container-8 writer: an exact `0xF6` layer has no clear path without its `T39bLayerWire`,
/// so it refuses ([`crate::fasr_next::t39b_specs::NAME_T39B_WIRE_MISSING`]). Use [`put_f6_v6_t39b_with_mu_ts`].
#[allow(clippy::too_many_arguments)]
pub fn put_f6_v6_refs_with_mu_ts(
    stmt: u8,
    n_g: u16,
    entries: &[&FullSection],
    den_wires: &[&super::v4v::den_p10_c1b::V6LayerDenWire],
    model_root: &[u8; 32],
    boundary_root: &[u8; 32],
    mask_root: &[u8; 32],
    end_wire: &[u8],
    live: bool,
    full_mu_ts: &std::collections::BTreeMap<u32, super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs>,
) -> Result<Vec<u8>, WireError> {
    let _ = (stmt, n_g, entries, den_wires, model_root, boundary_root, mask_root, end_wire, live, full_mu_ts);
    crate::fasr_next::t39b_specs::note_refusal(crate::fasr_next::t39b_specs::NAME_T39B_WIRE_MISSING);
    Err(WireError::BadFraming)
}

/// Retired container-8 writer (see [`put_f6_v6_refs_with_mu_ts`]). Use [`put_f6_v6_t39b`].
#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub fn put_f6_v6_refs_with_all_mu_ts(
    stmt: u8,
    n_g: u16,
    entries: &[&FullSection],
    den_wires: &[&super::v4v::den_p10_c1b::V6LayerDenWire],
    model_root: &[u8; 32],
    boundary_root: &[u8; 32],
    mask_root: &[u8; 32],
    end_wire: &[u8],
    live: bool,
    full_mu_ts: &std::collections::BTreeMap<u32, super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs>,
    x7_fp8_mu_ts: &std::collections::BTreeMap<u32, crate::goldilocks::Ext>,
) -> Result<Vec<u8>, WireError> {
    let _ = (stmt, n_g, entries, den_wires, model_root, boundary_root, mask_root, end_wire, live);
    let _ = (full_mu_ts, x7_fp8_mu_ts);
    crate::fasr_next::t39b_specs::note_refusal(crate::fasr_next::t39b_specs::NAME_T39B_WIRE_MISSING);
    Err(WireError::BadFraming)
}

/// Exact `0xF6` container-9 writer: [`put_f6_v6_t39b`], taking any required X7 Fp8 `mu_t` via
/// `take_prover_x7_mu_t(l, CodeTy::Fp8)` when `live && x7_place_live(stmt) && has_fp8_ip(&s.proof)`.
#[allow(clippy::too_many_arguments)]
pub fn put_f6_v6_t39b_with_mu_ts(
    stmt: u8,
    n_g: u16,
    entries: &[&FullSection],
    den_wires: &[&super::v4v::den_p10_c1b::V6LayerDenWire],
    t39b_wires: &[&crate::fasr_next::t39b_wire::T39bLayerWire<crate::goldilocks::Ext>],
    model_root: &[u8; 32],
    boundary_root: &[u8; 32],
    mask_root: &[u8; 32],
    end_wire: &[u8],
    live: bool,
    full_mu_ts: &std::collections::BTreeMap<u32, super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs>,
) -> Result<Vec<u8>, WireError> {
    let x7_live = live && crate::skel::x7_place::x7_place_live(stmt);
    let mut x7_fp8_mu_ts = std::collections::BTreeMap::new();
    if x7_live {
        for (l, s) in entries.iter().enumerate() {
            if crate::skel::x7_place::has_fp8_ip(&s.proof) {
                let fp8_mu = crate::skel::x7_place::take_prover_x7_mu_t(
                    l as u32,
                    crate::class_a_v6::CodeTy::Fp8,
                )
                .ok_or(WireError::BadFraming)?;
                x7_fp8_mu_ts.insert(l as u32, fp8_mu);
            }
        }
    }
    put_f6_v6_t39b(
        stmt,
        n_g,
        entries,
        den_wires,
        t39b_wires,
        model_root,
        boundary_root,
        mask_root,
        end_wire,
        live,
        full_mu_ts,
        &x7_fp8_mu_ts,
    )
}

/// Exact `0xF6` container-9 writer taking an explicit `x7_fp8_mu_ts` map (refuses missing `mu_t`
/// when `live && x7_place_live(stmt) && has_fp8_ip`, and refuses extraneous keys in `x7_fp8_mu_ts`).
/// Every layer carries its `T39bLayerWire` beside the Den wire ([`put_full_v6_t39b`]); a wire of the
/// wrong layer or outside the record shape of `entries.len()` layers is refused before any byte.
#[allow(clippy::too_many_arguments)]
pub fn put_f6_v6_t39b(
    stmt: u8,
    n_g: u16,
    entries: &[&FullSection],
    den_wires: &[&super::v4v::den_p10_c1b::V6LayerDenWire],
    t39b_wires: &[&crate::fasr_next::t39b_wire::T39bLayerWire<crate::goldilocks::Ext>],
    model_root: &[u8; 32],
    boundary_root: &[u8; 32],
    mask_root: &[u8; 32],
    end_wire: &[u8],
    live: bool,
    full_mu_ts: &std::collections::BTreeMap<u32, super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs>,
    x7_fp8_mu_ts: &std::collections::BTreeMap<u32, crate::goldilocks::Ext>,
) -> Result<Vec<u8>, WireError> {
    if !zkml_verifier::fasr_next::is_v6zk(stmt)
        || n_g != 1
        || entries.is_empty()
        || entries.len() != den_wires.len()
        || entries.len() != t39b_wires.len()
        || *mask_root == [0u8; 32]
    {
        return Err(WireError::BadFraming);
    }
    for (l, t) in t39b_wires.iter().enumerate() {
        if usize::from(t.layer) != l || t.check_record_shape_at(stmt, entries.len()).is_err() {
            return Err(WireError::BadFraming);
        }
    }
    let x7_live = live && crate::skel::x7_place::x7_place_live(stmt);
    // Refuse extra x7_fp8_mu_ts entries for layers that do not carry an X7 Fp8 IP.
    for &l in x7_fp8_mu_ts.keys() {
        let Some(s) = entries.get(l as usize) else {
            return Err(WireError::BadFraming);
        };
        if !(x7_live && crate::skel::x7_place::has_fp8_ip(&s.proof)) {
            return Err(WireError::BadFraming);
        }
    }
    let empty = super::v4v::msc_ds::p13_receivers::full_units::LayerFullMuTs::default();
    let mut w = Vec::new();
    wire::put_u32(&mut w, super::v4v::FORMAT_V4);
    wire::put_u64(&mut w, entries.len() as u64);
    w.extend_from_slice(&n_g.to_le_bytes());
    for (l, ((s, den), t39b)) in entries.iter().zip(den_wires.iter()).zip(t39b_wires.iter()).enumerate() {
        if usize::from(den.layer) != l {
            return Err(WireError::BadFraming);
        }
        wire::put_u32(&mut w, l as u32);
        let mu = full_mu_ts.get(&(l as u32)).unwrap_or(&empty);
        let x7_mu = x7_fp8_mu_ts.get(&(l as u32)).copied();
        put_full_v6_t39b(&mut w, s, den, live, x7_live, mu, x7_mu, t39b)?;
    }
    w.extend_from_slice(model_root);
    w.extend_from_slice(boundary_root);
    w.extend_from_slice(mask_root);
    wire::put_u64(&mut w, end_wire.len() as u64);
    w.extend_from_slice(end_wire);
    Ok(w)
}

/// Retired container-8 reader: refuses by [`crate::fasr_next::t39b_specs::NAME_T39B_WIRE_MISSING`]
/// (no exact `0xF6` layer verifies without its `T39bLayerWire`). Use [`parse_f6_v6_t39b`].
pub fn parse_f6_v6_with_mu_ts(
    stmt: u8,
    bytes: &[u8],
    live: bool,
) -> Result<F6V6Container, super::v4v::Refused> {
    let _ = (stmt, bytes, live);
    crate::fasr_next::t39b_specs::note_refusal(crate::fasr_next::t39b_specs::NAME_T39B_WIRE_MISSING);
    Err(super::v4v::Refused {
        site: super::v4v::V4Site::Shape,
        why: format!("{}: container 8 reader without T39bLayerWire", crate::fasr_next::t39b_specs::NAME_T39B_WIRE_MISSING),
    })
}

/// Exact `0xF6` container-9 reader (`T38-3`, `T38-4`, `T38-11`, `B4`): pins `stmt == 0xF6` and `n_g == 1`,
/// requires `FULL_VERSION_V6_DEN = 9` per layer (refusing legacy containers with [`NAME_F6_CONTAINER`]),
/// decodes `x7_fp8_mu_ts` and each layer's `T39bLayerWire` ([`get_full_v6_body_t39b`], then
/// `check_record_shape(count)`), and refuses non-zero trailing bytes or empty layers.
pub fn parse_f6_v6_t39b(
    stmt: u8,
    bytes: &[u8],
    live: bool,
) -> Result<F6V6Container, super::v4v::Refused> {
    use super::v4v::{den_p10_c1b, Refused, V4Site, FORMAT_V4};
    if !zkml_verifier::fasr_next::is_v6zk(stmt) {
        return Err(Refused {
            site: V4Site::Statement,
            why: "parse_f6_v6_t39b requires exact 0xF6".into(),
        });
    }
    let x7_live = live && crate::skel::x7_place::x7_place_live(stmt);
    let bad = |e: WireError| Refused { site: V4Site::Input, why: format!("0xF6 container 8 decode: {e:?}") };
    let mut r = Reader::new(bytes);
    if r.u32().map_err(bad)? != FORMAT_V4 {
        return Err(Refused { site: V4Site::Input, why: "0xF6 container 8: bad FORMAT_V4 magic".into() });
    }
    let count = r.u64().map_err(bad)?;
    if count == 0 || count > u64::from(den_p10_c1b::MAX_LAYERS_V6) {
        return Err(Refused { site: V4Site::Statement, why: format!("0xF6 container 8: bad layer count {count}") });
    }
    let ng_bytes = r.take(2).map_err(bad)?;
    let n_g = u16::from_le_bytes([ng_bytes[0], ng_bytes[1]]);
    den_p10_c1b::check_v6_stmt_n_g(stmt, n_g)?;
    let mut sections = Vec::with_capacity(count as usize);
    let mut den_wires = Vec::with_capacity(count as usize);
    let mut full_mu_ts = std::collections::BTreeMap::new();
    let mut x7_fp8_mu_ts = std::collections::BTreeMap::new();
    let mut t39b_wires = Vec::with_capacity(count as usize);
    for want in 0..(count as u32) {
        if r.u32().map_err(bad)? != want {
            return Err(Refused { site: V4Site::Input, why: format!("0xF6 container 8: bad layer order at {want}") });
        }
        let ver = r.u32().map_err(bad)?;
        if ver != FULL_VERSION_V6_DEN {
            return Err(Refused {
                site: V4Site::Shape,
                why: format!("{NAME_F6_CONTAINER}: layer {want} entry format {ver}"),
            });
        }
        let (sec, den, mu, x7_mu, t39b) = get_full_v6_body_t39b(&mut r, live, x7_live).map_err(|e| Refused {
            site: V4Site::Input,
            why: format!("{}: layer {want} section or T39b wire undecodable: {e:?}", crate::fasr_next::t39b_specs::NAME_T39B_WIRE_MISSING),
        })?;
        if let Err(e) = t39b.check_record_shape_at(stmt, count as usize) {
            return Err(Refused { site: V4Site::Shape, why: format!("{}: layer {want}", e.name()) });
        }
        t39b_wires.push(t39b);
        if u32::from(den.layer) != want {
            return Err(Refused {
                site: V4Site::Input,
                why: format!("0xF6 container 8: V6LayerDenWire layer {} != {want}", den.layer),
            });
        }
        let Some(c2p) = sec.c2p.as_ref() else {
            return Err(Refused {
                site: V4Site::Input,
                why: format!("{NAME_F6_ROOT}: layer {want} has no c2p part"),
            });
        };
        if c2p.main_root == [0u8; 32] {
            return Err(Refused {
                site: V4Site::Input,
                why: format!("{NAME_F6_ROOT}: layer {want} zero c2p.main_root"),
            });
        }
        if c2p.mask_root.is_none_or(|m| m == [0u8; 32]) {
            return Err(Refused {
                site: V4Site::Input,
                why: format!("{NAME_F6_ROOT}: layer {want} zero or absent c2p.mask_root"),
            });
        }
        if c2p.main_root != den.db_proof.main_root {
            return Err(Refused {
                site: V4Site::Input,
                why: format!("{NAME_F6_ROOT}: layer {want} c2p.main_root != den.db_proof.main_root"),
            });
        }
        sections.push(sec);
        den_wires.push(den);
        if live {
            full_mu_ts.insert(want, mu);
        }
        if let Some(m) = x7_mu {
            x7_fp8_mu_ts.insert(want, m);
        }
    }
    let model_root = r.arr32().map_err(bad)?;
    let boundary_root = r.arr32().map_err(bad)?;
    let mask_root = r.arr32().map_err(bad)?;
    if mask_root == [0u8; 32] {
        return Err(Refused { site: V4Site::Input, why: "0xF6 container 8: zero O_end mask_root".into() });
    }
    if model_root == [0u8; 32] {
        return Err(Refused { site: V4Site::Input, why: format!("{NAME_F6_ROOT}: zero model_root") });
    }
    if boundary_root == [0u8; 32] {
        return Err(Refused { site: V4Site::Input, why: format!("{NAME_F6_ROOT}: zero boundary_root") });
    }
    let n = r.u64().map_err(bad)?;
    if n > r.remaining() as u64 {
        return Err(Refused { site: V4Site::Input, why: "0xF6 container 8: truncated end_wire".into() });
    }
    let end_wire = r.take(n as usize).map_err(bad)?.to_vec();
    if !r.is_empty() {
        return Err(Refused { site: V4Site::Input, why: "0xF6 container 8: trailing bytes after end_wire".into() });
    }
    Ok(F6V6Container {
        n_g,
        sections,
        den_wires,
        full_mu_ts,
        x7_fp8_mu_ts,
        model_root,
        boundary_root,
        mask_root,
        end_wire,
        t39b_wires,
    })
}

/// Production `0xF6` layer verifier driver (`T38-4`, `T38-5`, `T38-9`, `T38-10`, `T38-11`, `B5`):
/// derives `av_claims` from `av_mm_claims`, reads `y_root` strictly from wire
/// `wire.epi_proof.y_root` (no external `expected_y_root` parameter), applies strict 1-reader
/// `R-E5` basis change on `e5_consumers` and folds Den requant pads into consumers, enforces real
/// per-slot H-7 / `want.2` and `n_g == 1`, and stages all closing claims + `y_root` into `V4Verifier`.
pub fn verify_v6_layer_driver<F, H>(
    v: &mut super::v4v::V4Verifier,
    inp: &super::v4v::den_p10_c1b::LayerDenV6WireInput<'_>,
    ch: &mut F,
    after: H,
) -> Result<super::v4v::den_p10_c1b::LayerDenV6Accepted, super::v4v::Refused>
where
    F: crate::fasr_next::fs::FsChain,
    H: FnMut(
        usize,
        usize,
        &EvalClaim<crate::goldilocks::Goldilocks3>,
        &[(u32, crate::goldilocks::Goldilocks3)],
        &mut dyn crate::fasr_next::fs::FsChain,
    ) -> Option<()>,
{
    super::v4v::den_p10_c1b::verify_composed_layer_v6_from_wire_and_stage(v, inp, ch, after)
}

/// B1 unified-`R-ORDER` production `0xF6` layer verifier driver passing `unified_epi` from
/// `LayerV::finish` (zero duplicate `LS_BATCH`/`LS_ROOT`/`LS_GAMMA` draws; enforces
/// `wire.epi_proof.y_root == pr.exp.epi.y_lo_root`).
pub fn verify_v6_layer_driver_unified<F, H>(
    v: &mut super::v4v::V4Verifier,
    inp: &super::v4v::den_p10_c1b::LayerDenV6WireInput<'_>,
    unified_epi: Option<crate::fasr_next::exp::V6EpiUnifiedInputs<'_, crate::goldilocks::Goldilocks3>>,
    ch: &mut F,
    after: H,
) -> Result<super::v4v::den_p10_c1b::LayerDenV6Accepted, super::v4v::Refused>
where
    F: crate::fasr_next::fs::FsChain,
    H: FnMut(
        usize,
        usize,
        &EvalClaim<crate::goldilocks::Goldilocks3>,
        &[(u32, crate::goldilocks::Goldilocks3)],
        &mut dyn crate::fasr_next::fs::FsChain,
    ) -> Option<()>,
{
    super::v4v::den_p10_c1b::verify_composed_layer_v6_from_wire_and_stage_unified(
        v,
        inp,
        unified_epi,
        ch,
        after,
    )
}

/// Refusal name: an exact `0xF6` layer reaches its finish with no Den inputs.
pub const NAME_DEN_INPUTS_V6: &str = "0xF6 Den driver: no verifier-derived av_mm inputs for the layer";

/// Verifier-derived `0xF6` Den inputs of 1 layer: per head its staged Phase B and
/// `av` matmul claim `(r_out, a, r_t)`, the E5 score consumers and the Den pad consumers.
#[derive(Clone, Debug, Default)]
pub struct V6DenInputs {
    pub heads: Vec<super::v4v::den_p10_c1b::V6StagedHead>,
    pub e5_consumers: Vec<super::v4v::den_p10_c1b::E5ScoreConsumerSpec>,
    pub req_pad_consumers: Vec<super::v4v::den_p10_c1b::DenReqPadConsumerSpec>,
}

thread_local! {
    static V6_STAGE: std::cell::RefCell<Option<(u32, Vec<super::v4v::den_p10_c1b::V6StagedHead>)>> =
        const { std::cell::RefCell::new(None) };
}

/// Exact `0xF6`: hand layer `l`'s staged heads from its `LayerV` to its Den step.
fn put_v6_stage(l: u32, heads: Vec<crate::fasr_next::cast_exact::V6HeadStage>) {
    let heads = heads.into_iter().map(|s| (s.pb, s.av)).collect();
    V6_STAGE.with(|c| *c.borrow_mut() = Some((l, heads)));
}

/// Take the staged heads of layer `l` (any other stage is dropped).
fn take_v6_stage(l: u32) -> Option<Vec<super::v4v::den_p10_c1b::V6StagedHead>> {
    V6_STAGE.with(|c| c.borrow_mut().take()).filter(|s| s.0 == l).map(|s| s.1)
}

/// The statement half of a `0xF6` layer's Den input, and its C2' main root.
#[derive(Clone, Copy)]
pub struct V6DenLayout<'a> {
    pub shape: &'a super::v4v::den_p10_c1b::DenShape,
    pub reg: super::v4v::den_p10_c1b::DenRegistry,
    pub ex: &'a ExpLayer,
    pub map: &'a super::c2p_map::LayerMap,
    pub log_n: u32,
    pub out_frac: u32,
    pub main_root: [u8; 32],
}

/// Exact `0xF6`: layer `l`'s Den core (DB closing form A1, E3/DB bind, exp
/// epilogue tail, E5, pads) on `ch` right before `V4Verifier::finish`, which
/// then opens the Den bundle with the staged T39b claims merged in. Inert at
/// every other statement byte.
pub fn v6_den_before_finish<F: FsChain>(
    v: &mut super::v4v::V4Verifier,
    l: u32,
    lay: &V6DenLayout<'_>,
    inputs: Option<V6DenInputs>,
    unified_epi: Option<crate::fasr_next::exp::V6EpiUnifiedInputs<'_, crate::goldilocks::Goldilocks3>>,
    ch: &mut F,
) -> Result<(), super::v4v::Refused> {
    use super::v4v::{den_p10_c1b as den, Refused, V4Site};
    if !zkml_verifier::fasr_next::is_v6zk(v.st.sv.stmt_version) {
        return Ok(());
    }
    let Some(wire) = v.take_den_wire(l) else {
        return Err(Refused { site: V4Site::Input, why: format!("{}: layer {l} has no Den wire at its finish", den::NAME_DEN_MISSING_V6) });
    };
    let Some(V6DenInputs { heads, e5_consumers, req_pad_consumers }) = inputs else {
        return Err(Refused { site: V4Site::Input, why: format!("{NAME_DEN_INPUTS_V6}: layer {l}") });
    };
    let inp = lay.core_input(l, &wire, &e5_consumers, &req_pad_consumers);
    den::v6_den_core_and_stage(v, &inp, heads, unified_epi, ch)?;
    Ok(())
}

impl V6DenLayout<'_> {
    /// The Den core input of layer `l` from this layout, its Den wire and consumers.
    pub fn core_input<'b>(
        &'b self,
        l: u32,
        wire: &'b super::v4v::den_p10_c1b::V6LayerDenWire,
        e5_consumers: &'b [super::v4v::den_p10_c1b::E5ScoreConsumerSpec],
        req_pad_consumers: &'b [super::v4v::den_p10_c1b::DenReqPadConsumerSpec],
    ) -> super::v4v::den_p10_c1b::V6DenCoreInput<'b> {
        super::v4v::den_p10_c1b::V6DenCoreInput {
            layer: l,
            shape: self.shape,
            reg: self.reg,
            ex: self.ex,
            map: self.map,
            log_n: self.log_n,
            out_frac: self.out_frac,
            expected_main_root: &self.main_root,
            wire,
            e5_consumers,
            req_pad_consumers,
        }
    }
}

/// Exact `0xF6`: the Den core of the layer of `st` off any verifier (the prover
/// replay): `heads` staged by its `LayerV`, `e5` from the prover's closings.
/// Returns the accepted Den bundle.
pub fn v6_den_core_of_layer<F: FsChain>(
    st: &LayerStmt,
    main_root: [u8; 32],
    wire: &super::v4v::den_p10_c1b::V6LayerDenWire,
    inputs: V6DenInputs,
    ch: &mut F,
) -> Result<super::v4v::den_p10_c1b::LayerDenV6Accepted, String> {
    if !zkml_verifier::fasr_next::is_v6zk(st.version) {
        return Err(format!("{NAME_DEN_INPUTS_V6}: v6_den_core_of_layer off exact 0xF6"));
    }
    let l = u32::from(st.layer);
    let V6DenInputs { heads, e5_consumers, req_pad_consumers } = inputs;
    with_v6_den_layout(st, main_root, |lay, unified| {
        let inp = lay.core_input(l, wire, &e5_consumers, &req_pad_consumers);
        super::v4v::den_p10_c1b::v6_den_core(st.version, 1, &inp, heads, unified, ch).map_err(|r| r.why)
    })
}

/// [`v6_den_before_finish`] for the layer of `st` on its guarded `C_l`: the
/// layout from the statement, the heads staged by `v_finish`, the E5 consumers
/// of the layer's closings, the epilogue capture of `LayerV::finish`.
fn v6_den_layer<F: FsChain>(st: &LayerStmt, main_root: [u8; 32], ch: &mut F) -> Result<(), String> {
    use super::v4v::den_p10_c1b as den;
    if !zkml_verifier::fasr_next::is_v6zk(st.version) {
        return Ok(());
    }
    let l = u32::from(st.layer);
    let heads = take_v6_stage(l);
    with_v6_den_layout(st, main_root, |lay, unified| {
        let inputs = match heads {
            Some(heads) => {
                let nb = lay.ex.blocks().len();
                let e5_consumers = den::e5_consumers_of_layer(l, lay.log_n, lay.shape.heads, nb).map_err(|r| r.why)?;
                Some(V6DenInputs { heads, e5_consumers, req_pad_consumers: Vec::new() })
            }
            None => None,
        };
        super::v4drv::with(|v| v6_den_before_finish(v, l, lay, inputs, unified, ch))
            .ok_or_else(|| super::v4drv::refusal().map_or_else(|| "refused".to_string(), |r| r.line()))
    })
}

/// Exact `0xF6`: the Den layout of the layer of `st` (C2' main root
/// `main_root`) and the epilogue capture of its `LayerV::finish`, handed to `f`.
fn with_v6_den_layout<R>(
    st: &LayerStmt,
    main_root: [u8; 32],
    f: impl FnOnce(
        &V6DenLayout<'_>,
        Option<crate::fasr_next::exp::V6EpiUnifiedInputs<'_, crate::goldilocks::Goldilocks3>>,
    ) -> Result<R, String>,
) -> Result<R, String> {
    let l = u32::from(st.layer);
    let ex = st.exp.as_ref().ok_or_else(|| format!("{NAME_DEN_INPUTS_V6}: layer {l} has no exp statement"))?;
    let (map, log_n, _) = c2p_main(st);
    let (shape, reg) = crate::fasr_next::t39b_specs::den_layout(st, &map, log_n)?;
    let out_frac = match st.reqs.split_first() {
        Some((r, rest)) if rest.iter().all(|x| x.p.out_frac == r.p.out_frac) => r.p.out_frac,
        _ => return Err(format!("{NAME_DEN_INPUTS_V6}: layer {l} has no single requant out_frac")),
    };
    let cap = crate::fasr_next::cast_exact::take_last_v6_epi_capture().filter(|c| c.layer == st.layer);
    let w3 = |w: &[u64; 3]| crate::goldilocks::Goldilocks3::new(B::from(w[0]), B::from(w[1]), B::from(w[2]));
    let to_e = |ws: &[[u64; 3]]| ws.iter().map(w3).collect::<Vec<_>>();
    let (b_lo, b_hi) = cap.as_ref().map_or((Vec::new(), Vec::new()), |c| (to_e(&c.beta_lo), to_e(&c.beta_hi)));
    let unified = cap.as_ref().map(|c| crate::fasr_next::exp::V6EpiUnifiedInputs {
        beta_lo: &b_lo,
        beta_hi: &b_hi,
        gamma_ls: w3(&c.gamma_ls),
        x3_root: c.x3_root,
    });
    let lay = V6DenLayout { shape: &shape, reg, ex, map: &map, log_n, out_frac, main_root };
    f(&lay, unified)
}

// ---- C2' (S2 dev step): the phase-1 columns in 1 main commitment

/// P2 frame id of the C2' main commitment (the shared core owns the value).
pub use crate::fasr_next::cast_exact::C2P_MAIN_ID;

/// Is `id` a phase-1 stack (main commitment), not a `Y` commitment?
pub fn is_main(id: CommitId) -> bool {
    !matches!(id, CommitId::Y(_) | CommitId::YLo | CommitId::YHi)
}

/// The slot map and the main commitment's shape `(log_n, log_m)`, from the
/// statement only (test shapes until the whole layer is in main).
pub fn c2p_main(st: &LayerStmt) -> (super::c2p_map::LayerMap, u32, u32) {
    let map = super::c2p_map::layer_map(st, <E as ChallengeField>::DEGREE);
    let log_n = map.main.log_n.max(1);
    (map, log_n, log_n.min(6))
}

/// Cells used by C2' `Y` commitment `oracle` ([`LayerStmt::c2p_layout`]).
pub fn c2p_y_cells(st: &LayerStmt, oracle: u8) -> u64 {
    let lay = st.c2p_layout(oracle, <E as ChallengeField>::DEGREE);
    lay.iter().map(|s| s.offset + (1u64 << s.log_size)).max().unwrap_or(0)
}

/// The layer's C2' commitments `(oracle, log_n, log_m)` in commitment order,
/// from the statement only: main at [`c2p_main`], cast `Y` and exp `Y` at
/// the settled shapes (zero cells above the used ones); a `Y` commitment with
/// no column is absent. Refused if a `Y` commitment outgrows its shape.
pub fn c2p_shapes(st: &LayerStmt) -> Result<Vec<(u8, u32, u32)>, String> {
    use crate::fasr_next::c2p_verify::Statement;
    let (_, log_n, log_m) = c2p_main(st);
    let mut v = vec![(crate::fasr_next::cast_exact::C2P_MAIN, log_n, log_m)];
    for sh in Statement::settled(u32::from(st.layer), false, false).shapes.iter().skip(1) {
        let o = u8::try_from(sh.oracle).map_err(|_| "C2' oracle id".to_string())?;
        let used = c2p_y_cells(st, o);
        if used == 0 {
            continue;
        }
        if used > 1u64 << sh.log_n {
            return Err(format!("C2' oracle {o}: {used} cells do not fit 2^{}", sh.log_n));
        }
        v.push((o, sh.log_n, sh.log_m));
    }
    Ok(v)
}

pub const H1K3_MIN_ELL: u32 = 25;

/// Refuse a hiding C2' opening outside its lemma, before any transcript event.
pub fn c2p_hiding_floor(shapes: &[(u8, u32, u32)], mode: u8) -> Result<(), String> {
    c2p_hiding_floor_at(shapes, mode, super::stmt_version())
}

/// Refusal of every C2' mode but 7 at exact 0xF6 (the name of `statement_v14::NAME_MODE_V6ZK`).
pub fn c2p_mode_v6zk_refusal(mode: u8) -> String {
    format!("{}: mode {mode}", zkml_verifier::statement_v14::NAME_MODE_V6ZK)
}

/// Refusal name of a pad-coefficient count disagreeing with the independent CC-07 pad policy table.
pub const NAME_PAD_POLICY_MISMATCH: &str = "CC-07 pad count disagrees with independent pad-policy table";

// Compile-time cross-check between `zkml_verifier::registration_v4::v6zk::LP_V6`, PCS constants,
// and `pad_policy::PAD_FLOOR_E` (independent of `c2p_verify::verify::pad_coeffs_of`).
const _: () = {
    let model_from_lp: u64 = 1u64 << zkml_verifier::registration_v4::v6zk::LP_V6;
    assert!(model_from_lp == crate::fasr_next::c2p::pcs::ZK_PAD_COEFFS_MODEL as u64);
    assert!(
        crate::fasr_next::c2p::pcs::ZK_PAD_COEFFS_E as u64
            == crate::fasr_next::c2p_verify::pad_policy::PAD_FLOOR_E
    );
};

/// CC-07 independent constant pad-policy lookup table for `(mode, oracle)`, pinned to
/// `zkml_verifier::registration_v4::v6zk::LP_V6` (`2^19` for `ORACLE_MODEL`) and the PCS-side
/// constants (`c2p::pcs::ZK_PAD_COEFFS_E` / `ZK_PAD_COEFFS_MODEL` / `ZK_PAD_COEFFS`) rather than
/// `c2p_verify::verify::pad_coeffs_of`. Mutating `pad_coeffs_of` therefore causes
/// [`c2p_pad_check_at`] and [`c2p_hiding_floor_at`] to refuse by name instead of self-comparing.
pub const fn independent_pad_coeffs_for(mode: u8, oracle: u32) -> Option<u64> {
    use crate::fasr_next::c2p::pcs::{ORACLE_MODEL, ZK_PAD_COEFFS, ZK_PAD_COEFFS_E};
    use crate::fasr_next::c2p_verify::verify::{MODE_H1, MODE_H1K3E, MODE_OPEN, MODE_SALTED};
    const MODEL_PADS: u64 = 1u64 << zkml_verifier::registration_v4::v6zk::LP_V6;
    match mode {
        MODE_OPEN | MODE_SALTED => Some(0),
        MODE_H1 => Some(ZK_PAD_COEFFS as u64),
        MODE_H1K3E => {
            if oracle == ORACLE_MODEL {
                Some(MODEL_PADS)
            } else {
                Some(ZK_PAD_COEFFS_E as u64)
            }
        }
        _ => None,
    }
}

/// Core of [`c2p_pad_check_at`] with explicit verifier-derived count `derived` so unit tests can
/// directly simulate a mutated `pad_coeffs_of` and verify named refusal.
pub(crate) fn c2p_pad_check_with_derived(
    sv: u8,
    mode: u8,
    oracle: u32,
    pad_coeffs: u64,
    derived: u64,
) -> Result<(), String> {
    use crate::fasr_next::c2p_verify::{pad_policy, verify::MODE_H1K3E};
    if !zkml_verifier::fasr_next::is_v6zk(sv) {
        return Ok(());
    }
    if mode != MODE_H1K3E {
        return Err(c2p_mode_v6zk_refusal(mode));
    }
    pad_policy::check(mode, oracle, pad_coeffs).map_err(str::to_string)?;
    let policy = independent_pad_coeffs_for(mode, oracle)
        .ok_or_else(|| format!("{NAME_PAD_POLICY_MISMATCH}: unknown mode {mode} (oracle {oracle})"))?;
    if pad_coeffs != policy {
        return Err(format!(
            "{NAME_PAD_POLICY_MISMATCH}: pad count {pad_coeffs} differs from policy {policy} at statement {sv:#04x} (oracle {oracle})"
        ));
    }
    pad_policy::check(mode, oracle, derived).map_err(str::to_string)?;
    if pad_coeffs != derived {
        return Err(format!(
            "{NAME_PAD_POLICY_MISMATCH}: pad count {pad_coeffs} differs from the derived {derived} at statement {sv:#04x} (oracle {oracle})"
        ));
    }
    Ok(())
}

/// Pad policy of 1 data oracle at statement version `sv` (S0b-Z Z1, Q2-9, CC-07). At `0xF6`/`0xF7`
/// the mode must be 7 and `pad_coeffs` must match BOTH the independent pad-policy table
/// ([`independent_pad_coeffs_for`]: `2,048` per data row, `2^19` for `ORACLE_MODEL`) AND the
/// verifier-derived `pad_coeffs_of(mode, oracle)`: 256 (mode 3), 512, and any mutated count are
/// refused here by name. At every other byte it is inert: the `0x04`, `0xF4` and `0xF5` goldens
/// keep their pad counts (`pad_policy::check` keeps its own call in `schedule_in`).
pub fn c2p_pad_check_at(sv: u8, mode: u8, oracle: u32, pad_coeffs: u64) -> Result<(), String> {
    let derived = crate::fasr_next::c2p_verify::verify::pad_coeffs_of(mode, oracle);
    c2p_pad_check_with_derived(sv, mode, oracle, pad_coeffs, derived)
}

/// [`c2p_hiding_floor`] at statement version `sv`: at 4 only modes 0 and 7
/// (mode 7 for `19 <= n <= 25`, spec 10.21 and 11.1); before 4 modes 0 and 3.
/// Exact `0xF6`/`0xF7` (S0b-Z Z1, CC-07): mode 7 only, checked against the independent pad-policy
/// table on every data oracle; modes 0 and 3 are refused before any other arm runs.
pub fn c2p_hiding_floor_at(shapes: &[(u8, u32, u32)], mode: u8, sv: u8) -> Result<(), String> {
    use crate::fasr_next::c2p::pcs::{ZK_E_MIN_ELL, ZK_MAX_ELL};
    use crate::fasr_next::c2p_verify::verify::{MODE_H1, MODE_H1K3E, MODE_OPEN, MODE_SALTED};
    if zkml_verifier::fasr_next::is_v6zk(sv) {
        if mode != MODE_H1K3E {
            return Err(c2p_mode_v6zk_refusal(mode));
        }
        for &(o, _, _) in shapes {
            let want = independent_pad_coeffs_for(mode, u32::from(o)).ok_or_else(|| {
                format!("{NAME_PAD_POLICY_MISMATCH}: unknown mode {mode} (oracle {o})")
            })?;
            c2p_pad_check_at(sv, mode, u32::from(o), want)?;
        }
    }
    let ell = shapes.iter().map(|s| s.1.saturating_sub(s.2)).max().unwrap_or(0);
    let v4 = zkml_verifier::fasr_next::base_version(sv) == zkml_verifier::fasr_next::STMT_V4;
    match mode {
        MODE_OPEN => Ok(()),
        MODE_SALTED | MODE_H1 if v4 => Err(format!("mode {mode} at statement version 4")),
        MODE_H1 if ell >= H1K3_MIN_ELL => Ok(()),
        MODE_H1 => Err(format!("hiding opening below the H1-K3 floor: n = ell_max = {ell} < {H1K3_MIN_ELL}")),
        MODE_H1K3E if v4 && ell < ZK_E_MIN_ELL => {
            Err(format!("hiding opening below the H1-K3E floor: n = ell_max = {ell} < {ZK_E_MIN_ELL}"))
        }
        MODE_H1K3E if v4 && ell > ZK_MAX_ELL => {
            Err(format!("hiding opening above the H1-K3E ceiling: n = ell_max = {ell} > {ZK_MAX_ELL}"))
        }
        MODE_H1K3E if v4 => Ok(()),
        m => Err(format!("C2' mode {m} is not taken by the full layer at statement version {sv}")),
    }
}

/// The C2' verifier statement of the layer's commitments (auditor side).
pub fn c2p_statement(
    layer: u16,
    shapes: &[(u8, u32, u32)],
    mode: u8,
) -> Result<crate::fasr_next::c2p_verify::Statement, String> {
    use crate::fasr_next::c2p_verify::{verify::SETTLED, Regime, Shape, Statement};
    c2p_hiding_floor(shapes, mode)?;
    Ok(Statement {
        field_id: zkml_verifier::statement_v13::FIELD_GL3,
        regime: Regime::Unique,
        params: SETTLED,
        layer: u32::from(layer),
        mode,
        shapes: shapes.iter().map(|&(o, log_n, log_m)| Shape { log_n, log_m, oracle: u32::from(o) }).collect(),
    })
}

/// The roots of the layer's C2' commitments in `shapes` order: main from the
/// section, cast `Y` from X1 (1 root, the proof repeats it per family), exp
/// `Y` from X3 (`y_lo_root` = `y_hi_root`, checked by `LayerV` at X3).
pub fn c2p_roots<C: ChallengeField>(pr: &LayerProof<C>, shapes: &[(u8, u32, u32)], main: Root) -> Result<Vec<Root>, String> {
    shapes
        .iter()
        .map(|&(o, _, _)| match o {
            1 => Ok(main),
            C2P_CAST_Y => pr.y_roots.first().copied().ok_or_else(|| "C2' cast Y: no X1 root".to_string()),
            C2P_EXP_Y => pr.exp.as_ref().map(|e| e.epi.y_lo_root).ok_or_else(|| "C2' exp Y: no X3 root".to_string()),
            _ => Err(format!("C2' oracle {o}")),
        })
        .collect()
}

/// RPCS-V's commitments of the layer in `shapes` order, with the roots the
/// layer proof carries ([`c2p_roots`]), never the prover's committed ones.
pub fn c2p_commitments(
    layer: u16,
    shapes: &[(u8, u32, u32)],
    roots: &[Root],
    mode: u8,
) -> Vec<crate::fasr_next::c2p_verify::Commitment> {
    shapes
        .iter()
        .zip(roots)
        .map(|(&(o, log_n, log_m), r)| crate::fasr_next::c2p_verify::Commitment {
            root: *r,
            log_n,
            log_m,
            layer: u32::from(layer),
            oracle: u32::from(o),
            mode,
        })
        .collect()
}

/// E-9: a mode-7 layer opening holds its mask commitment (oracle 4, mask
/// shape of 10.21), the root from the section; the root is there iff mode 7.
pub fn layer_mask(
    st: &mut crate::fasr_next::c2p_verify::Statement,
    cs: &mut Vec<crate::fasr_next::c2p_verify::Commitment>,
    cl: &mut Vec<Vec<crate::fasr_next::c2p_verify::Claim>>,
    mask: Option<Root>,
    mode: u8,
) -> Result<(), String> {
    use crate::fasr_next::c2p_verify::verify::{is_hiding, mask_log_m, ORACLE_MASK};
    use crate::fasr_next::c2p_verify::{Commitment, Shape};
    let name = super::v4v::NAME_MASK_ROOT;
    match (is_hiding(mode), mask) {
        (false, None) => Ok(()),
        (false, Some(_)) => Err(format!("{name}: a mask root in a mode-{mode} layer")),
        (true, None) => Err(format!("{name}: no mask root in a mode-{mode} layer")),
        (true, Some(root)) => {
            let ell_max = st.shapes.iter().map(|s| s.log_n - s.log_m).max().ok_or("C2' layer without shapes")?;
            let lm = mask_log_m(mode);
            st.shapes.push(Shape { log_n: ell_max + lm, log_m: lm, oracle: ORACLE_MASK });
            cs.push(Commitment { root, log_n: ell_max + lm, log_m: lm, layer: st.layer, oracle: ORACLE_MASK, mode });
            cl.push(Vec::new());
            Ok(())
        }
    }
}

fn c2p_verify_any(
    ch: &mut SharedChain,
    st: &crate::fasr_next::c2p_verify::Statement,
    cs: &[crate::fasr_next::c2p_verify::Commitment],
    cl: &[Vec<crate::fasr_next::c2p_verify::Claim>],
    proof: &[u8],
) -> Result<(), String> {
    use crate::fasr_next::c2p_verify::verify as v;
    if v::check_settled(st).is_ok() {
        return v::verify(ch, st, &st.params, cs, cl, proof).map_err(|e| format!("{e:?}"));
    }
    #[cfg(feature = "test-support")]
    return v::verify_test(ch, st, &st.params, cs, cl, proof).map_err(|e| format!("{e:?} (test shape)"));
    #[cfg(not(feature = "test-support"))]
    Err("a C2' test shape (not the settled layout) verifies only in a test build (lead decision 3)".into())
}

/// `eq(r, c)` over the bits of `c` (bit `j` = variable `j`).
fn eq_bits(r: &[E], c: usize) -> E {
    r.iter().enumerate().fold(E::one(), |a, (j, &x)| if (c >> j) & 1 == 1 { a * x } else { a * (E::one() - x) })
}

/// 1 claim per column: `(offset, log_size, point, value)`.
pub type ColClaim = (u64, u32, Vec<E>, E);

pub fn main_claims(
    map: &super::c2p_map::LayerMap,
    opens: &[(CommitId, Vec<E>, E)],
    vals: &[Vec<E>],
) -> Result<Vec<ColClaim>, String> {
    use crate::fasr_next::cast_exact::{ceil_log2, zero_ext};
    let mut out = Vec::new();
    let mut k = 0usize;
    for (i, (id, pt, v)) in opens.iter().enumerate() {
        if !is_main(*id) {
            continue;
        }
        let mut cols: Vec<&super::c2p_map::ColSlot> = map.main.slots.iter().filter(|s| s.id == *id).collect();
        cols.sort_by_key(|s| s.slot);
        let Some(first) = cols.first() else { return Err(format!("opening {i}: {id:?} has no slot")) };
        let n = first.log_size as usize;
        let sigma = ceil_log2(cols.len());
        if cols.iter().enumerate().any(|(c, s)| s.slot != c || s.log_size as usize != n)
            || pt.len() != n + sigma + zero_ext(n + sigma)
            || pt[n + sigma..].iter().any(|x| *x != E::zero())
        {
            return Err(format!("opening {i}: {id:?} point or slots do not match the map"));
        }
        let Some(vs) = vals.get(k) else { return Err(format!("opening {i}: no column values")) };
        k += 1;
        if vs.len() != cols.len() {
            return Err(format!("opening {i}: {} column values for {} columns", vs.len(), cols.len()));
        }
        let r_slot = &pt[n..n + sigma];
        let sum = vs.iter().enumerate().fold(E::zero(), |a, (c, &x)| a + eq_bits(r_slot, c) * x);
        if sum != *v {
            return Err(format!("c2p_stack_split: opening {i} of {id:?}: the column values do not sum to it"));
        }
        for (s, &x) in cols.iter().zip(vs) {
            out.push((s.offset, s.log_size, pt[..n].to_vec(), x));
        }
    }
    if k != vals.len() {
        return Err(format!("{} column-value lists for {k} main openings", vals.len()));
    }
    Ok(out)
}

/// RPCS-V's claim of 1 column claim.
pub fn rpcsv_claim(c: &ColClaim) -> Option<crate::fasr_next::c2p_verify::Claim> {
    rpcsv_claim_of(c.0, c.1, &c.2, c.3)
}

/// [`rpcsv_claim`] over any challenge field (the composed-layer tests).
pub fn rpcsv_claim_of<C: ChallengeField>(
    offset: u64,
    log_size: u32,
    point: &[C],
    value: C,
) -> Option<crate::fasr_next::c2p_verify::Claim> {
    use crate::fasr_next::c2p_verify::gf;
    let e = |x: C| gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x]));
    Some(crate::fasr_next::c2p_verify::Claim {
        offset,
        log_size,
        point: point.iter().map(|&x| e(x)).collect::<Option<Vec<_>>>()?,
        value: e(value)?,
    })
}

/// Section offsets inside the C2' part, for out-of-process tampers: the main
/// root, the first column value, the first row value of each commitment
/// (`shapes` in commitment order; open mode: no mask values) and the middle
/// of the opening.
pub fn c2p_offsets(s: &FullSection, shapes: &[(u8, u32, u32)]) -> Option<Vec<(&'static str, usize)>> {
    let c = s.c2p.as_ref()?;
    let mut w = Vec::new();
    put_full(&mut w, &FullSection { roots: s.roots.clone(), denoms: s.denoms.clone(), hfracs: s.hfracs.clone(), proof: s.proof.clone(), opens: Vec::new(), c2p: None });
    let mut o = Vec::new();
    wire::put_vec(&mut o, &s.opens, |w, x| x.put(w));
    let mut t = Vec::new();
    wire::put_len(&mut t, 0);
    let base = w.len() - t.len() + o.len();
    let mut v = Vec::new();
    wire::put_len(&mut v, c.vals.len());
    wire::put_len(&mut v, c.vals.first()?.len());
    let mut vs = Vec::new();
    wire::put_vec(&mut vs, &c.vals, |w, x| crate::proof_wire::put_es(w, x));
    let mut ob = Vec::new();
    wire::put_bytes(&mut ob, &c.opening);
    let op0 = base + 32 + vs.len() + (ob.len() - c.opening.len());
    let mut out = vec![("c2p_main_root", base), ("c2p_vals0", base + 32 + v.len())];
    // RPCS-V wire: sc_reduce (3 ell_max E), then row values commitment-major.
    let ell_max = shapes.iter().map(|x| x.1 - x.2).max()? as usize;
    let mut row = op0 + 3 * 24 * ell_max;
    for &(o, _, log_m) in shapes {
        let name = match o {
            1 => "c2p_rowval_main",
            2 => "c2p_rowval_cast_y",
            3 => "c2p_rowval_exp_y",
            _ => return None,
        };
        out.push((name, row));
        row += 24 << log_m;
    }
    (row <= op0 + c.opening.len()).then_some(())?;
    out.push(("c2p_opening_mid", op0 + c.opening.len() / 2));
    Some(out)
}

/// The P2 frame id of layer `l`'s C2' main root (spec 2.5 v1.3.3):
/// `C2P_MAIN(l) = 0xC2000001 | (l << 8)`, `l < 256`.
pub fn c2p_main_id(layer: u16) -> Option<u32> {
    (layer < 256).then(|| C2P_MAIN_ID | (u32::from(layer) << 8))
}

/// A new chain `C` after the C2' P2 of `st` (1 main root), seeded from `t`.
pub fn p2_chain_c2p(st: &LayerStmt, root: &Root, log_n: u32, log_m: u32, t: &Transcript) -> Blake3Chain {
    let pd = param_digest(&t.digest(), st);
    let mut c = super::new_chain(FULL_LABEL, <E as ChallengeField>::FIELD_ID, &pd);
    let id = c2p_main_id(st.layer).expect("C2' P2 id: layer < 256");
    super::absorb_p2_c2p(st, id, root, log_n, log_m, &mut LogChain(&mut c));
    c
}

/// The section plus its 16-byte trailer.
pub fn full_section_bytes(s: &FullSection) -> Vec<u8> {
    let mut w = Vec::new();
    put_full(&mut w, s);
    let n = w.len() as u64;
    w.extend_from_slice(&n.to_le_bytes());
    w.extend_from_slice(&super::MAGIC);
    w
}

/// Section offsets of new-argument messages, for out-of-process tampers:
/// the first prologue root, cast 0's first round, the first cast `Y` root,
/// the exp `Y_lo` root, and with option (c) the first `mlp.h` block frac.
/// `None` if a part is absent or the codec drifted.
pub fn section_map(s: &FullSection) -> Option<Vec<(&'static str, usize)>> {
    use crate::proof_wire::{put_e, put_es};
    let p = &s.proof;
    let mut w = Vec::new();
    let hf0 = put_head(&mut w, s);
    let lp = w.len();
    let mut t = Vec::new();
    wire::put_len(&mut t, p.prologue.len());
    wire::put_len(&mut t, p.prologue.first()?.roots.len());
    let root0 = lp + t.len();
    let mut t = Vec::new();
    wire::put_vec(&mut t, &p.prologue, |w, b| super::put_ft(w, b));
    wire::put_len(&mut t, p.casts.len());
    let c0 = p.casts.first()?;
    wire::put_len(&mut t, c0.rounds.len());
    wire::put_len(&mut t, c0.rounds.first()?.len());
    let round0 = lp + t.len();
    let mut t = Vec::new();
    wire::put_vec(&mut t, &p.prologue, |w, b| super::put_ft(w, b));
    wire::put_vec(&mut t, &p.casts, |w, b| super::put_body(w, b));
    wire::put_vec(&mut t, &p.reqs, |w, b| super::put_body(w, b));
    wire::put_len(&mut t, p.y_roots.len());
    let cast_y = lp + t.len();
    for r in &p.y_roots {
        wire::put_arr32(&mut t, r);
    }
    wire::put_vec(&mut t, &p.epilogue, |w, b| super::put_ft(w, b));
    wire::put_vec(&mut t, &p.y_vals_zeta, |w, v| put_es(w, v));
    wire::put_vec(&mut t, &p.ip, |w, ip| {
        super::put_rounds(w, &ip.rounds);
        put_es(w, &ip.finals);
        put_es(w, &ip.slot_vals);
    });
    let e = p.exp.as_ref()?;
    t.push(1);
    wire::put_len(&mut t, e.heads.len());
    for h in &e.heads {
        put_es(&mut t, &h.split);
        wire::put_len(&mut t, h.blocks.len());
        for b in &h.blocks {
            super::put_rounds(&mut t, &b.rounds);
            put_es(&mut t, &b.finals);
        }
    }
    super::put_rounds(&mut t, &e.epi.x0_rounds);
    put_e(&mut t, e.epi.x0_final);
    let y_lo = lp + t.len();
    let mut full = Vec::new();
    super::put_layer(&mut full, p);
    let ok = full.len() >= t.len() + 32 && full[..t.len()] == t[..] && full[t.len()..t.len() + 32] == e.epi.y_lo_root;
    let mut v = vec![("prologue0_root0", root0), ("cast0_round0", round0)];
    if !s.hfracs.is_empty() {
        v.push(("hfracs0", hf0));
    }
    if !p.y_roots.is_empty() {
        v.push(("cast_y_root", cast_y));
    }
    v.push(("exp_y_lo_root", y_lo));
    ok.then_some(v)
}

pub fn decode_full(b: &[u8]) -> Result<FullSection, WireError> {
    let mut r = Reader::new(b);
    let s = get_full(&mut r)?;
    r.finish()?;
    Ok(s)
}

// ---- multi-layer sections (V-M1)

/// First u32 of the version-3 multi-layer container (erratum 12: 7; 5 and 6 are option (c) sections).
pub const FULL_VERSION_MULTI: u32 = 7;
/// Most layers a section may carry (`C2P_MAIN(l)` has 8 layer bits).
pub const MAX_LAYERS: usize = 256;
/// Spec 2.5: `C2P_MAIN(l) = 0xC2000001 OR (l << 8)` has 8 layer bits.
pub const LAYER_BITS_REFUSAL: &str = "layer ids need 8 bits (C2P_MAIN(l) = 0xC2000001 OR (l << 8)): at most 256 layers";

/// Version 7: `u32 7`, `u64 L`, then per layer `u32 l` and its [`put_full`].
pub fn put_multi(w: &mut Vec<u8>, v: &[FullSection]) {
    wire::put_u32(w, FULL_VERSION_MULTI);
    wire::put_len(w, v.len());
    for (l, s) in v.iter().enumerate() {
        wire::put_u32(w, l as u32);
        put_full(w, s);
    }
}

/// The section of `v.len()` layers plus its trailer: 1 layer as version 3 to
/// 6 (today's bytes), more as version 7.
pub fn full_sections_bytes(v: &[FullSection]) -> Vec<u8> {
    let mut w = Vec::new();
    match v {
        [s] => put_full(&mut w, s),
        _ => put_multi(&mut w, v),
    }
    let n = w.len() as u64;
    w.extend_from_slice(&n.to_le_bytes());
    w.extend_from_slice(&super::MAGIC);
    w
}

/// Decode the full-layer section (V-M1), before any transcript event:
/// versions 3 to 6 are 1 layer; version 7 is `L` in `[2, MAX_LAYERS]` entries
/// with layer fields exactly `0 .. L-1` in order, all version 3 or all
/// version 4, and no byte left over.
pub fn decode_sections(b: &[u8]) -> Result<Vec<FullSection>, String> {
    let wire_err = |at: &str, e: WireError| format!("multi section: {at}: {e:?}");
    let ver = Reader::new(b).u32().map_err(|e| wire_err("version", e))?;
    if ver == super::v4v::FORMAT_V4 {
        return super::v4v::decode_f6_entries(b);
    }
    if ver != FULL_VERSION_MULTI {
        return decode_full(b).map(|s| vec![s]).map_err(|e| format!("full section: {e:?}"));
    }
    let mut r = Reader::new(b);
    r.u32().map_err(|e| wire_err("version", e))?;
    let n = r.read_len().map_err(|e| wire_err("count", e))?;
    if n > MAX_LAYERS {
        return Err(format!("multi section: {n} entries: {LAYER_BITS_REFUSAL}"));
    }
    if n < 2 {
        return Err(format!("multi section: {n} entries (version 7 carries 2 .. {MAX_LAYERS} layers)"));
    }
    let mut v: Vec<FullSection> = Vec::with_capacity(n);
    for i in 0..n {
        let l = r.u32().map_err(|e| wire_err(&format!("entry {i} layer"), e))?;
        if l as usize != i {
            return Err(format!("multi section: entry {i} carries layer {l} (layers 0 .. L-1 in order)"));
        }
        let s = get_full(&mut r).map_err(|e| wire_err(&format!("entry {i}"), e))?;
        if v.first().is_some_and(|f| f.c2p.is_some() != s.c2p.is_some()) {
            return Err(format!("multi section: entry {i} mixes section versions 3 and 4"));
        }
        if v.first().is_some_and(|f| f.hfracs.is_empty() != s.hfracs.is_empty()) {
            return Err(format!("multi section: entry {i} mixes layers with and without option (c)"));
        }
        v.push(s);
    }
    r.finish().map_err(|e| wire_err("end", e))?;
    Ok(v)
}

/// V-M1: 1 section entry per statement layer.
pub fn check_layer_count(entries: usize, layers: usize) -> Result<(), String> {
    if layers > MAX_LAYERS {
        return Err(format!("statement of {layers} layers: {LAYER_BITS_REFUSAL}"));
    }
    match entries == layers {
        true => Ok(()),
        false => Err(format!("multi section: {entries} layer entries for a statement of {layers} layers")),
    }
}

// ---- the verifier's layer state (V-M2 .. V-M5)

/// Phase of 1 layer on the verifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Installed,
    /// P2_DONE (V-M3).
    P2,
    /// OPEN.
    Begun,
    /// Prefix ran, group end not yet (`n_g >= 2`, version 4 only).
    Deferred,
    /// CLOSED.
    Done,
}

/// Which layer may act: P2 in order `0 .. L-1`, then P4 in order
/// `L-1 .. 0`, 1 layer at a time, each begun and finished once; with
/// `n_g >= 2` a finished layer stays DEFERRED until its group end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sched {
    ph: Vec<Phase>,
    sel: Option<usize>,
    n_g: usize,
}

impl Sched {
    pub fn new(layers: usize) -> Self {
        Sched { ph: vec![Phase::Installed; layers], sel: None, n_g: 1 }
    }

    /// Version 4 with the statement's C2' schedule (`n_g` checked by
    /// [`super::defer::Schedule::new`]).
    pub fn with_groups(layers: usize, n_g: usize) -> Self {
        Sched { n_g: n_g.max(1), ..Sched::new(layers) }
    }

    pub fn layers(&self) -> usize {
        self.ph.len()
    }

    pub fn selected(&self) -> Option<usize> {
        self.sel
    }

    pub fn phase(&self, l: usize) -> Option<Phase> {
        self.ph.get(l).copied()
    }

    /// P2 of layer `l`: the next layer in order, before any layer is selected.
    pub fn p2(&mut self, l: usize) -> Result<(), String> {
        let n = self.ph.len();
        if l >= n {
            return Err(format!("P2 of layer {l}: the section has {n} layers"));
        }
        if self.sel.is_some() || self.ph[l] != Phase::Installed || self.ph[..l].iter().any(|p| *p != Phase::P2) {
            return Err(format!("P2 of layer {l} out of order (phases {:?})", self.ph));
        }
        self.ph[l] = Phase::P2;
        Ok(())
    }

    /// Select layer `l` for P4 (V-M3): every P2 ran, every layer above `l`
    /// finished, `l` neither begun nor finished, no layer selected.
    pub fn select(&mut self, l: usize) -> Result<(), String> {
        let n = self.ph.len();
        if l >= n {
            return Err(format!("select layer {l}: the section has {n} layers"));
        }
        if let Some(j) = self.sel {
            return Err(format!("select layer {l}: layer {j} is selected and did not finish"));
        }
        if let Some(j) = self.ph.iter().position(|p| *p == Phase::Installed) {
            return Err(format!("select layer {l}: P2 of layer {j} did not run"));
        }
        if matches!(self.ph[l], Phase::Deferred | Phase::Done) {
            return Err(format!("{}: select layer {l}: it is {:?}", super::defer::SECOND_OPENING, self.ph[l]));
        }
        if self.ph[l] != Phase::P2 {
            return Err(format!("select layer {l}: it is {:?}", self.ph[l]));
        }
        if let Some(j) = (l + 1..n).find(|&j| !matches!(self.ph[j], Phase::Done | Phase::Deferred)) {
            return Err(format!("select layer {l}: layer {j} above it did not finish (P4 runs L-1 .. 0)"));
        }
        self.sel = Some(l);
        Ok(())
    }

    /// The selected layer at its first unit (the prologue).
    pub fn begin(&mut self) -> Result<usize, String> {
        match self.sel {
            Some(l) if self.ph[l] == Phase::P2 => {
                self.ph[l] = Phase::Begun;
                Ok(l)
            }
            Some(l) => Err(format!("layer {l} cannot begin: it is {:?}", self.ph[l])),
            None => Err("no layer selected".into()),
        }
    }

    /// The selected layer, begun (a unit or the epilogue).
    pub fn current(&self) -> Result<usize, String> {
        match self.sel {
            Some(l) if self.ph[l] == Phase::Begun => Ok(l),
            Some(l) => Err(format!("layer {l} did not begin: it is {:?}", self.ph[l])),
            None => Err("no layer selected".into()),
        }
    }

    /// The selected layer finished (once): CLOSED at `n_g = 1`, else
    /// DEFERRED; nothing is selected after it.
    pub fn finish(&mut self) -> Result<usize, String> {
        let l = self.current()?;
        self.ph[l] = if self.n_g == 1 { Phase::Done } else { Phase::Deferred };
        self.sel = None;
        Ok(l)
    }

    /// The group end after `l_b`'s prefix: every layer of its group must be
    /// DEFERRED; then all are CLOSED. Returns the group, ascending.
    pub fn group_end(&mut self, l_b: usize) -> Result<Vec<usize>, String> {
        use super::defer::{Schedule, SCHEDULE_DIFFERS, SECOND_OPENING};
        let n = self.ph.len();
        let g = match Schedule::new(n, self.n_g, 0) {
            Ok(s) if self.n_g >= 2 && l_b < n && s.l_b(l_b) == l_b => s.group(l_b),
            _ => return Err(format!("{SCHEDULE_DIFFERS}: no group ends at layer {l_b}")),
        };
        if self.sel.is_some() {
            return Err(format!("{SCHEDULE_DIFFERS}: group end of layer {l_b} while a layer is open"));
        }
        if let Some(&j) = g.iter().find(|&&j| self.ph[j] != Phase::Deferred) {
            let why = if self.ph[j] == Phase::Done { SECOND_OPENING } else { SCHEDULE_DIFFERS };
            return Err(format!("{why}: group end of layer {l_b}: layer {j} is {:?}", self.ph[j]));
        }
        g.iter().for_each(|&j| self.ph[j] = Phase::Done);
        Ok(g)
    }

    /// V-M4: every layer `0 .. L-1` finished, and nothing is selected.
    pub fn done(&self) -> bool {
        !self.ph.is_empty() && self.sel.is_none() && self.ph.iter().all(|p| *p == Phase::Done)
    }
}

/// Set once the port's model head may draw challenges on `t`; P2 after it is
/// refused (the phase-1 roots must be fixed before those challenges).
static HEAD_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Set by every refusal of this module: `full_done` is then false.
static REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The verifier calls this right before the port's model head runs on `t`.
pub fn mark_head() {
    HEAD_SEEN.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// 1 layer's verifier state from its P2 to its finish. `p2` and `lv` share
/// the statement and the layer proof and own a handle of `C_l`, so dropping
/// the state frees the layer (V-M5).
struct FullV {
    p2: Option<LayerP2<'static, SharedChain>>,
    lv: Option<LayerV<'static, E, SharedChain>>,
    chain: SharedChain,
    rec: RecPcs,
    st: Arc<LayerStmt>,
    /// The section; its layer proof is moved to `pr`.
    sec: FullSection,
    pr: Arc<LayerProof<E>>,
    /// [`section_census`] of the whole section, taken at P2.
    census: (u64, u64, u64),
}

/// A layer proof with no parts (the place of a proof moved out).
fn no_layer_proof() -> LayerProof<E> {
    LayerProof {
        prologue: Vec::new(),
        casts: Vec::new(),
        reqs: Vec::new(),
        y_roots: Vec::new(),
        epilogue: Vec::new(),
        y_vals_zeta: Vec::new(),
        ip: Vec::new(),
        exp: None,
        stacks: Vec::new(),
    }
}

/// The installed sections and the per-layer slots.
struct Multi {
    sched: Sched,
    /// Each layer's section until its P2 takes it.
    secs: Vec<Option<FullSection>>,
    /// Each layer's state from its P2 to its finish.
    slots: Vec<Option<FullV>>,
    /// Each layer's `T39bLayerWire` (container 9, exact `0xF6`), handed to the prologue.
    t39b: Vec<Option<Arc<crate::fasr_next::t39b_wire::T39bLayerWire<E>>>>,
}

static ML: Mutex<Option<Multi>> = Mutex::new(None);

fn ml() -> std::sync::MutexGuard<'static, Option<Multi>> {
    ML.lock().unwrap_or_else(|e| e.into_inner())
}

/// Install the decoded sections (1 per layer) of a proof; drops any earlier
/// state.
pub fn install_sections(v: Vec<FullSection>) {
    #[cfg(feature = "test-support")]
    MUT7.lock().unwrap_or_else(|e| e.into_inner()).clear();
    HEAD_SEEN.store(false, std::sync::atomic::Ordering::SeqCst);
    REFUSED.store(false, std::sync::atomic::Ordering::SeqCst);
    let n = v.len();
    *ml() = Some(Multi {
        sched: Sched::new(n),
        secs: v.into_iter().map(Some).collect(),
        slots: (0..n).map(|_| None).collect(),
        t39b: (0..n).map(|_| None).collect(),
    });
}

/// Install the container-9 `T39bLayerWire`s beside the installed sections (1 per layer, in layer
/// order). Refused when no section is installed or the counts or layers differ.
pub fn install_t39b_wires(v: Vec<crate::fasr_next::t39b_wire::T39bLayerWire<E>>) -> Result<(), String> {
    let mut g = ml();
    let m = g.as_mut().ok_or_else(|| format!("{}: no installed sections", crate::fasr_next::t39b_specs::NAME_T39B_WIRE_MISSING))?;
    if v.len() != m.t39b.len() || v.iter().enumerate().any(|(l, w)| usize::from(w.layer) != l) {
        return Err(format!("{}: {} wires for {} layers", crate::fasr_next::t39b_specs::NAME_T39B_LAYER, v.len(), m.t39b.len()));
    }
    m.t39b = v.into_iter().map(|w| Some(Arc::new(w))).collect();
    Ok(())
}

/// Install the section of a 1-layer proof.
pub fn install_full(s: FullSection) {
    install_sections(vec![s]);
}

/// The layers of the installed section.
pub fn installed_layers() -> Option<usize> {
    ml().as_ref().map(|m| m.sched.layers())
}

/// V-M1 at P2: the installed section has 1 entry per statement layer.
pub fn check_installed(layers: usize) -> Option<()> {
    let got = installed_layers();
    match got.map(|n| check_layer_count(n, layers)) {
        Some(Ok(())) => Some(()),
        Some(Err(e)) => {
            why(None, &e);
            None
        }
        None => {
            why(None, "no full-layer section installed");
            None
        }
    }
}

/// The published `D_b` of the lowest layer whose P2 did not run yet.
pub fn section_denoms() -> Option<Vec<Vec<Vec<u64>>>> {
    ml().as_ref()?.secs.iter().flatten().next().map(|s| s.denoms.clone())
}

/// The published `mlp.h` block fracs of the lowest layer whose P2 did not run
/// yet (option (c); empty without it).
pub fn section_hfracs() -> Option<Vec<u32>> {
    ml().as_ref()?.secs.iter().flatten().next().map(|s| s.hfracs.clone())
}

/// The block fracs of the selected layer's option (c) instance.
pub fn stmt_hfracs() -> Option<Vec<u32>> {
    let g = ml();
    let m = g.as_ref()?;
    let s = m.slots.get(m.sched.selected()?)?.as_ref()?;
    s.st.casts.iter().find_map(|c| c.mlph.as_ref()).map(|m| m.hfracs.clone())
}

/// True when every layer `0 .. L-1` finished once with every deferred
/// opening verified, and nothing was refused (V-M4).
pub fn full_done() -> bool {
    !REFUSED.load(std::sync::atomic::Ordering::SeqCst) && ml().as_ref().is_some_and(|m| m.sched.done())
}

#[cfg(test)]
thread_local! {
    /// Test builds: the last refusal text of `why` on this thread.
    static LAST_WHY: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Test builds: take the last refusal text of `why` on this thread.
#[cfg(test)]
pub(crate) fn take_last_why() -> Option<String> {
    LAST_WHY.with(|c| c.borrow_mut().take())
}

pub(super) fn why(layer: Option<usize>, m: &str) {
    #[cfg(test)]
    LAST_WHY.with(|c| *c.borrow_mut() = Some(m.to_string()));
    REFUSED.store(true, std::sync::atomic::Ordering::SeqCst);
    match layer {
        Some(l) => eprintln!("[SKEL] full layer refused (layer {l}): {m}"),
        None => eprintln!("[SKEL] full layer refused (no layer): {m}"),
    }
}

/// A port check on `t` refused with no earlier refusal of this module: name
/// the place (the port's checks carry no site).
pub fn port_refused(layer: Option<usize>, what: &str) {
    if !REFUSED.load(std::sync::atomic::Ordering::SeqCst) {
        why(layer, &format!("{what}: a port check on t refused (the port names no site)"));
    }
}

fn refused_at() -> String {
    #[cfg(feature = "test-support")]
    return format!(" at {:?}", crate::fasr_next::site::last_reject());
    #[cfg(not(feature = "test-support"))]
    String::new()
}

/// Mutations of one kill check; dropped last-in first-out.
#[cfg(feature = "test-support")]
struct KillSet(Vec<crate::fasr_next::site::Mutation>, Vec<crate::fasr_next::c2p_verify::verify::kill::Off>);

#[cfg(feature = "test-support")]
impl Drop for KillSet {
    fn drop(&mut self) {
        while self.1.pop().is_some() {}
        while self.0.pop().is_some() {}
    }
}

/// The C2' verifier checks a kill check may turn off (`C2p:<Site>`).
#[cfg(feature = "test-support")]
const C2P_KILL: [crate::fasr_next::c2p_verify::Site; 8] = {
    use crate::fasr_next::c2p_verify::Site as S;
    [S::ScReduce, S::RowVals, S::BaseOpen, S::FinalQuery, S::ScTail, S::TailOpen, S::FinalSc, S::FinalCheck]
};

/// Test builds only: `ZKML_SKEL_KILL=<Site>[,<Site>..]` turns those sites
/// off in every layer unit, for out-of-process kill checks.
#[cfg(feature = "test-support")]
fn kill_guard() -> Option<KillSet> {
    use crate::fasr_next::site;
    let v = std::env::var("ZKML_SKEL_KILL").ok()?;
    let (mut set, mut c2p) = (Vec::new(), Vec::new());
    for n in v.split(',').map(str::trim) {
        if let Some(c) = n.strip_prefix("C2p:") {
            let Some(s) = C2P_KILL.iter().find(|s| format!("{s:?}") == c) else {
                eprintln!("[SKEL] ZKML_SKEL_KILL names no C2' check {c:?}; nothing is turned off");
                return None;
            };
            c2p.push(crate::fasr_next::c2p_verify::verify::kill::off(*s));
            continue;
        }
        let Some(s) = site::ALL.iter().find(|s| format!("{s:?}") == n) else {
            eprintln!("[SKEL] ZKML_SKEL_KILL names no site {n:?}; nothing is turned off");
            return None;
        };
        set.push(site::mutate(*s));
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| eprintln!("[SKEL] test build: sites {v} are turned off in every layer unit"));
    Some(KillSet(set, c2p))
}

/// Test builds only: `ZKML_SKEL_MUT7=<l>:<j>` runs layer `l`'s P4 on the
/// P2-end state of `C_j`, the verifier twin of the F-ML7 prover mutant.
#[cfg(feature = "test-support")]
static MUT7: Mutex<Vec<(usize, Blake3Chain)>> = Mutex::new(Vec::new());

#[cfg(feature = "test-support")]
fn mut7() -> Option<(usize, usize)> {
    let v = std::env::var("ZKML_SKEL_MUT7").ok()?;
    let (l, j) = v.split_once(':')?;
    Some((l.trim().parse().ok()?, j.trim().parse().ok()?))
}

/// Keep `C_j`'s state at the end of its P2 (F-ML7 kill only).
#[cfg(feature = "test-support")]
fn mut7_record(l: usize, c: &SharedChain) {
    if mut7().is_some_and(|(_, j)| j == l) {
        MUT7.lock().unwrap_or_else(|e| e.into_inner()).push((l, c.snapshot()));
    }
}

/// At layer `l`'s P4 entry, replace `C_l`'s state by `C_j`'s P2-end state.
#[cfg(feature = "test-support")]
fn mut7_apply(l: usize, c: &SharedChain) {
    let Some((ml, j)) = mut7() else { return };
    let snap = MUT7.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|x| x.0 == j).map(|x| x.1.clone());
    if let (true, Some(sn)) = (ml == l, snap) {
        eprintln!("[SKEL] test build: layer {l} P4 runs on the P2 state of C_{j} (F-ML7 kill twin)");
        *c.0.lock().unwrap_or_else(|e| e.into_inner()) = sn;
    }
}

/// P2 of layer `fi.layer` (V-M2): the statement from public data and the
/// published `D_b`, its roots on a new chain `C_l` seeded from `t`, then `t`
/// absorbs `C_l`. Layers run in order `0 .. L-1`, all before the head.
pub fn v_p2(mut fi: FullIn, t: &mut Transcript) -> Option<()> {
    let _g = crate::profile::scope("vfy.full.p2");
    let l = usize::from(fi.layer);
    if HEAD_SEEN.load(std::sync::atomic::Ordering::SeqCst) {
        why(Some(l), "late P2: the port head already drew challenges on t");
        return None;
    }
    if let Err(e) = super::layer_profile_ok() {
        why(Some(l), &e);
        return None;
    }
    let mut g = ml();
    let Some(m) = g.as_mut() else {
        why(Some(l), "no full-layer section installed");
        return None;
    };
    if let Err(e) = m.sched.p2(l) {
        why(Some(l), &e);
        return None;
    }
    if super::v4port::active() && super::v4drv::p2(u32::from(fi.layer)).is_none() {
        why(Some(l), "version 4: P2 refused by the version-4 verifier");
        return None;
    }
    let Some(sec) = m.secs.get_mut(l).and_then(Option::take) else {
        why(Some(l), "no section entry for this layer");
        return None;
    };
    if zkml_verifier::fasr_next::is_v6zk(super::stmt_version()) && !sec.denoms.is_empty() {
        why(Some(l), super::v4v::den_p10_c1b::NAME_DEN_NONEMPTY_V6);
        return None;
    }
    fi.denoms = sec.denoms.clone();
    if let Some(m) = &mut fi.mlph {
        m.hfracs = sec.hfracs.clone();
    }
    let Some(st) = crate::profile::timed("sub.p2.stmt", || full_stmt(&fi)) else {
        why(Some(l), "no layer statement from the public data and the published D_b");
        return None;
    };
    let c2p = super::stages().c2p;
    if c2p != sec.c2p.is_some() {
        why(Some(l), "the statement's C2' choice and the section differ");
        return None;
    }
    let p2_frame = match &sec.c2p {
        Some(c) => {
            if !sec.roots.is_empty() {
                why(Some(l), "a C2' section carries no per-stack roots");
                return None;
            }

            if let Err(e) = c2p_shapes(&st).and_then(|sh| c2p_statement(st.layer, &sh, super::c2p_mode())) {
                why(Some(l), &e);
                return None;
            }
            let Some(id) = crate::fasr_next::cast_exact::c2p_main_frame_id(st.layer) else {
                why(Some(l), LAYER_BITS_REFUSAL);
                return None;
            };
            // R-201: a zero main root in a proof is refused by name before P2 absorbs it.
            if let Err(e) = super::zero_c2p_main_root_refusal(&st, &c.main_root) {
                why(Some(l), &e);
                return None;
            }
            let (_, log_n, log_m) = c2p_main(&st);
            Some((id, c.main_root, log_n, log_m))
        }
        None => {
            let ids: Vec<u32> = p2_ids(&st).iter().map(|x| x.0).collect();
            let got: Vec<u32> = sec.roots.iter().map(|x| x.0).collect();
            if ids != got {
                crate::fasr_next::site::reject::<()>(crate::fasr_next::site::Site::Statement);
                why(Some(l), &format!("phase-1 ids differ from the statement's P2 ids{}", refused_at()));
                return None;
            }
            // R-201: a zero Smax root in a proof is refused by name before P2 absorbs it.
            if let Err(e) = super::zero_smax_root_refusal(&st, &sec.roots) {
                why(Some(l), &e);
                return None;
            }
            None
        }
    };
    let pd = param_digest(&t.digest(), &st);
    let chain = SharedChain::new(super::new_chain(FULL_LABEL, <E as ChallengeField>::FIELD_ID, &pd));
    let census = section_census(&sec);
    let mut sec = sec;
    let pr = Arc::new(std::mem::replace(&mut sec.proof, no_layer_proof()));
    let st = Arc::new(st);
    let sr: &LayerStmt = &st;
    // P2 through D2's O-14 guard (rule p2 = {C2P_MAIN(l)} under st.c2p).
    let lp2 = match p2_frame {
        Some((id, root, log_n, log_m)) => LayerV::<E, SharedChain>::p2_shared(st.clone(), chain.clone(), &mut |mut g| {
            super::absorb_p2_c2p(sr, id, &root, log_n, log_m, &mut g)
        }),
        None => LayerV::<E, SharedChain>::p2_shared(st.clone(), chain.clone(), &mut |mut g| absorb_p2(sr, &sec.roots, &mut g)),
    };
    let Some(lp2) = lp2 else {
        why(Some(l), &format!("P2 refused by the statement screen or the order guard{}", refused_at()));
        return None;
    };
    sync_t(t, &chain.digest());
    #[cfg(feature = "test-support")]
    mut7_record(l, &chain);
    m.slots[l] = Some(FullV { p2: Some(lp2), lv: None, chain, rec: RecPcs::default(), st, sec, pr, census });
    Some(())
}

/// Select layer `l` for its P4 (V-M3); the reverse chain calls this right
/// before the layer's body.
pub fn v_layer(l: usize) -> Option<()> {
    let mut g = ml();
    let Some(m) = g.as_mut() else {
        why(Some(l), "no full-layer section installed");
        return None;
    };
    if let Err(e) = m.sched.select(l) {
        why(Some(l), &e);
        return None;
    }
    Some(())
}

/// Run `f` on the selected layer, beginning it (prologue) first if needed.
pub(super) fn with_layer<R>(
    t: &mut Transcript,
    f: impl FnOnce(&mut LayerV<'static, E, SharedChain>, &mut RecPcs, &LayerStmt, &mut Transcript) -> Option<R>,
) -> Option<R> {
    #[cfg(feature = "test-support")]
    let _kill = kill_guard();
    let mut g = ml();
    let Some(m) = g.as_mut() else {
        why(None, "no layer state (P2 did not run)");
        return None;
    };
    let Some(l) = m.sched.selected() else {
        why(None, "a unit with no layer selected");
        return None;
    };
    let t39b_w = m.t39b.get(l).cloned().flatten();
    let Some(s) = m.slots.get_mut(l).and_then(Option::as_mut) else {
        why(Some(l), "no layer state (P2 did not run)");
        return None;
    };
    if m.sched.phase(l) == Some(Phase::P2) {
        if let Err(e) = m.sched.begin() {
            why(Some(l), &e);
            return None;
        }
        if super::v4port::active() && super::v4drv::begin(l as u32).is_none() {
            why(Some(l), "version 4: P4 entry refused by the version-4 verifier");
            return None;
        }
        #[cfg(feature = "test-support")]
        crate::fasr_next::site::clear_reject();
        let Some(mut lp2) = s.p2.take() else {
            why(Some(l), "no P2 state");
            return None;
        };
        #[cfg(feature = "test-support")]
        mut7_apply(l, &s.chain);
        sync_c(lp2.chain(), t);
        let Some(lv) = crate::profile::timed("vfy.full.begin", || match t39b_w {
            Some(w) => lp2.begin_shared_t39b(s.pr.clone(), w),
            None => lp2.begin_shared(s.pr.clone()),
        }) else {
            why(Some(l), &format!("the layer prologue refused{}", refused_at()));
            return None;
        };
        s.lv = Some(lv);
        sync_t(t, &s.chain.digest());
    }
    if let Err(e) = m.sched.current() {
        why(Some(l), &e);
        return None;
    }
    let FullV { lv, rec, st, .. } = s;
    let Some(lv) = lv.as_mut() else {
        why(Some(l), "the layer already finished");
        return None;
    };
    f(lv, rec, &**st, t)
}

/// Cast unit `(kind, instance)` on the port's claim on its fp8 output (real
/// values); returns the claim on the wide input (real values).
pub fn v_cast(kind: u8, instance: u16, claim: &EvalClaim<E>, n_vars: usize, f: u32, t: &mut Transcript) -> Option<EvalClaim<E>> {
    with_layer(t, |lv, rec, st, t| {
        let l = Some(usize::from(st.layer));
        let Some(i) = cast_index(st, kind, instance) else {
            why(l, &format!("no cast {kind:#x}/{instance} in the statement"));
            return None;
        };
        let inst = &st.casts[i];
        if inst.n() != n_vars || inst.p.q.f != f || claim.point.len() != n_vars {
            why(l, &format!("cast {kind:#x}/{instance}: shape or frac"));
            return None;
        }
        sync_c(lv.chain(), t);
        let cl = CastClaim { r_out: claim.point.clone(), y: claim.value };
        let Some(c6) = crate::profile::timed("vfy.full.cast", || lv.cast(i, &cl, rec)) else {
            why(l, &format!("cast unit {kind:#x}/{instance}{}", refused_at()));
            return None;
        };
        sync_t(t, &lv.chain().digest());
        // Exact 0xF6: the T39b C6 claim already carries 2^-wide_frac (B6).
        let s = if zkml_verifier::fasr_next::is_v6zk(st.version) { E::from(1u64) } else { pow2::<E>(-(inst.p.wide_frac as i64)) };
        Some(EvalClaim { point: c6.point, value: c6.value * s })
    })
}

/// [`v_cast`] at a version-4 site whose `f` is the statement's own (a P1
/// ledger row, 11.3), so the caller passes no frac; the shape is checked.
pub fn v_cast_st(kind: u8, instance: u16, claim: &EvalClaim<E>, n_vars: usize, t: &mut Transcript) -> Option<EvalClaim<E>> {
    let f = with_layer(t, |_, _, st, _| {
        let i = cast_index(st, kind, instance)?;
        Some(st.casts[i].p.q.f)
    })?;
    v_cast(kind, instance, claim, n_vars, f, t)
}

/// Requant unit of head `h` on the claim on its output (real values);
/// returns the claim on the numerator (real values).
pub fn v_req(h: usize, claim: &EvalClaim<E>, t: &mut Transcript) -> Option<EvalClaim<E>> {
    with_layer(t, |lv, rec, st, t| {
        let l = Some(usize::from(st.layer));
        let Some(ri) = st.reqs.get(h) else {
            why(l, "requant head");
            return None;
        };
        let num_frac = ri.p.num_frac;
        sync_c(lv.chain(), t);
        let cl = CastClaim { r_out: claim.point.clone(), y: claim.value };
        let Some(q5) = crate::profile::timed("vfy.full.req", || lv.req(h, &cl, rec)) else {
            why(l, &format!("requant unit head {h}{}", refused_at()));
            return None;
        };
        sync_t(t, &lv.chain().digest());
        Some(EvalClaim { point: q5.point, value: q5.value * pow2::<E>(-(num_frac as i64)) })
    })
}

/// Exp unit of head `h` on the dense exp claim; `blk` runs the port's binder
/// of each block's E5 claim on `t` (mask, `c_inv`, scores matmul).
pub fn v_exp(
    h: usize,
    exp_claim: &EvalClaim<E>,
    t: &mut Transcript,
    blk: &mut dyn FnMut(usize, &EvalClaim<E>, &[(u32, E)], &mut Transcript) -> Option<()>,
) -> Option<()> {
    with_layer(t, |lv, rec, st, t| {
        sync_c(lv.chain(), t);
        let cl = CastClaim { r_out: exp_claim.point.clone(), y: exp_claim.value };
        let v6 = match v6_exp_inputs(st, h, &cl) {
            Ok(v) => v,
            Err(e) => {
                why(Some(usize::from(st.layer)), &e);
                return None;
            }
        };
        // Exclusive of the hook: the binder's own leaves are keyed already.
        let mut hook_s = 0.0f64;
        let mut hook = |b: usize, c: &EvalClaim<E>, masks: &[(u32, E)], ch: &mut dyn FsChain| -> Option<()> {
            sync_t(t, &ch.digest());
            let t0 = std::time::Instant::now();
            blk(b, c, masks, t)?;
            hook_s += t0.elapsed().as_secs_f64();
            sync_c(ch, t);
            Some(())
        };
        let t0 = std::time::Instant::now();
        let ok = lv.exp_head_any(h, &cl, v6.as_ref().map(|(hp, av)| (hp, av.clone())), rec, &mut hook).is_some();
        if crate::profile::enabled() {
            let ex = (t0.elapsed().as_secs_f64() - hook_s).max(0.0);
            crate::profile::record("vfy.full.exp", std::time::Duration::from_secs_f64(ex));
        }
        if !ok {
            why(Some(usize::from(st.layer)), &format!("exp unit head {h}{}", refused_at()));
            return None;
        }
        sync_t(t, &lv.chain().digest());
        Some(())
    })
}

type V6ExpIn = (
    crate::fasr_next::exp::ExpHeadMaskedProof<crate::goldilocks::Goldilocks3>,
    (Vec<crate::goldilocks::Goldilocks3>, crate::goldilocks::Goldilocks3, crate::goldilocks::Goldilocks3),
);

/// Exact `0xF6`: head `h`'s masked E3 proof from the layer's Den wire and its `av` claim, with
/// `r_t (1 - r_t)` checked against the `av` matmul closing that made the claim. `None` off 0xF6.
fn v6_exp_inputs(st: &LayerStmt, h: usize, cl: &CastClaim<E>) -> Result<Option<V6ExpIn>, String> {
    use super::v4v::den_p10_c1b as den;
    use crate::fasr_next::cast_exact::NAME_V6_HEAD_STAGE;
    if !zkml_verifier::fasr_next::is_v6zk(st.version) {
        return Ok(None);
    }
    let l = u32::from(st.layer);
    let ex = st.exp.as_ref().ok_or_else(|| format!("{NAME_DEN_INPUTS_V6}: layer {l} has no exp statement"))?;
    let (cl_layer, place, kappas) = crate::resident::reduce::masked_port::last_closing_info()
        .ok_or_else(|| format!("{}: head {h}: no av_mm closing", den::NAME_AV_KAPPA))?;
    if cl_layer != l || place != 5 + 7 * h || kappas.len() != 2 {
        return Err(format!("{}: head {h}: last closing is layer {cl_layer} place {place}", den::NAME_AV_KAPPA));
    }
    let av = den::av_head_claim_checked(h, &cl.r_out, cl.y, ex.log_s, kappas[0]).map_err(|r| r.why)?;
    let n = st.exp_heads();
    let hp = super::v4drv::with(|v| {
        Ok(v.den_wire_ref(l).filter(|w| w.head_proofs.len() == n).and_then(|w| w.head_proofs.get(h).cloned()))
    })
    .flatten()
    .ok_or_else(|| format!("{NAME_V6_HEAD_STAGE}: layer {l} head {h}: no masked head proof in the Den wire"))?;
    Ok(Some((hp, av)))
}

/// Exact `0xF6` (D-1): the layer's Den step on a copy of `C_l` (written back)
/// through the layer's order guard, which then has no fault. Inert at every
/// other byte: no copy, no event.
pub fn den_layer_guarded(og: &mut OrderGuard<'_, SharedChain>, chain: &SharedChain, st: &LayerStmt, main_root: [u8; 32]) -> Result<(), String> {
    if !zkml_verifier::fasr_next::is_v6zk(st.version) {
        return Ok(());
    }
    let mut bc = chain.snapshot();
    let r = {
        let mut tap = GuardTap { chain: &mut bc, guard: &mut *og };
        v6_den_layer(st, main_root, &mut tap)
    };
    *chain.0.lock().unwrap_or_else(|e| e.into_inner()) = bc;
    r?;
    match og.fault() {
        None => Ok(()),
        Some(tag) => Err(format!("transcript order fault in the 0xF6 Den step at {}", String::from_utf8_lossy(tag))),
    }
}

/// CC-14: run the layer C2' opening on a copy of `C_l` (written back) through
/// the layer's own order guard, then take the A14 and order verdict of the
/// guard. Honest bytes are unchanged: the tap forwards every event as is.
pub fn open_layer_guarded<R>(og: &mut OrderGuard<'_, SharedChain>, chain: &SharedChain, open: R) -> Result<(), String>
where
    R: FnOnce(&mut GuardTap<'_, '_, SharedChain, Blake3Chain>) -> Result<(), String>,
{
    let mut bc = chain.snapshot();
    let r = {
        let mut tap = GuardTap { chain: &mut bc, guard: &mut *og };
        open(&mut tap)
    };
    *chain.0.lock().unwrap_or_else(|e| e.into_inner()) = bc;
    r?;
    og.check_after_opening().ok_or_else(|| {
        og.a14_refusal().map_or_else(
            || "transcript order fault in the layer opening".to_string(),
            |n| format!("{n} (A14, at TranscriptOrder)"),
        )
    })
}

/// The epilogue of the selected layer, its C2' opening on `C_l`, then every
/// deferred Ligero opening on `t`; then the layer's state is freed (V-M5).
pub fn v_finish(pcs: &LigeroPcs, t: &mut Transcript) -> Option<()> {
    #[cfg(feature = "test-support")]
    let _kill = kill_guard();
    let mut g = ml();
    let Some(m) = g.as_mut() else {
        why(None, "no layer state at the epilogue");
        return None;
    };
    let l = match m.sched.current() {
        Ok(l) => l,
        Err(e) => {
            why(m.sched.selected(), &format!("epilogue: {e}"));
            return None;
        }
    };
    let lo = Some(l);
    let Some(s) = m.slots.get_mut(l).and_then(Option::as_mut) else {
        why(lo, "no layer state at the epilogue");
        return None;
    };
    let Some(mut lv) = s.lv.take() else {
        why(lo, "the layer did not begin");
        return None;
    };
    sync_c(lv.chain(), t);
    if zkml_verifier::fasr_next::is_v6zk(s.st.version) {
        let Some(heads) = lv.take_v6_stage() else {
            why(lo, &format!("{}{}", crate::fasr_next::cast_exact::NAME_V6_HEAD_STAGE, refused_at()));
            return None;
        };
        put_v6_stage(u32::from(s.st.layer), heads);
    }
    // CC-14: the layer's order guard stays alive for its C2' opening (A14).
    let Some((_, mut og)) = crate::profile::timed("vfy.full.epilogue", || lv.finish_keep(&mut s.rec)) else {
        why(lo, &format!("the layer epilogue refused{}", refused_at()));
        return None;
    };
    if zkml_verifier::fasr_next::is_v6zk(s.st.version) {
        if let Err(n) = crate::fasr_next::exp::v6_no_clear_exp_opens(&s.rec.opens) {
            why(lo, n);
            return None;
        }
    }
    let (st, sec, pr): (&LayerStmt, &FullSection, &LayerProof<E>) = (&s.st, &s.sec, &s.pr);
    // C2': 1 opening of the layer's commitments on `C_l`, after its last claim.
    if let Some(c) = &sec.c2p {
        let _g = crate::profile::scope("vfy.full.c2p");
        let (map, _, _) = c2p_main(st);
        let claims = match main_claims(&map, &s.rec.opens, &c.vals) {
            Ok(v) => v,
            Err(e) => {
                why(lo, &e);
                return None;
            }
        };
        let mode = super::c2p_mode();
        let (shapes, cst) = match c2p_shapes(st).and_then(|sh| Ok((sh.clone(), c2p_statement(st.layer, &sh, mode)?))) {
            Ok(v) => v,
            Err(e) => {
                why(lo, &e);
                return None;
            }
        };
        let roots = match c2p_roots(pr, &shapes, c.main_root) {
            Ok(v) => v,
            Err(e) => {
                why(lo, &e);
                return None;
            }
        };
        let mut cl = vec![claims];
        for &(o, _, _) in &shapes[1..] {
            cl.push(s.rec.claims.iter().filter(|x| x.0 == o).map(|x| (x.1.offset, x.1.log_size, x.2.clone(), x.3)).collect());
        }
        let Some(rcl) = cl.iter().map(|v| v.iter().map(rpcsv_claim).collect::<Option<Vec<_>>>()).collect::<Option<Vec<_>>>()
        else {
            why(lo, "C2' claim conversion");
            return None;
        };
        let mut cms = c2p_commitments(st.layer, &shapes, &roots, mode);
        let (mut cst, mut rcl) = (cst, rcl);
        if super::v4port::active() {
            if let Err(e) = layer_mask(&mut cst, &mut cms, &mut rcl, c.mask_root, mode) {
                why(lo, &e);
                return None;
            }
        }
        let res = if super::v4port::active() {
            // Version 4: RPCS-V's layer door (or prefix and group end) on a
            // copy of `C_l`, written back; the wire is the verifier's own.
            // The layer's order guard sees every event of it (CC-14, A14).
            og.set_msc_defer(super::v4drv::layers_deferred().unwrap_or(false));
            // 0xF6: the layer's Den, Part 10, Part 6 and E3 on C_l through its guard, before finish
            if let Err(e) = den_layer_guarded(&mut og, &s.chain, st, c.main_root) {
                why(lo, &format!("the 0xF6 Den driver of the layer refused: {e}"));
                return None;
            }
            open_layer_guarded(&mut og, &s.chain, |ch| {
                super::v4drv::finish_layer(u32::from(st.layer), ch, &cst, &cms, &rcl)
                    .ok_or_else(|| super::v4drv::refusal().map_or_else(|| "refused".to_string(), |r| r.line()))
            })
        } else {
            let mut ch = s.chain.clone();
            c2p_verify_any(&mut ch, &cst, &cms, &rcl, &c.opening)
        };
        if let Err(e) = res {
            why(lo, &format!("the C2' opening of the layer's {} commitments refused: {e}", cms.len()));
            return None;
        }
        let n: Vec<String> = shapes.iter().zip(&cl).map(|(x, v)| format!("oracle {} (2^{}, m 2^{}) {} claims", x.0, x.1, x.2, v.len())).collect();
        eprintln!("[SKEL] C2' opening verified (layer {l}): {}", n.join(", "));
    }
    sync_t(t, &s.chain.digest());
    let _tail = crate::profile::scope("vfy.full.tail");
    let Some(roots) = super::bridge_roots_with(st, &sec.roots, pr, sec.c2p.is_some()) else {
        why(lo, "layer roots");
        return None;
    };
    let lig: Vec<&(CommitId, Vec<E>, E)> = s.rec.opens.iter().filter(|o| sec.c2p.is_none() || !is_main(o.0)).collect();
    if lig.len() != sec.opens.len() {
        why(lo, &format!("{} openings asked, {} carried", lig.len(), sec.opens.len()));
        return None;
    }
    for (k, ((id, point, value), pf)) in lig.into_iter().zip(&sec.opens).enumerate() {
        let Some(root) = roots.iter().find(|r| r.0 == *id).map(|r| r.1) else {
            why(lo, &format!("opening {k}: no root for {id:?}"));
            return None;
        };
        absorb_open_frame(t, st.layer, *id, point, *value);
        let c = LigeroCommitment::open(root);
        if !pcs.verify_ext(&c, point, *value, pf, point.len(), t) {
            why(lo, &format!("opening {k} of {id:?} refused by the Ligero verifier"));
            return None;
        }
    }
    eprintln!(
        "[SKEL] full layer verified (layer {l}): {} casts, {} requant heads, {} exp heads, {} openings",
        st.casts.len(),
        st.reqs.len(),
        st.exp_heads(),
        s.rec.opens.len()
    );
    let (total, var, canon) = s.census;
    eprintln!(
        "[SKEL] full section census (layer {l}): {total} B, dedup-variable {var} B, full-path canonical {canon} B, \
         {} phase-1 roots, {} openings",
        sec.roots.len(),
        sec.opens.len()
    );
    taglog_flush();
    if let Err(e) = m.sched.finish() {
        why(lo, &e);
        return None;
    }
    m.slots[l] = None;
    #[cfg(feature = "test-support")]
    crate::a14_trace::layer_end(l as u32);
    Some(())
}

/// W3 seam (`T39 W0 FREEZE`): `v_n3_mode_t` lives in [`super::full_n3`] and is re-exported here.
pub use super::full_n3::v_n3_mode_t;
