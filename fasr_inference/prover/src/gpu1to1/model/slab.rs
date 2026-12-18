//! R-3, R-10, R-12 (g): the LIFO plan of the Secret slab, a host model.
//!
//! A plan is a list of mark, alloc and release steps built from public
//! parameters only. `high_water` replays it as `k2::slab` does (each alloc
//! rounded up to `ALIGN`) and refuses a plan that is not LIFO. `check`
//! refuses a plan whose high-water mark is past a cap; the prover calls it
//! before proving, then makes the slab at that size.
//!
//! Workspaces (R-3): each slab user states its allocations, in order, as a
//! pure function of its shape: `k5_commit_ws`, `a7_padcomb_ws`,
//! `a7_mask_ws`. `port_plan` is the 1:1 port's plan; `v1_plan` is the
//! layer plan of spec R-12 (g) for v1 twins (pads on the host or resident).

use zkml_reduction::hash_pcs::{hiding_pad_len, lc_split};

/// Sub-allocation alignment of the device slab (`k2::slab::ALIGN`).
pub const ALIGN: usize = 256;
/// Bytes of one base element (Goldilocks) and one extension element.
pub const B_BYTES: usize = 8;
pub const E_BYTES: usize = 8 * crate::goldilocks::EXT_DEGREE;

/// One plan step. `Release` pops the last open `Mark`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Mark,
    Alloc(usize),
    Release,
}

/// A LIFO plan; each step has a label for refusal messages.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    steps: Vec<(Step, &'static str)>,
}

/// Bytes the slab takes for an allocation of `bytes` (0 takes `ALIGN`).
pub fn rounded(bytes: usize) -> Option<usize> {
    bytes.max(1).checked_next_multiple_of(ALIGN)
}

impl Plan {
    pub fn new() -> Plan {
        Plan::default()
    }
    pub fn mark(&mut self, at: &'static str) -> &mut Plan {
        self.steps.push((Step::Mark, at));
        self
    }
    pub fn alloc(&mut self, at: &'static str, bytes: usize) -> &mut Plan {
        self.steps.push((Step::Alloc(bytes), at));
        self
    }
    pub fn release(&mut self, at: &'static str) -> &mut Plan {
        self.steps.push((Step::Release, at));
        self
    }
    /// One region: a mark, `allocs` in order, then its release.
    pub fn region(&mut self, at: &'static str, allocs: &[usize]) -> &mut Plan {
        self.mark(at);
        for &b in allocs {
            self.alloc(at, b);
        }
        self.release(at)
    }
    pub fn steps(&self) -> &[(Step, &'static str)] {
        &self.steps
    }

    /// The largest slab top over the plan. Errors: a release with no open
    /// mark, a mark left open at the end, or a size that overflows.
    pub fn high_water(&self) -> Result<usize, String> {
        let (mut top, mut hw) = (0usize, 0usize);
        let mut marks: Vec<usize> = Vec::new();
        for (i, &(st, at)) in self.steps.iter().enumerate() {
            match st {
                Step::Mark => marks.push(top),
                Step::Alloc(b) => {
                    let r = rounded(b).ok_or_else(|| format!("step {i} ({at}): size overflows"))?;
                    top = top.checked_add(r).ok_or_else(|| format!("step {i} ({at}): top overflows"))?;
                    hw = hw.max(top);
                }
                Step::Release => {
                    top = marks.pop().ok_or_else(|| format!("step {i} ({at}): release with no open mark"))?;
                }
            }
        }
        if !marks.is_empty() {
            return Err(format!("{} mark(s) left open at the end", marks.len()));
        }
        Ok(hw)
    }

    /// `high_water`, refused when it is past `cap` (R-10 check).
    pub fn check(&self, cap: usize) -> Result<usize, String> {
        let hw = self.high_water()?;
        if hw > cap {
            return Err(format!("slab plan high-water {hw} B is past the cap {cap} B"));
        }
        Ok(hw)
    }
}

/// Ligero shape of a commitment of `n_vars` (the pin's `lc_split`):
/// `(m_rows, m_cols, pad_cols)`; `pad_cols` is 0 when not hiding.
pub fn ligero_shape(n_vars: usize, queries: usize, hiding: bool) -> (usize, usize, usize) {
    let lc = lc_split(n_vars, queries);
    let pad = if hiding { hiding_pad_len(n_vars, queries) } else { 0 };
    (1usize << (n_vars - lc), 1usize << lc, pad)
}

/// K5 `commit_o` slab form: the pad, the encoding, then its transpose
/// (R-12 (g)); the transpose is as large as the encoding.
pub fn k5_commit_ws(m_rows: usize, m_cols: usize, pad_cols: usize) -> Vec<usize> {
    let mut v = Vec::with_capacity(3);
    if pad_cols > 0 {
        v.push(m_rows * pad_cols * B_BYTES);
    }
    let enc = m_rows * 2 * m_cols * B_BYTES;
    v.push(enc);
    v.push(enc);
    v
}

/// A7 H13 slab form: the stored pad (`m_rows x pad_cols` base elements).
pub fn a7_padcomb_ws(m_rows: usize, pad_cols: usize) -> Vec<usize> {
    vec![m_rows * pad_cols * B_BYTES]
}

/// A7 H14 slab form: message rows `EXT_DEGREE m`, pad rows `EXT_DEGREE
/// pad_cols` (if any), then the interleaved codeword (`n_enc` ext elements).
pub fn a7_mask_ws(m: usize, pad_cols: usize, n_enc: usize) -> Vec<usize> {
    let d = crate::goldilocks::EXT_DEGREE;
    let mut v = vec![d * m * B_BYTES];
    if pad_cols > 0 {
        v.push(d * pad_cols * B_BYTES);
    }
    v.push(n_enc * E_BYTES);
    v
}

/// Public shape of a proof, as the prover binary knows it before proving.
#[derive(Clone, Copy, Debug)]
pub struct ProofShape {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_vocab_vars: usize,
    pub queries: usize,
    /// Any hiding bit set: commitments carry pads, openings masks.
    pub hiding: bool,
}

fn log2_ceil(n: usize) -> usize {
    n.max(1).next_power_of_two().trailing_zeros() as usize
}

pub fn port_max_commit_vars(p: &ProofShape) -> usize {
    let heads = log2_ceil(p.n_q_heads) + p.n_model_vars + p.n_dim_vars;
    [
        p.n_model_vars + p.n_vocab_vars,
        p.n_model_vars + p.n_ff_vars,
        heads,
        p.n_s_vars + p.n_model_vars,
        p.n_s_vars + p.n_ff_vars,
    ]
    .into_iter()
    .max()
    .unwrap_or(0)
}

/// The 1:1 port's plan: every slab region is local to one twin call, so the
/// plan is one region per (user, `n_vars`) up to the bound; its high-water
/// mark is the largest single region.
pub fn port_plan(p: &ProofShape) -> Plan {
    let mut plan = Plan::new();
    for nv in 1..=port_max_commit_vars(p) {
        let (m_rows, m_cols, pad) = ligero_shape(nv, p.queries, p.hiding);
        plan.region("k5.commit", &k5_commit_ws(m_rows, m_cols, pad));
        if p.hiding && pad > 0 {
            plan.region("a7.padcomb", &a7_padcomb_ws(m_rows, pad));
            plan.region("a7.mask", &a7_mask_ws(m_cols, pad, 2 * m_cols));
        }
    }
    plan
}

/// One v1 commitment, bytes on the device during its rows; `col` is the
/// transpose of the encoding, live with it until the root absorb.
#[derive(Clone, Copy, Debug)]
pub struct V1Commit {
    pub pad: usize,
    pub msg: usize,
    pub enc: usize,
    pub col: usize,
}

/// One v1 opening, bytes on the device during it (the pad only under
/// `PadHome::Host`; resident pads are in the layer region).
#[derive(Clone, Copy, Debug)]
pub struct V1Opening {
    pub commit: usize,
    pub enc: usize,
    pub msg: usize,
    pub mask: usize,
}

#[derive(Clone, Debug)]
pub struct V1Layer {
    pub commits: Vec<V1Commit>,
    /// P4 hiding commitments (X1, X3): pad and mask stack stay from X1 to
    /// the last X7 opening; encoding and transpose go at the root absorb.
    pub p4_hiding: Vec<V1Commit>,
    /// P4 openings of the layer body, then the epilogue openings.
    pub openings: Vec<V1Opening>,
}

/// R-12 (b): where pads live between commit and last opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadHome {
    /// Host Secret store, uploaded per opening (option H).
    Host,
    /// One slab region per layer, below every later region (option S).
    Slab,
}

/// Spec R-12 (g): P2 runs `l = 0 .. L-1`, one mark per layer; per commit
/// the pad first, then the encoding and transpose transient, released at
/// the root absorb (b0). P3 head transients are released before P4. P4 runs
/// `l = L-1 .. 0`: a mark at X1 holds the layer's hiding commitments; each
/// opening takes its own region; the X1 mark goes after the last opening,
/// then the layer's resident pads.
pub fn v1_plan(layers: &[V1Layer], head: &[usize], home: PadHome) -> Plan {
    let mut plan = Plan::new();
    for l in layers {
        plan.mark("p2.layer");
        for c in &l.commits {
            match home {
                PadHome::Slab => {
                    plan.alloc("p2.pad", c.pad);
                    plan.region("p2.commit", &[c.msg, c.enc, c.col]);
                }
                PadHome::Host => {
                    plan.region("p2.commit", &[c.pad, c.msg, c.enc, c.col]);
                }
            }
        }
        if home == PadHome::Host {
            plan.release("p2.layer");
        }
    }
    plan.region("p3.head", head);
    for l in layers.iter().rev() {
        plan.mark("p4.x1");
        for h in &l.p4_hiding {
            plan.alloc("p4.x1.pad", h.pad).alloc("p4.x1.mask", h.msg);
            plan.region("p4.x1.commit", &[h.enc, h.col]);
        }
        for o in &l.openings {
            match home {
                PadHome::Slab => plan.region("p4.open", &[o.enc, o.msg, o.mask]),
                PadHome::Host => {
                    let pad = l.commits.get(o.commit).map_or(0, |c| c.pad);
                    plan.region("p4.open", &[o.enc, o.msg, pad, o.mask])
                }
            };
        }
        plan.release("p4.x1");
        if home == PadHome::Slab {
            plan.release("p4.layer_pads");
        }
    }
    plan
}

/// R-10: bytes the host Secret store holds for `layers` before C4
/// (messages, codewords, and the pads under `PadHome::Host`).
pub fn v1_host_store_bytes(layers: &[V1Layer], home: PadHome) -> usize {
    let pad = |c: &V1Commit| if home == PadHome::Host { c.pad } else { 0 };
    layers.iter().flat_map(|l| l.commits.iter()).map(|c| c.msg + c.enc + pad(c)).sum()
}
