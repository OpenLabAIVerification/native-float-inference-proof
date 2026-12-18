use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{MultilinearPcsProve, LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState};
use crate::lookup::Table;
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::resident::reduce::HadamardReduceProofIntoHost as _;
use crate::transcript::Transcript;
use ark_ff::{BigInteger, PrimeField};
use crate::stark::norm::RmsNormProve;
use zkml_reduction::wipe::SecretVec;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub use zkml_reduction::resident::mlp::sound::{
    fp8_of_rank, fp8_rank, silu_content_of, silu_index, silu_prime_public_table,
    silu_prime_spec_public, silu_public_table, silu_spec_of, silu_spec_public,
    silu_table_is_public_silu, verify_mlp_half_sound, verify_mlp_half_sound_general,
    committed_mlp_h_on, committed_mlp_lookup_on, committed_mlp_lookup_version, fold_gate_table,
    fold_gate_witness, mlp_gate_hides, HCommittedProof,
    public_gate_table, verify_gate_logup, GateCastProof, GateLogupProof, MlpFwdExtras,
    MlpHalfDims, MlpHalfFwdClaims, MlpHalfProof, MlpWeightCommitments, SiluContent, SiluIndexSpec,
    SILU_TABLE_LEN,
};
// Only the test build has it: `test-support` is a dev-dependency feature, so the
// symbol does not exist in a production compile of either crate.
#[cfg(test)]
pub(crate) use zkml_reduction::resident::mlp::sound::verify_join_extra_for_test;
// `verify_join_extra` deliberately does NOT appear above. It is `pub(crate)` in
// `zkml-reduction` and stays that way: its only caller outside this module was
// `resident::attn::sound`'s verifier, which crossed in the same commit, so the two
// are now in-crate siblings. A `pub(crate)` helper that becomes `pub` on the way
// into the auditor's TCB is the demotion-becomes-promotion shape; this one did
// not have to.

/// The resident forward witness: every intermediate stays a device handle; the
/// only host objects are the quantized cast output (needed to state the rounding
/// reveal) and the public SiLU table.
// Clone only in tests: a clone would hold unscrubbed host copies (R-SC3).
#[cfg_attr(test, derive(Clone))]
pub struct MlpHalfWitness {
    pub xc: DeviceResident<B>,
    pub xc_q: Vec<Bf16>,
    /// The frac the `xc = bf16(x2)` cast used (a public proof parameter).
    pub xc_frac: u32,
    pub normed: DeviceResident<B>,

    pub normed_edge: Option<NormedEdge>,
    pub gate: DeviceResident<B>,
    /// The exponent at which [`Self::gate`]'s field elements are exact dyadics:
    /// `mul(frac(gemm_operand), frac(Wgate))`, both public leaves.
    ///
    /// It is a STATEMENT parameter, not a diagnostic: the SiLU lookup's bin is a
    /// quantization of the gate's real VALUE ([`silu_index`]), and a field
    /// element does not denote a real number without its denominator. Read by
    /// the verifier through [`Self::silu_index_spec`] and recomputed by EQUALITY
    /// as the `mlp.gate` row of `resident::model::sound::validate_exponents`: the
    /// same treatment `σ` gets, and for the same reason.
    pub gate_frac: u32,
    pub up: DeviceResident<B>,
    pub silu: DeviceResident<B>,
    /// The WIDE SwiGLU product `h = silu ⊙ up`: the VALUE OF RECORD.
    ///
    /// Every non-GEMM consumer reads THIS, never [`Self::h_op`]: the backward's
    /// `hadamard_reduce` splits it into `silu`/`up`, and training's SiLU′ chain
    /// differentiates it. See [`Self::h_op`] for why that distinction is the
    /// whole point of the operand-edge rule.
    pub h: DeviceResident<B>,

    pub h_op: DeviceResident<B>,
    pub h_q: Vec<Fp8>,
    /// The frac the `h_op = fp8(h · 2^s)` cast rounds FROM: the wide `h`'s own
    /// exponent, `scale::guard_budget(hadamard(silu, up))`.
    ///
    /// **It needs an EXPONENT-LEDGER ENTRY, and the earlier claim that it did not
    /// was refuted by the per-tensor scale.** Before the scale this WAS the cast's
    /// declared frac, so `cast_reduce`'s `CAST_FRAC_TAG` absorb covered it. Since
    /// the split ([`cast_h_operand`]) the cast declares [`Self::h_op_frac`]
    /// instead, and `h_frac` reaches the verifier only through the capture: the
    /// same out-of-band, unabsorbed path `scale::ExponentLedger`'s doc names as
    /// the defect it exists to close. `resident::model::sound::exponent_ledger`
    /// therefore carries `mlp.h`, next to the already-ledgered `mlp.xc` and
    /// `layer.x3` (both of which are ALSO cast-consumed: which is what refuted
    /// the "the ledger carries only the fracs no cast consumes" rationale).
    /// Verifier-VALIDATED as the `mlp.h` row of
    /// `resident::model::sound::validate_exponents`.
    pub h_frac: u32,

    pub h_op_frac: u32,

    pub h_op_block: usize,
    /// The frac of [`Self::h_op`] itself ([`crate::cast::blocked_operand_frac`]) ,
    /// one of the two terms of `mlp.out`'s exponent, and the term that widened
    /// when the edge went per-block. Was a flat fp8 `9`.
    pub h_s: u32,
    pub out: DeviceResident<B>,
    /// Public proof parameter: sorted-unique gate values → SiLU outputs.
    pub table: Table<B>,
}

impl MlpHalfWitness {
    /// The buffer the gate/up GEMMs actually multiplied: the fp8 operand when
    /// the input edge is on, the wide `normed` when it is not. ONE accessor, so
    /// the forward, the reduction and the backward cannot disagree about which
    /// tensor the weight claims are about.
    pub fn gemm_operand(&self) -> &DeviceResident<B> {
        match &self.normed_edge {
            Some(e) => &e.op,
            None => &self.normed,
        }
    }

    /// The signed operand-edge scale the MLP half's OUTPUT carries and the
    /// escape-hatch cast has to pay back: `h`'s own (`h_frac − h_op_frac`) PLUS
    /// the input edge's, because `up = normed_op·Wup` denotes `up_real·2^σ` and
    /// the hadamard carries that straight into `h`.
    ///
    /// The GATE branch's copy of `σ` does NOT appear here: the SiLU lookup is
    /// nonlinear, so its scale cannot ride through the table and is paid back at
    /// the gather instead (`silu_spec_of`'s `gate_shift`).
    pub fn operand_shift(&self) -> i64 {
        self.h_frac as i64 - self.h_op_frac as i64
            + self.normed_edge.as_ref().map_or(0, |e| e.scale_shift())
    }

    /// The two public exponents the SiLU spec needs: see [`SiluIndexSpec`].
    pub fn silu_index_spec(&self) -> SiluIndexSpec {
        SiluIndexSpec { gate_frac: self.gate_frac, gate_shift: self.gate_shift() }
    }

    /// The scale the GATE activation carries into the SiLU lookup: the public
    /// parameter [`silu_index`] needs to bin the TRUE pre-activation. Zero
    /// without the input edge.
    pub fn gate_shift(&self) -> i64 {
        self.normed_edge.as_ref().map_or(0, |e| e.scale_shift())
    }
}

/// A committed MLP weight (resident field matrix + Ligero state + commitment).
pub struct CommittedW {
    pub dev: DeviceResident<B>,
    pub prover: LigeroProverState<B>,
    pub c: LigeroCommitment,
}

pub struct MlpHalfWeights<'a> {
    pub gate: &'a CommittedW,
    pub up: &'a CommittedW,
    pub down: &'a CommittedW,
}

pub enum MlpWeightSide<'a> {
    Committed(&'a MlpHalfWeights<'a>),
    Virtual(&'a MlpHalfWeightsVirtual<'a>),
}

impl MlpWeightSide<'_> {
    fn gate_dev(&self) -> &DeviceResident<B> {
        match self {
            Self::Committed(w) => &w.gate.dev,
            Self::Virtual(w) => w.gate,
        }
    }
    fn up_dev(&self) -> &DeviceResident<B> {
        match self {
            Self::Committed(w) => &w.up.dev,
            Self::Virtual(w) => w.up,
        }
    }
    fn down_dev(&self) -> &DeviceResident<B> {
        match self {
            Self::Committed(w) => &w.down.dev,
            Self::Virtual(w) => w.down,
        }
    }
}

/// Fuse a forward claim with the caller's extra claims on the SAME buffer.
///
/// With no extras the base claim passes through untouched: batching a single
/// claim costs a sum-check and states nothing, and skipping it keeps the
/// inference transcript byte-identical. Prover and verifier branch on the same
/// PUBLIC arity (`extra.len()`), so the two cannot diverge.
pub(crate) fn join_extra(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    base: EvalClaim<E>,
    extra: &[EvalClaim<E>],
    t: &mut Transcript,
) -> (EvalClaim<E>, Option<reduce::BatchClaimsProof>) {
    join_extra_at(p, buf, n_vars, base, extra, t, "batch")
}

/// [`join_extra`] at a named port site (q_join).
pub(crate) fn join_extra_at(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    base: EvalClaim<E>,
    extra: &[EvalClaim<E>],
    t: &mut Transcript,
    site: &'static str,
) -> (EvalClaim<E>, Option<reduce::BatchClaimsProof>) {
    if extra.is_empty() {
        return (base, None);
    }
    let mut cs = Vec::with_capacity(1 + extra.len());
    cs.push(base);
    cs.extend_from_slice(extra);
    let (c, pr) = reduce::batch_claims_at(p, buf, n_vars, &cs, t, site);
    (c, Some(pr))
}

pub use zkml_reduction::stark::mlp::base::silu_ref;

/// The tag both MLP forwards use for the SwiGLU product's budget diagnostics, so
/// a `[FRACBUF]` line and a budget panic name the same buffer. It MOVED to
/// `zkml-reduction` so that [`committed_h_refusal`]: raised by the pre-flight
/// and by the prover's post-forward check, neither of which is in this crate ,
/// names the same site as this site's own panic.
pub use zkml_reduction::resident::mlp::sound::H_SITE;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperandEdgeStats {
    /// Elements in the buffer.
    pub n: usize,
    /// Elements whose WIDE value is nonzero.
    pub nonzero: usize,
    /// Nonzero wide elements whose fp8 target is ZERO (underflow).
    pub flushed: usize,

    pub saturated: usize,
    /// Distinct fp8 codes the targets use, out of the 256-value alphabet.
    pub codes: usize,
    /// `log2` of the largest / smallest nonzero target magnitude, floored: the
    /// span of the alphabet the buffer actually occupies.
    pub top_exp2: i32,
    pub bot_exp2: i32,
}

impl OperandEdgeStats {

    pub fn flush_rate(&self) -> f64 {
        if self.nonzero == 0 {
            0.0
        } else {
            self.flushed as f64 / self.nonzero as f64
        }
    }
    pub fn saturate_rate(&self) -> f64 {
        if self.nonzero == 0 {
            0.0
        } else {
            self.saturated as f64 / self.nonzero as f64
        }
    }
    /// Fraction of the 256-code fp8 alphabet the buffer occupies.
    pub fn occupancy(&self) -> f64 {
        self.codes as f64 / 256.0
    }
}

impl std::fmt::Display for OperandEdgeStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "n={} nonzero={} flushed={} ({:.2}%) saturated={} ({:.2}%) codes={}/256 ({:.1}%) \
             span=2^{}..2^{}",
            self.n,
            self.nonzero,
            self.flushed,
            100.0 * self.flush_rate(),
            self.saturated,
            100.0 * self.saturate_rate(),
            self.codes,
            100.0 * self.occupancy(),
            self.bot_exp2,
            self.top_exp2,
        )
    }
}

pub fn operand_edge_stats(wide: &[B], wide_frac: u32, op_frac: u32, q: &[Fp8]) -> OperandEdgeStats {
    operand_edge_stats_blocked(wide, wide_frac, &[op_frac], wide.len().max(1), q)
}

pub fn operand_edge_stats_blocked(
    wide: &[B],
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    q: &[Fp8],
) -> OperandEdgeStats {
    use crate::dyadic::Dyadic;
    let (sat_m, sat_k) = <Fp8 as Dyadic>::max_dyadic();
    // The largest finite fp8 magnitude, expressed as an INTEGER at the block's
    // `op_frac`: `sat_m·2^sat_k · 2^op_frac`. A wide magnitude above it is clamped.
    let clamp_at = |op_frac: u32| -> Option<u128> {
        let sat_shift = sat_k as i64 + op_frac as i64;
        (0..127).contains(&sat_shift).then(|| (sat_m as u128) << (sat_shift as u32))
    };
    // Counts, a set union, a max and a min: order-free, so the parallel fold is exact.
    use rayon::prelude::*;
    #[derive(Clone)]
    struct Acc {
        nonzero: usize,
        saturated: usize,
        flushed: usize,
        seen: [bool; 256],
        top: i32,
        bot: i32,
    }
    let new_acc = || Acc { nonzero: 0, saturated: 0, flushed: 0, seen: [false; 256], top: i32::MIN, bot: i32::MAX };
    const CH: usize = 1 << 14;
    let acc = wide
        .par_chunks(CH)
        .enumerate()
        .map(|(ci, c)| {
            let mut a = new_acc();
            for (j, &v) in c.iter().enumerate() {
                let i = ci * CH + j;

                let mag = crate::wide::decompose_exact_dyadic::<B>(v, wide_frac, 64).map(|(_, m)| m);
                let wide_nonzero = mag.is_some_and(|m| m != 0);
                if wide_nonzero {
                    a.nonzero += 1;
                }
                if let (Some(m), Some(limit)) = (mag, clamp_at(fracs[(i / block).min(fracs.len() - 1)])) {
                    if m as u128 > limit {
                        a.saturated += 1;
                    }
                }
                let Some(&t) = q.get(i) else { continue };
                let (_, m, k) = t.dyadic();
                if m == 0 {
                    if wide_nonzero {
                        a.flushed += 1;
                    }
                    continue;
                }
                a.seen[(t.to_bits() & 0xff) as usize] = true;
                // floor(log2(m·2^k)) = (bits(m) − 1) + k
                let e = (32 - m.leading_zeros()) as i32 - 1 + k;
                a.top = a.top.max(e);
                a.bot = a.bot.min(e);
            }
            a
        })
        .reduce(new_acc, |mut x, y| {
            x.nonzero += y.nonzero;
            x.saturated += y.saturated;
            x.flushed += y.flushed;
            for (s, t) in x.seen.iter_mut().zip(y.seen.iter()) {
                *s |= *t;
            }
            x.top = x.top.max(y.top);
            x.bot = x.bot.min(y.bot);
            x
        });
    let mut st = OperandEdgeStats {
        n: wide.len(),
        nonzero: acc.nonzero,
        saturated: acc.saturated,
        flushed: acc.flushed,
        top_exp2: acc.top,
        bot_exp2: acc.bot,
        ..Default::default()
    };
    let seen = acc.seen;
    st.codes = seen.iter().filter(|b| **b).count();
    if st.codes == 0 {
        st.top_exp2 = 0;
        st.bot_exp2 = 0;
    }
    st
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupedEdgeStats {
    pub group: usize,
    pub groups: usize,
    pub nonzero: usize,
    pub flushed: usize,
    /// Spread of the per-group operand fracs, `max − min`. This is the number
    /// that PRICES the granularity: it is the extra mantissa width a common-frac
    /// representation of the scaled buffer would need, and the reason a finer
    /// grouping is not free.
    pub frac_lo: u32,
    pub frac_hi: u32,
}

impl GroupedEdgeStats {
    pub fn flush_rate(&self) -> f64 {
        if self.nonzero == 0 { 0.0 } else { self.flushed as f64 / self.nonzero as f64 }
    }
    pub fn frac_spread(&self) -> u32 {
        self.frac_hi.saturating_sub(self.frac_lo)
    }
}

impl std::fmt::Display for GroupedEdgeStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "group={} ({} groups) flushed={} ({:.2}%) op_frac {}..{} (spread {})",
            self.group,
            self.groups,
            self.flushed,
            100.0 * self.flush_rate(),
            self.frac_lo,
            self.frac_hi,
            self.frac_spread(),
        )
    }
}

pub fn group_operand_fracs<T: crate::dyadic::Dyadic>(
    wide: &[B],
    wide_frac: u32,
    group: usize,
) -> Vec<u32> {
    assert!(group > 0, "group size must be positive");
    wide.chunks(group)
        .map(|c| crate::scale::operand_frac::<T>(crate::scale::max_magnitude_at(c, crate::scale::Frac(wide_frac))))
        .collect()
}

/// Counterfactual flush at a granularity, on a buffer the caller already holds.
/// Pure and allocation-light; no cast, no device traffic.
pub fn grouped_edge_stats(wide: &[B], wide_frac: u32, group: usize) -> GroupedEdgeStats {
    use crate::dyadic::Dyadic;
    let fracs = group_operand_fracs::<Fp8>(wide, wide_frac, group);
    let mut st = GroupedEdgeStats {
        group,
        groups: fracs.len(),
        frac_lo: u32::MAX,
        frac_hi: 0,
        ..Default::default()
    };
    for (c, &f) in wide.chunks(group).zip(&fracs) {
        st.frac_lo = st.frac_lo.min(f);
        st.frac_hi = st.frac_hi.max(f);
        for &v in c {
            let Some((sign, mag)) = crate::wide::decompose_exact_dyadic::<B>(v, wide_frac, 64)
            else {
                continue;
            };
            if mag == 0 {
                continue;
            }
            st.nonzero += 1;
            let (_, m, _) = Fp8::quantize_dyadic(sign, mag, -(f as i32)).dyadic();
            if m == 0 {
                st.flushed += 1;
            }
        }
    }
    if fracs.is_empty() {
        st.frac_lo = 0;
    }
    st
}

pub fn trace_group_sweep(
    p: &mut GpuPipeline,
    site: &str,
    wide_dev: &DeviceResident<B>,
    wide_frac: u32,
    cols: usize,
) {
    if !crate::runtime::flag("ZKML_OPERAND_GROUPS") {
        return;
    }
    let wide = &p.materialize_secret(wide_dev);
    let mut groups = vec![wide.len()];
    if cols > 0 && cols < wide.len() {
        groups.push(cols);
    }
    for g in [512usize, 128, 32] {
        if g < wide.len() {
            groups.push(g);
        }
    }
    for g in groups {
        eprintln!("[OPERAND-GROUPS] {site}: {}", grouped_edge_stats(wide, wide_frac, g));
    }
    // The CHANNEL (strided) counterfactual, which the GEMM cannot consume: it is
    // here only to diagnose WHERE the dynamic range lives: contiguous groups can
    // only help if the outliers are localized in the layout the GEMM allows.
    if cols > 0 && cols < wide.len() {
        let rows = wide.len() / cols;
        let mut transposed = vec![B::from(0u64); wide.len()];
        for r in 0..rows {
            for c in 0..cols {
                transposed[c * rows + r] = wide[r * cols + c];
            }
        }
        eprintln!(
            "[OPERAND-GROUPS] {site}: per-CHANNEL (strided, NOT GEMM-consumable) {}",
            grouped_edge_stats(&transposed, wide_frac, rows)
        );
    }
}

/// Everything the operand edge produces. A struct rather than a 6-tuple because
/// two of the fields are exponents that must NOT be confused
/// (`fix-one-grep-for-siblings`: four of this repo's soundness defects were a
/// wrong `u32` reaching a scale parameter).
pub struct OperandEdge {

    pub h_op: DeviceResident<B>,
    /// Its quantized values: the cast reveal's TARGETS. Each was rounded at its
    /// OWN block's frac, so this vector is not on one grid: read
    /// [`Self::block_fracs`] alongside it.
    pub h_q: Vec<Fp8>,
    /// The WIDE `h`'s own exponent (the tightened analytic). The frac the cast's
    /// revealed magnitudes are stated at, and the frac the claim above the cast
    /// is about.
    pub h_frac: u32,

    pub h_s: u32,

    pub h_op_frac: u32,

    pub block_fracs: SecretVec<u32>,
    /// Elements per block: [`crate::scale::operand_block`] of the buffer length,
    /// i.e. a public function of the shape.
    pub block: usize,
    pub stats: OperandEdgeStats,

    pub per_tensor_stats: OperandEdgeStats,

    pub out_bound_bits: Option<u32>,
}

impl OperandEdge {
    /// The signed scale exponent `s = h_frac − h_op_frac`: `h_op ≈ h · 2^s`.
    pub fn scale_shift(&self) -> i64 {
        self.h_frac as i64 - self.h_op_frac as i64
    }

    pub fn spread(&self) -> u32 {
        self.h_op_frac.saturating_sub(self.block_fracs.iter().copied().min().unwrap_or(0))
    }
}

/// **THE INTEGER READING OF THE RE-EMBEDDED OPERAND AT `h_s`.** Two numbers, and
/// the second is the one [`guard_operand_spread`] is built on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperandReading {
    /// The widest single integer mantissa `max_i |h_op_i|·2^h_s`, in bits. This
    /// is the `operand N bits` the `[OPERAND-EDGE]` line reports (and what the
    /// down-GEMM's balanced-limb count is a function of), now available without a
    /// D→H read-back of `h_op`.
    pub max_bits: u32,

    pub row_l1_bits: u32,

    pub max_mag: u128,
    /// The widest row's L1 itself, EXACT rather than rounded to a bit width.
    ///
    /// Carried because the bit width is far too coarse to gate the closed form
    /// against the buffer it is a closed form OF: on a spread fixture the loud
    /// block owns the top bit, so an error in every QUIET element's per-block
    /// residual moves nothing that `row_l1_bits` can see. It survived a mutation
    /// that dropped the residual entirely. This does not.
    pub row_l1: u128,
}

pub fn operand_reading(
    q: &[Fp8],
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
    operand_frac: u32,
    contract: usize,
) -> OperandReading {
    let bits = |x: u128| 128 - x.leading_zeros();
    let (mut max_m, mut max_l1, mut l1) = (0u128, 0u128, 0u128);
    for (i, t) in q.iter().enumerate() {
        let (_, m, k) = t.dyadic();
        if m != 0 {
            let d = tensor_frac as i64 - fracs[i / block] as i64;
            let e = operand_frac as i64 + k as i64 - d;
            debug_assert!(
                e >= 0,
                "operand_reading: element {i} needs 2^{e} at frac {operand_frac} — \
                 `blocked_operand_frac` is the MAX of `d − k`, so this cannot be negative \
                 unless the frac and the targets came from different casts"
            );
            let mag = (m as u128) << e.max(0) as u32;
            max_m = max_m.max(mag);
            l1 += mag;
        }
        if contract > 0 && (i + 1) % contract == 0 {
            max_l1 = max_l1.max(l1);
            l1 = 0;
        }
    }
    let row_l1 = max_l1.max(l1);
    OperandReading {
        max_bits: bits(max_m),
        row_l1_bits: bits(row_l1),
        max_mag: max_m,
        row_l1,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DownMantissaBits(u32);

impl DownMantissaBits {
    /// **THE REFERENCE READING**: its own scan of `wdown`, via
    /// [`crate::scale::required_mantissa_bits`]. What the unit gates use, and what
    /// [`Self::from_leaf`] is gated against.
    pub fn scan(wdown: &[B], down_frac: crate::scale::Frac) -> Self {
        let _g = crate::profile::scope("wit.opedge.wdownbits");
        Self(crate::scale::required_mantissa_bits(wdown, down_frac))
    }

    pub fn from_leaf(reading: crate::scale::LeafReading) -> Self {
        Self(reading.mantissa_bits())
    }

    /// The same reading `d` fracs finer: a nonzero widest mantissa gains `d` bits.
    pub fn widened(self, d: u32) -> Self {
        Self(if self.0 == 0 { 0 } else { self.0 + d })
    }

    pub fn get(self) -> u32 {
        self.0
    }
}

pub fn guard_operand_spread(
    edge: &OperandEdge,
    down: DownMantissaBits,
    down_frac: u32,
    d_ff: usize,
) -> (u32, OperandReading) {
    let op = {
        let _g = crate::profile::scope("wit.opedge.rowl1");
        match crate::gpu1to1_hook!(A8, "a8.opedge", crate::gpu1to1::a8::hook_opedge(
            &edge.h_q, &edge.block_fracs, edge.block, edge.h_op_frac, edge.h_s, d_ff)) {
            Some(r) => r,
            None => operand_reading(
            &edge.h_q,
            &edge.block_fracs,
            edge.block,
            edge.h_op_frac,
            edge.h_s,
            d_ff,
        ),
        }
    };
    let down_bits = down.get();
    let implied = op.row_l1_bits + down_bits;
    if implied > crate::scale::MANTISSA_BITS {
        let lo = edge.block_fracs.iter().copied().min().unwrap_or(0);
        let hi = edge.block_fracs.iter().copied().max().unwrap_or(0);
        panic!(
            "{H_SITE}: the BLOCK SPREAD is {} and that does not fit. tensor_frac {} over \
             {} blocks of {} with block_frac {lo}..{hi}; h_s = {} (spread + fp8 alphabet), \
             so the operand's widest element is {} bits and its widest CONTRACTED ROW sums \
             to {} bits, which against Wdown's widest {down_bits} bits (frac {down_frac}, \
             d_ff {d_ff}) puts mlp.out at up to {} + {down_bits} = {implied} mantissa bits \
             against a {}-bit budget.\n\
             This is a TRUE upper bound (triangle inequality on the row L1), so it cannot \
             be argued away by the data: the down-GEMM's cast reveal WILL fail to decode.\n\
             The spread is a pure function of the ACTIVATION's dynamic range — no protocol \
             constant bounds it, so do NOT raise MANTISSA_BITS (63 and 64 are vacuous over \
             Goldilocks). Check the activation range and the down projection.",
            edge.spread(),
            edge.h_op_frac,
            edge.block_fracs.len(),
            edge.block,
            edge.h_s,
            op.max_bits,
            op.row_l1_bits,
            op.row_l1_bits,
            crate::scale::MANTISSA_BITS,
        );
    }
    (implied, op)
}

// **MOVED to `zkml_reduction::resident::mlp::sound`**: `out_cast_fracs` is read
// by `resident::layer_sound`'s verifier to rebuild the escape-hatch cast's two
// fracs, so it crossed with it.
pub use zkml_reduction::resident::mlp::sound::out_cast_fracs;

/// CC-48 prover twin of `zkml_reduction::resident::mlp::sound::normed_exhibit_arm`: the NORMED exhibit
/// (argmax `(i, sign, mag)` of the secret `normed`) is emitted on the committed arm at every byte
/// but exact `0xF6`, where it is absent. The key is a parameter for the failing controls.
pub fn normed_exhibit_emitted_core(applies: &dyn Fn(u8) -> bool, stmt: u8, committed: bool) -> bool {
    committed && !applies(stmt)
}

/// [`normed_exhibit_emitted_core`] keyed on the exact byte `0xF6` (`is_v6zk`).
pub fn normed_exhibit_emitted(stmt: u8, committed: bool) -> bool {
    normed_exhibit_emitted_core(&zkml_verifier::fasr_next::is_v6zk, stmt, committed)
}

pub const NORMED_SITE: &str = "mlp normed (rmsnorm) [operand edge]";

/// **THE INPUT OPERAND EDGE**: everything the `normed → fp8` cast produces.
/// The twin of [`OperandEdge`] at the other end of the MLP half; a distinct type
/// because its four exponents must not be confusable with `h`'s four
/// (`fix-one-grep-for-siblings`).
#[derive(Clone)]
pub struct NormedEdge {
    /// The resident fp8 operand: the gate/up GEMMs' left factor.
    pub op: DeviceResident<B>,
    /// Its quantized values: the cast reveal's TARGETS.
    pub q: Vec<Fp8>,
    /// The WIDE `normed`'s own exponent. Unlike `h`'s, this is not a TIGHTENED
    /// analytic but an EXACT equality: `normed = xc · rf` is a product of two
    /// exact dyadics, so `scale::rowscale(frac(xc), frac(rf))` is the answer and
    /// `validate_exponents` checks it as one (no bound, no maximal-tightening
    /// statistic, nothing left to net (3)).
    pub frac: u32,
    /// **THE PER-TENSOR SCALE** (§2.2): the frac the TARGETS are stated at, so
    /// `op` denotes `normed · 2^(frac − op_frac)`. Verifier-recomputed by
    /// EQUALITY off the reveal's widest magnitude ([`crate::scale::operand_frac`]).
    pub op_frac: u32,
    /// The fp8 FORMAT frac of the targets: the operand's grid, and the term the
    /// `gate`/`up` exponents are `mul`'d from.
    pub s: u32,
    pub stats: OperandEdgeStats,
}

impl NormedEdge {
    /// The signed scale exponent `σ = frac − op_frac`: `op ≈ normed · 2^σ`.
    pub fn scale_shift(&self) -> i64 {
        self.frac as i64 - self.op_frac as i64
    }
}

pub fn cast_normed_operand(
    p: &mut GpuPipeline,
    normed: &DeviceResident<B>,
    frac: crate::scale::Frac,
) -> NormedEdge {
    cast_normed_operand_at(zkml_reduction::skel::stmt_version(), p, normed, frac)
}

/// [`cast_normed_operand`] at statement byte `stmt`. At exact `0xF6` the scale is the F-1
/// constant `FRAC_NORMED_OP`; a fit above it stops the forward by `NAME_NORMED_OP_CLASS` only.
pub(crate) fn cast_normed_operand_at(
    stmt: u8,
    p: &mut GpuPipeline,
    normed: &DeviceResident<B>,
    frac: crate::scale::Frac,
) -> NormedEdge {
    let host = p.materialize_secret(normed);
    crate::scale::trace_buffer(NORMED_SITE, &host);
    crate::scale::trace_magnitude(NORMED_SITE, &host, frac);
    let bits = crate::scale::required_mantissa_bits(&host, frac);
    if zkml_verifier::fasr_next::is_v6zk(stmt) {
        // Over budget is also above T: the class text, no bit count.
        if bits > crate::scale::MANTISSA_BITS {
            panic!("{}", zkml_verifier::frac_table_v6::NAME_NORMED_OP_CLASS);
        }
    } else {
        crate::scale::check_headroom(NORMED_SITE, bits);
    }
    let max_mag = crate::scale::max_magnitude_at(&host, frac);
    let op_frac = zkml_verifier::frac_table_v6::normed_op_declared_at(stmt, crate::scale::operand_frac::<Fp8>(max_mag))
        .unwrap_or_else(|name| panic!("{name}"));
    let (op, q) = p.cast_resident_scaled::<Fp8>(normed, frac.get(), op_frac);
    // The alphabet frac AS THE LEDGER WILL READ IT (`faithful_inference`'s
    // `ledger_operand_frac`): on the committed B3 arm the proof
    // carries no targets, so both sides take the format's finest grid.
    let s = if zkml_reduction::resident::mlp::sound::committed_normed_arm() {
        zkml_reduction::resident::model::sound::committed_alphabet_frac().get()
    } else {
        crate::scale::quantized_frac(&q).get()
    };
    let stats = operand_edge_stats(&host, frac.get(), op_frac, &q);
    if crate::runtime::flag("ZKML_PROFILE") || crate::runtime::flag("ZKML_FRAC_TRACE") {
        eprintln!(
            "[OPERAND-EDGE] {NORMED_SITE}: normed_frac {} -> op_frac {op_frac} \
             (scale 2^{}) | normed_s {s} | {stats}",
            frac.get(),
            frac.get() as i64 - op_frac as i64,
        );
    }
    NormedEdge { op, q, frac: frac.get(), op_frac, s, stats }
}

/// The WF hedge scan: `(h_frac, h_op_frac, block_fracs)`, or `None` for the pin body.
#[cfg(feature = "cuda_kernels")]
fn wf_hedge(
    p: &mut GpuPipeline,
    h: &DeviceResident<B>,
    analytic: crate::scale::Frac,
    block: usize,
    declared: bool,
) -> Option<(u32, u32, Vec<u32>)> {
    crate::gpu1to1_hook!(Wf, "wf.hedge", crate::gpu1to1::wf::hook_hedge(p, h, analytic, block, declared))
        .map(|t| (t.h_frac, t.h_op_frac, t.block_fracs))
}

#[cfg(not(feature = "cuda_kernels"))]
fn wf_hedge(
    _p: &mut GpuPipeline,
    _h: &DeviceResident<B>,
    _analytic: crate::scale::Frac,
    _block: usize,
    _declared: bool,
) -> Option<(u32, u32, Vec<u32>)> {
    None
}

pub fn cast_h_operand(
    p: &mut GpuPipeline,
    h: &DeviceResident<B>,
    analytic: crate::scale::Frac,
) -> OperandEdge {
    // THE DIAGNOSTIC SWITCH: the edge statistics below need the host copy and
    // the trace prints need it too; the twin scan below needs neither.
    let want_stats = cfg!(test) || crate::runtime::flag("ZKML_FRAC_TRACE");
    let block = crate::scale::operand_block(h.len());
    let twin = if want_stats { None } else { wf_hedge(p, h, analytic, block, zkml_reduction::skel::h_analytic_on()) };
    let (h_host, h_frac, h_op_frac, block_fracs) = match twin {
        Some((h_frac, h_op_frac, block_fracs)) => (crate::gpu_pipeline::MaterializedSecret::empty(), h_frac, h_op_frac, SecretVec::new(block_fracs)),
        None => {
            let h_host = p.materialize_secret(h);
            crate::scale::trace_buffer(H_SITE, &h_host);
            crate::scale::trace_magnitude(H_SITE, &h_host, analytic);
            let h_frac = crate::scale::guard_budget(H_SITE, &h_host, analytic)
                .unwrap_or_else(|e| {
                    panic!(
                        "{e} — the SwiGLU product at its ANALYTIC frac {}: the exponent chain \
                         silu(table) ⊙ up(normed·Wup) is wrong upstream",
                        analytic.get()
                    )
                })
                .get();
            // Option (c) declares the analytic frac (rule L6'), not the tight one.
            let h_frac = if zkml_reduction::skel::h_analytic_on() { analytic.get() } else { h_frac };
            // THE SCALE. Deterministic from the buffer's widest integer magnitude at its
            // own frac: the same quantity the verifier recomputes off the cast reveal.
            // The magnitudes the reveal will carry: the ONE quantity both the per-tensor
            // scale and every per-block scale is a function of, so prover and verifier
            // derive all of them from the same integers.
            // Secret class (W-dependent magnitudes): scrubbed on drop.
            let mags: SecretVec<u64> = SecretVec::new({
                use rayon::prelude::*;
                // The pow2 lookup is an atomic registry walk: hoisted out of the map.
                let p2 = crate::wide::pow2::<B>(h_frac as i32);
                h_host
                    .par_iter()
                    .with_min_len(1 << 14)
                    .map(|&v| {
                        let d = crate::wide::decompose_exact_dyadic_at::<B>(v, p2, 64);
                        if zkml_reduction::skel::h_analytic_on() {
                            d.expect("mlp.h decodes at the analytic frac in 64 bits").1
                        } else {
                            d.map_or(0, |(_, m)| m)
                        }
                    })
                    .collect::<Vec<u64>>()
            });
            let h_op_frac = crate::scale::operand_frac::<Fp8>(mags.iter().copied().max().unwrap_or(0));

            let block_fracs = SecretVec::new(crate::scale::block_operand_fracs::<Fp8>(&mags, block));
            (h_host, h_frac, h_op_frac, block_fracs)
        }
    };
    // CC-70 (exact 0xF6): the tensor frac is the class constant 44 (a fit above it refuses by name
    // before the cast) and each block frac is floored at 27; `h_s` is then 9 + 44 - 27 = 26.
    let stmt = zkml_reduction::skel::stmt_version();
    let floor = zkml_verifier::frac_table_v6::h_block_floor_at(stmt);
    let mut block_fracs = block_fracs;
    let h_op_frac = if floor > 0 {
        let f = zkml_verifier::frac_table_v6::h_op_declared_at(stmt, h_op_frac).unwrap_or_else(|name| panic!("{name}"));
        // Floor in place: no second host copy of the block fits.
        block_fracs.iter_mut().for_each(|b| *b = (*b).max(floor));
        f
    } else {
        h_op_frac
    };
    let (h_op, h_q) = p.cast_resident_blocked::<Fp8>(h, h_frac, &block_fracs, block, h_op_frac);

    let n_vars = h.len().trailing_zeros() as usize;
    let h_s = if floor > 0 {
        zkml_verifier::frac_table_v6::FRAC_H_OP_S_V6
    } else if zkml_reduction::skel::silu_swap_on()
        || zkml_reduction::resident::mlp::sound::committed_h_arm(n_vars, h_op_frac)
    {
        zkml_reduction::resident::mlp::sound::committed_blocked_operand_frac(&block_fracs, h_op_frac)
    } else {
        crate::cast::blocked_operand_frac::<Fp8>(&h_q, &block_fracs, block, h_op_frac)
    };

    let stats = if want_stats {
        operand_edge_stats_blocked(&h_host, h_frac, &block_fracs, block, &h_q)
    } else {
        OperandEdgeStats::default()
    };

    let per_tensor_stats = if want_stats {
        let q1 = crate::cast::cast_values_scaled_checked::<B, Fp8>(&h_host, h_frac, h_op_frac)
            .expect("the per-tensor counterfactual decodes the same buffer the blocked cast did");
        operand_edge_stats(&h_host, h_frac, h_op_frac, &q1)
    } else {
        OperandEdgeStats::default()
    };
    let lo = block_fracs.iter().copied().min().unwrap_or(0);
    let hi = block_fracs.iter().copied().max().unwrap_or(0);
    if want_stats {

        eprintln!(
            "[OPERAND-EDGE] {H_SITE}: h_frac {h_frac} -> h_op_frac {h_op_frac} \
             (scale 2^{}) | block {block} x{} block_frac {lo}..{hi} (SPREAD {}) | h_s {h_s} \
             | {stats}",
            h_frac as i64 - h_op_frac as i64,
            block_fracs.len(),
            h_op_frac.saturating_sub(lo),
        );
        eprintln!(
            "[OPERAND-EDGE] {H_SITE}: per-TENSOR counterfactual (wall #6 before): \
             flushed {} ({:.2}%) codes {}/256",
            per_tensor_stats.flushed,
            100.0 * per_tensor_stats.flush_rate(),
            per_tensor_stats.codes,
        );
    }
    OperandEdge {
        h_op,
        h_q,
        h_frac,
        h_s,
        h_op_frac,
        block_fracs,
        block,
        stats,
        per_tensor_stats,
        out_bound_bits: None,
    }
}

pub fn cast_h_operand_guarded(
    p: &mut GpuPipeline,
    h: &DeviceResident<B>,
    analytic: crate::scale::Frac,
    down: DownMantissaBits,
    down_frac: u32,
    d_ff: usize,
) -> OperandEdge {
    let mut edge = cast_h_operand(p, h, analytic);

    let (bound, op) = guard_operand_spread(&edge, down, down_frac, d_ff);
    if crate::runtime::flag("ZKML_PROFILE") || crate::runtime::flag("ZKML_FRAC_TRACE") {
        let limbs = crate::ozaki_grad::balanced_limb_count_exact(op.max_mag);
        eprintln!(
            "[OUT-BUDGET] {H_SITE}: operand {} bits = {limbs} int8 limbs | row-L1 {} bits \
             (d_ff {d_ff}) + Wdown {} bits (frac {down_frac}) = mlp.out <= {bound} of {} — \
             the forward asserts the MEASURED width against this",
            op.max_bits,
            op.row_l1_bits,
            bound - op.row_l1_bits,
            crate::scale::MANTISSA_BITS,
        );
    }
    edge.out_bound_bits = Some(bound);
    edge
}

pub fn reference_operand_edge_field(h: &[B], h_frac: u32) -> Vec<B> {
    let mags: Vec<u64> = h
        .iter()
        .map(|&v| crate::wide::decompose_exact_dyadic::<B>(v, h_frac, 64).map_or(0, |(_, m)| m))
        .collect();
    let tensor_frac = crate::scale::operand_frac::<Fp8>(mags.iter().copied().max().unwrap_or(0));
    let block = crate::scale::operand_block(h.len());
    let fracs = crate::scale::block_operand_fracs::<Fp8>(&mags, block);
    // THE INDEPENDENT RE-DERIVATION (see above): quantize at this element's own
    // block frac, re-embed by this element's own residual `tensor_frac − block
    // frac`. Deliberately not `cast::cast_values_blocked_checked` +
    // `cast::blocked_operand_field`, which is what the prover runs.
    h.iter()
        .enumerate()
        .map(|(i, &v)| {
            let g = fracs[i / block];
            let (sign, mag) =
                crate::wide::decompose_exact_dyadic::<B>(v, h_frac, crate::scale::MANTISSA_BITS)
                    .expect("reference: the SwiGLU product decodes at its scanned frac");
            let q = Fp8::quantize_dyadic(sign, mag, -(g as i32));
            q.to_field::<B>() * crate::wide::pow2::<B>(-(tensor_frac as i32 - g as i32))
        })
        .collect()
}

/// Run the MLP half forward RESIDENT with faithful lookup semantics, returning
/// the witness the reduction consumes. `x2` is the resident block input (exact
/// dyadic at `x2_frac`); `rf` is the public per-row RMSNorm scalar.
#[allow(clippy::too_many_arguments)]
pub fn mlp_half_forward_sound(
    p: &mut GpuPipeline,
    x2: &DeviceResident<B>,
    x2_frac: u32,
    rf: &[B],
    w: &MlpHalfWeights<'_>,
    dims: MlpHalfDims,
    silu_out: &dyn Fn(B) -> B,
) -> MlpHalfWitness {
    mlp_half_forward_sound_virtual(
        p,
        x2,
        x2_frac,
        rf,
        &MlpHalfWeightsVirtual { gate: &w.gate.dev, up: &w.up.dev, down: &w.down.dev },
        dims,
        silu_out,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn mlp_half_forward_sound_virtual(
    p: &mut GpuPipeline,
    x2: &DeviceResident<B>,
    x2_frac: u32,
    rf: &[B],
    w: &MlpHalfWeightsVirtual<'_>,
    dims: MlpHalfDims,
    silu_out: &dyn Fn(B) -> B,
) -> MlpHalfWitness {
    let (s, dm, dff) =
        (1usize << dims.n_s_vars, 1usize << dims.n_model_vars, 1usize << dims.n_ff_vars);
    assert_eq!(x2.len(), s * dm, "x2 shape");
    assert_eq!(rf.len(), s, "one rsqrt scalar per row");
    assert_eq!(w.gate.len(), dm * dff, "Wgate shape (dm × dff)");
    assert_eq!(w.up.len(), dm * dff, "Wup shape (dm × dff)");
    assert_eq!(w.down.len(), dff * dm, "Wdown shape (dff × dm)");

    let (xc, xc_q) = p.cast_resident::<Bf16>(x2, x2_frac);
    let normed = p.rmsnorm_resident(&xc, rf, s, dm);
    let gate = p.witness_gemm(&normed, w.gate, dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    let up = p.witness_gemm(&normed, w.up, dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);

    // Faithful SiLU lookup: the PUBLIC table is the sorted-unique gate values →
    // their bf16 SiLU outputs (the host faithful MLP's construction), so the
    // gather is a real table lookup a lookup argument can bind.
    // LAZY-safe: `gate` is a device-only witness buffer under the lazy policy, so
    // read it once through the pipeline rather than through `host_view`.
    let gate_h = p.materialize_secret(&gate);
    // `normed` is this forward's GEMM operand (no input edge here), so BOTH the
    // `h` analytic below and the gate's own exponent hang off `rowscale(xc, rf)`.
    let normed_frac = {
        use crate::scale::{leaf_frac, rowscale};
        rowscale(
            crate::scale::quantized_frac(&xc_q),
            leaf_frac(rf).expect("MLP rsqrt row scalar is a bounded dyadic leaf"),
        )
    };
    // The exponent the SiLU lookup bins the gate at: see `MlpHalfWitness::gate_frac`.
    // Hoisted above the gather because the committed arm's binning needs it.
    let gate_frac = {
        let gate_host = p.materialize_secret(w.gate);
        let s_gate = crate::scale::leaf_frac(&gate_host).expect("Wgate is a bounded dyadic leaf");
        crate::scale::mul(normed_frac, s_gate).get()
    };
    // THE COMMITTED MLP-LOOKUP DISCHARGE (`committed_mlp_lookup_on`): the 256-row
    // DERIVED table in place of the witness's own pre-activations. `gate_shift` is
    // ZERO on this forward: the training twin runs with the input operand edge
    // off (`normed_edge: None` below): so the abscissae are the fp8 alphabet
    // itself. The gathered `silu` is bit-identical either way; what moves is which
    // row the perm names.
    let (table, perm) = if committed_mlp_lookup_on() {
        let tbl = public_gate_table(silu_out, 0)
            .expect("the public gate table is derivable at gate_shift = 0");
        let gq: Vec<B> = gate_h
            .iter()
            .map(|&v| {
                <Fp8 as crate::dyadic::Dyadic>::to_field::<B>(fp8_of_rank(silu_index(
                    v, gate_frac, 0,
                )))
            })
            .collect();
        let pm = crate::lookup::table_perm(&gq, &tbl);
        (tbl, pm)
    } else {
        let tbl = silu_table_for(&gate_h, silu_out);
        let pm = crate::lookup::table_perm(&gate_h, &tbl);
        (tbl, pm)
    };
    let table_dev = p.upload_base(&table.outputs);
    let silu = p.gather_resident(&table_dev, &perm);

    let h = p.hadamard_resident(&silu, &up);

    // THE OPERAND EDGE (CODESIGN §2.1). `h` stays the value of record above; the
    // fp8 copy below is the down-GEMM's operand and nothing else.
    //
    // The analytic frac of `h`, from PUBLIC leaves, mirroring the chain
    // `resident::model::faithful_inference::mlp_block_forward_resident` computes:
    //   xc(format) → normed(·rf) → up(·Wup) → h(⊙silu).
    // `Wup` here is a device handle rather than an `&[Fp8]`, so its leaf exponent
    // is read off the FIELD embedding by the mantissa-minimising `leaf_frac` ,
    // the same reading the production forward's `leaf()` closure makes.
    let up_host = p.materialize_secret(w.up);
    let analytic = {
        use crate::scale::{gather, hadamard, leaf_frac, mul, Frac};
        let s_up = leaf_frac(&up_host).expect("Wup is a bounded dyadic leaf");
        let silu_frac =
            gather(leaf_frac(&table.outputs).expect("SiLU table is a bounded dyadic leaf"));
        hadamard(silu_frac, mul(normed_frac, Frac(s_up.get())))
    };
    let edge = cast_h_operand(p, &h, analytic);
    let OperandEdge { h_op, h_q, h_frac, h_op_frac, h_s, block: h_op_block, .. } = edge;

    let out = p.witness_gemm(&h_op, w.down, dims.n_s_vars, dims.n_ff_vars, dims.n_model_vars);
    MlpHalfWitness {
        xc, xc_q, xc_frac: x2_frac, normed,

        normed_edge: None,
        gate, gate_frac, up, silu, h, h_op, h_q, h_frac, h_op_frac, h_op_block, h_s, out,
        table,
    }
}

/// The public lookup table a gather ALREADY realized, derived from the witness:
/// sorted-unique `gate` values paired with the `silu` value the forward produced
/// for them. This is the same construction the host faithful MLP uses
/// (`stark::mlp::faithful_ext::forward` builds its table from the witness's own
/// sorted-unique gate values), so a forward whose gather is any deterministic
/// function of `gate` yields a well-defined public table that
/// [`crate::resident::reduce::lookup_reduce`] binds: no forward change needed.
///
/// Panics if the forward's gather was NOT a function of `gate` (two equal gate
/// values mapped to different outputs), which would make the lookup statement
/// false; that is a real soundness check, not a convenience assert.
pub fn table_from_witness(gate: &[B], silu: &[B]) -> Table<B> {
    use rayon::prelude::*;
    assert_eq!(gate.len(), silu.len(), "table_from_witness: shape");

    let mut kv: Vec<(u64, usize)> = gate
        .par_iter()
        .with_min_len(1 << 14)
        .enumerate()
        .map(|(i, g)| (g.into_bigint().0[0], i))
        .collect();
    kv.par_sort_unstable_by_key(|&(k, _)| k);
    kv.dedup_by(|a, b| {
        if a.0 == b.0 {
            assert_eq!(silu[a.1], silu[b.1], "gather is not a function of gate — not a table lookup");
            true
        } else {
            false
        }
    });
    Table {
        inputs: kv.par_iter().map(|&(_, i)| gate[i]).collect(),
        outputs: kv.par_iter().map(|&(_, i)| silu[i]).collect(),
    }
}

/// The public SiLU table for a gate activation: sorted-unique gate values mapped
/// through the public output map `silu_out`, matching the construction in
/// `stark::mlp::faithful_ext::forward` (sorted-unique inputs → their outputs).
///
/// `silu_out` is the public numeric spec: for a faithful block it is
/// `v -> bf16(silu(v·2^-frac))·2^frac'` at the block's known fracs (see
/// [`silu_ref`]). The lookup argument binds the gather to WHATEVER public table
/// is supplied; that the table implements the spec is the SEPARATE check the
/// verifier now makes on the public parameter
/// ([`crate::stark::attn::ext::check_table_spec`], threaded in as
/// [`verify_mlp_half_sound`]'s `silu_out`). This constructor is the PROVER's
/// helper: a gate that fed it the same closure it hands the verifier would be
/// comparing the code under test against itself.
pub fn silu_table_for(gate: &[B], silu_out: &dyn Fn(B) -> B) -> Table<B> {
    let mut idx: Vec<usize> = (0..gate.len()).collect();

    rayon::slice::ParallelSliceMut::par_sort_unstable_by(&mut idx[..], |&a, &b| {
        gate[a].into_bigint().cmp(&gate[b].into_bigint())
    });
    idx.dedup_by(|&mut a, &mut b| gate[a] == gate[b]);
    Table {
        inputs: idx.iter().map(|&i| gate[i]).collect(),
        outputs: idx.iter().map(|&i| silu_out(gate[i])).collect(),
    }
}

#[allow(clippy::too_many_arguments)]
fn prove_gate_logup(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    wit: &MlpHalfWitness,
    gq_desc: &[B],
    n_vars: usize,
    silu_claim: &EvalClaim<E>,
    t: &mut Transcript,
    hide: bool,
) -> (EvalClaim<E>, GateLogupProof) {
    use crate::hash_pcs::{MultilinearPcs, MultilinearPcsProve as _};
    use zkml_reduction::committed_cast_logup::{helper_pad_vars, zero_extended};
    let silu_h = p.materialize_secret(&wit.silu);
    let e = helper_pad_vars(n_vars, pcs.queries, hide);
    // 1:1 port (A2c): the gate's device copies leave the mirror at return.
    #[cfg(feature = "cuda_kernels")]
    let _ms = crate::gpu1to1::a2c::scope_on("a2c.gate");
    let (silu_pr, silu_comm) = crate::profile::timed("mlplk.anchor_commit", || {
        let mut m = silu_h.to_vec();
        m.resize(1usize << (n_vars + e), B::from(0u64));
        let pad = zkml_reduction::hash_pcs::pad_len(n_vars + e, pcs.queries, hide);
        // H37b (1:1 port): the anchor commit on the device; same pad draw.
        if let Some(r) = crate::gpu1to1_hook!(
            A2c,
            "H37b:a2c.anchor",
            crate::gpu1to1::a2c::hook_anchor_commit(pcs, &mut m, n_vars + e, pad)
        ) {
            if hide {
                zkml_reduction::wipe::scrub_vec(&mut m);
            }
            return r;
        }
        MultilinearPcs::<B>::commit_owned_with_pad(pcs, m, n_vars + e, Some(pad))
    });
    pcs.absorb_commitment_root(&silu_comm, t);
    crate::cast::absorb_claims_ext(t, std::slice::from_ref(silu_claim));
    let (at_in, silu_at_in) = crate::profile::timed("mlplk.anchor_open", || {
        pcs.open_ext(&silu_pr, &zero_extended(&silu_claim.point, e), t)
    });
    debug_assert_eq!(at_in, silu_claim.value, "the anchor must discharge the incoming silu claim");
    let lambda = zkml_reduction::goldilocks::challenge_goldilocks2(t);
    let folded_table = fold_gate_table(&wit.table, lambda);
    let w = fold_gate_witness(gq_desc, &silu_h, lambda);
    // `None` is the multiplicity probe refusing an OFF-TABLE pair: i.e. a
    // forward whose gather is not the public SiLU, caught before an instance
    // exists. It is a COMPLETENESS failure of a dishonest witness, so it panics
    // here rather than producing a proof nobody can verify.
    let (logup, pt_b) = crate::profile::timed("mlplk.logup", || {
        crate::committed_cast::prove_logup_virtual_ext_hiding(&w, &folded_table, pcs, t, hide)
            .expect("every (gate_q, silu) pair is a row of the derived table")
    });
    let (silu_at_b, silu_at_b_proof) = crate::profile::timed("mlplk.anchor_open", || {
        pcs.open_ext(&silu_pr, &zero_extended(&pt_b, e), t)
    });
    let value = crate::sumcheck_ext::eval_base_at_ext(gq_desc, &pt_b);
    let pt_b = pt_b;
    debug_assert_eq!(
        value,
        crate::sumcheck_ext::eval_ext_mle(&w, &pt_b) - lambda * silu_at_b,
        "the emitted gate_q claim must be what the verifier reconstructs"
    );
    (
        EvalClaim { point: pt_b.clone(), value },
        GateLogupProof { silu_comm, silu_at_in, silu_at_b, silu_at_b_proof, logup },
    )
}

/// The full-layer path's units (`skel` feature); the cast of option (c).
#[cfg(feature = "skel")]
pub(crate) use crate::skel::full as fullp;
#[cfg(not(feature = "skel"))]
pub(crate) mod fullp {
    use super::{EvalClaim, Transcript};
    pub fn p_cast(_: u8, _: u16, _: &EvalClaim<super::E>, _: &mut Transcript) -> EvalClaim<super::E> {
        unreachable!("ZKML_SKEL needs the skel feature")
    }
}

/// The block data of `h` at `wit.h_frac`: each cell's `(sign, magnitude)`, the
/// per-block operand fracs (the `hfracs`) and 1 argmax exhibit per block.
#[allow(clippy::type_complexity)]
fn h_block_data(p: &mut GpuPipeline, wit: &MlpHalfWitness) -> (SecretVec<u64>, Vec<u32>, Vec<(u32, bool, u64)>) {
    use zkml_reduction::scale::{block_operand_fracs, MANTISSA_BITS};
    let block = wit.h_op_block;
    // Every host copy of h is zeroed on drop, also on a refusal (R-SC3).
    let h_host = p.materialize_secret(&wit.h);
    let dec: SecretVec<(bool, u64)> = SecretVec::new(
        h_host
            .iter()
            .map(|v| {
                crate::wide::decompose_exact_dyadic::<B>(*v, wit.h_frac, MANTISSA_BITS)
                    .expect("the SwiGLU product decodes at its declared frac")
            })
            .collect(),
    );
    let mags = SecretVec::new(dec.iter().map(|&(_, m)| m).collect::<Vec<u64>>());
    let fracs = block_operand_fracs::<Fp8>(&mags, block);
    let exhibit: Vec<(u32, bool, u64)> = mags
        .chunks(block)
        .enumerate()
        .map(|(b, c)| {
            let j = c.iter().enumerate().max_by_key(|&(_, m)| *m).map(|(j, _)| j).unwrap_or(0);
            (j as u32, dec[b * block + j].0, c[j])
        })
        .collect();
    (mags, fracs, exhibit)
}

/// The `hfracs` of option (c), refused by name before any challenge (spec
/// 10.18 (c2)): `F` outside `[10, 53]`, then a block frac below 10.
pub fn option_c_hfracs(p: &mut GpuPipeline, wit: &MlpHalfWitness) -> Vec<u32> {
    let (_, fracs, _) = h_block_data(p, wit);
    let f = fracs.iter().copied().max().unwrap_or(0);
    assert!((10..=53).contains(&f), "mlp.h frac F outside [10, 53]");
    assert!(fracs.iter().all(|&x| x >= 10), "mlp.h block frac below 10");
    fracs
}

/// [`option_c_hfracs`] from the host cells `h` on the rayon workers (version-4
/// staging, `ZKML_V4STAGE`): the same fracs and the same refusals.
pub fn option_c_hfracs_of(h: &[B], h_frac: u32, block: usize) -> Vec<u32> {
    use rayon::prelude::*;
    use zkml_reduction::scale::{operand_frac, MANTISSA_BITS};
    let mags = SecretVec::new(
        h.par_iter()
            .map(|v| {
                crate::wide::decompose_exact_dyadic::<B>(*v, h_frac, MANTISSA_BITS)
                    .expect("the SwiGLU product decodes at its declared frac")
                    .1
            })
            .collect::<Vec<u64>>(),
    );
    let fracs: Vec<u32> = mags
        .par_chunks(block)
        .map(|c| operand_frac::<Fp8>(c.iter().copied().max().unwrap_or(0)))
        .collect();
    let f = fracs.iter().copied().max().unwrap_or(0);
    assert!((10..=53).contains(&f), "mlp.h frac F outside [10, 53]");
    assert!(fracs.iter().all(|&x| x >= 10), "mlp.h block frac below 10");
    fracs
}

/// **`mlp.h` AT STATEMENT VERSION 3: OPTION (c), PROVER SIDE** (spec 10.18).
///
/// The incoming claim on the operand `h_op` goes to the staged layer's `H`
/// unit (the exact cast over `h` itself at each block's own frac, no
/// pre-shift); its claim on `h` meets the block exhibits in the port's
/// batch-claims join. `down`, `up`, `odd` and the port cast are canonical stubs.
fn prove_option_c_h(
    p: &mut GpuPipeline,
    wit: &MlpHalfWitness,
    n_vars: usize,
    h_op_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, reduce::CastReduceProof<Fp8>, HCommittedProof) {
    let block = wit.h_op_block;
    let nc = block.trailing_zeros() as usize;
    let nr = n_vars - nc;
    let (_, fracs, exhibit) = h_block_data(p, wit);
    assert_eq!(wit.h_op_frac, fracs.iter().copied().max().unwrap_or(0), "the tensor frac IS the max block frac");
    let c6 = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::H, 0, h_op_claim, t);
    let mut claims = vec![c6];
    claims.extend(
        zkml_reduction::resident::mlp::sound::exhibit_claims(&exhibit, nr, nc, wit.h_frac)
            .expect("the exhibit is well formed by construction"),
    );
    let (fused, exhibit_join) = reduce::batch_claims(p, &wit.h, n_vars, &claims, t);
    (
        fused,
        reduce::CastReduceProof::<Fp8>::skipped(),
        HCommittedProof {
            fracs,
            exhibit,
            odd: (0, 0, false, 0),
            exhibit_join,
            down: reduce::RowscaleReduceProof::stub(),
            up: reduce::RowscaleReduceProof::stub(),
        },
    )
}

/// **`mlp.h` AT STATEMENT VERSION 4: FORM B1, PROVER SIDE** (spec 11.3 (e)).
///
/// The incoming claim on the operand `h_op` goes to the layer's `H` unit; its
/// claim on `h` is the only one (no block exhibits, no `hfracs`, no join).
fn prove_b1_h(
    h_op_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, reduce::CastReduceProof<Fp8>, HCommittedProof) {
    let c6 = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::H, 0, h_op_claim, t);
    (
        c6,
        reduce::CastReduceProof::<Fp8>::skipped(),
        HCommittedProof {
            fracs: Vec::new(),
            exhibit: Vec::new(),
            odd: (0, 0, false, 0),
            exhibit_join: reduce::BatchClaimsProof {
                sumcheck: crate::sumcheck_ext::SumcheckExtProof { round_polys: Vec::new() },
                f_final: E::from(0u64),
                masked: None,
            },
            down: reduce::RowscaleReduceProof::stub(),
            up: reduce::RowscaleReduceProof::stub(),
        },
    )
}

fn prove_committed_h(
    p: &mut GpuPipeline,
    wit: &MlpHalfWitness,
    n_vars: usize,
    h_op_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, reduce::CastReduceProof<Fp8>, HCommittedProof) {
    if zkml_reduction::skel::silu_swap_on() {
        return prove_b1_h(h_op_claim, t);
    }
    if zkml_reduction::skel::option_c_on() {
        return prove_option_c_h(p, wit, n_vars, h_op_claim, t);
    }
    // HCommittedProof.fracs are Secret at form B1: this arm would put them on the wire.
    assert!(
        !zkml_verifier::fasr_next::is_part_f(zkml_reduction::skel::stmt_version()),
        "skel mlp: hedge fracs in a masked statement (the committed-h arm with wire fracs is refused, P-PROOF-245, CC-37, T-E25-17)"
    );
    use zkml_reduction::scale::{block_operand_fracs, MANTISSA_BITS};
    let block = wit.h_op_block;
    let nc = block.trailing_zeros() as usize;
    let nr = n_vars - nc;
    let f = wit.h_op_frac;

    // The reveal arm's own decomposition, kept because it is what the block
    // fracs are a function of: this arm changes what is PUBLISHED, not what is
    // computed.
    let h_host = p.materialize_secret(&wit.h);
    let dec: Vec<(bool, u64)> = h_host
        .iter()
        .map(|v| {
            crate::wide::decompose_exact_dyadic::<B>(*v, wit.h_frac, MANTISSA_BITS)
                .expect("the SwiGLU product decodes at its declared frac")
        })
        .collect();
    let mags: Vec<u64> = dec.iter().map(|&(_, m)| m).collect();
    let fracs = block_operand_fracs::<Fp8>(&mags, block);
    assert_eq!(f, fracs.iter().copied().max().unwrap_or(0), "the tensor frac IS the max block frac");

    // ONE element per block witnessing its frac's lower half: the block's own
    // argmax serves, and `operand_frac` of it IS the block frac by definition.
    let exhibit: Vec<(u32, bool, u64)> = mags
        .chunks(block)
        .enumerate()
        .map(|(b, c)| {
            let j = c.iter().enumerate().max_by_key(|&(_, m)| *m).map(|(j, _)| j).unwrap_or(0);
            // The SIGN is the element's own: the claim below is about `h` at
            // that index, so a borrowed sign would state the wrong number.
            (j as u32, dec[b * block + j].0, c[j])
        })
        .collect();

    // THE ODD WITNESS, for the exponent ledger's `mlp.h` row: see
    // `HCommittedProof::odd`. The FIRST odd magnitude in the buffer; the exhibit
    // above cannot serve, because its elements are argmaxes and a subset's
    // trailing-zero minimum can only OVER-state the tightening.
    //
    // The fallback is not a hole. `scale::guard_budget` declares
    // `analytic − min(tz, analytic)`, so an honest buffer with `h_frac != 0` has
    // an odd magnitude BY CONSTRUCTION: a buffer with none would fail
    // `check_tightened_tz` on the reveal arm too. What is left is the all-even
    // case, which forces `h_frac == 0`, and `check_tightened_tz` exempts a zero
    // declaration outright (0 is the coarsest declaration there is, so nothing
    // can hide below it). Index 0 is then a witness to a row that is not asking.
    let odd = {
        let i = mags.iter().position(|m| m & 1 == 1).unwrap_or(0);
        assert!(
            mags[i] & 1 == 1 || wit.h_frac == 0,
            "{H_SITE}: no odd magnitude at h_frac {} — `guard_budget` tightens until \
             one exists, so this buffer's declared frac is not `scale::tighten`'s \
             answer and the reveal arm's `mlp.h` row would refuse it too",
            wit.h_frac
        );
        ((i / block) as u32, (i % block) as u32, dec[i].0, mags[i])
    };

    let down_scale = zkml_reduction::resident::mlp::sound::block_shift_scales(&fracs, f, false)
        .expect("every block frac is at or below the tensor frac");
    let up_scale = zkml_reduction::resident::mlp::sound::block_shift_scales(&fracs, f, true)
        .expect("every block frac is at or below the tensor frac");

    // (1) the incoming operand claim, divided by the public per-block residual.
    let q_field: Vec<B> =
        wit.h_q.iter().map(|q| <Fp8 as crate::dyadic::Dyadic>::to_field::<B>(*q)).collect();
    let q_dev = p.upload_base(&q_field);
    let (q_claim, down) = reduce::rowscale_reduce(p, &q_dev, &down_scale, nr, nc, h_op_claim, t);

    // (2) Design L at the single scalar `F`, over the pre-shifted buffer.
    let h_prime: Vec<B> = h_host.iter().enumerate().map(|(i, &v)| v * up_scale[i / block]).collect();
    let hp_dev = p.upload_base(&h_prime);
    let (hp_claim, cast) = reduce::cast_reduce_scaled::<Fp8>(
        reduce::CastSite::CommittedEligible,
        p, &hp_dev, &wit.h_q, nr, nc, wit.h_frac, f, &q_claim, t,
    );

    // (3) back to the wide `h`.
    let (h_claim, up) = reduce::rowscale_reduce(p, &wit.h, &up_scale, nr, nc, &hp_claim, t);

    // (4) the exhibit and the odd witness, tied to `h` at their own binary points.
    let mut claims = vec![h_claim];
    claims.extend(
        zkml_reduction::resident::mlp::sound::exhibit_claims(&exhibit, nr, nc, wit.h_frac)
            .expect("the exhibit is well formed by construction"),
    );
    claims.push(zkml_reduction::resident::mlp::sound::exhibit_claim_at(
        odd.0 as usize,
        odd.1,
        odd.2,
        odd.3,
        nr,
        nc,
        wit.h_frac,
    ));
    let (fused, exhibit_join) = reduce::batch_claims(p, &wit.h, n_vars, &claims, t);
    (fused, cast, HCommittedProof { fracs, exhibit, odd, exhibit_join, down, up })
}

/// Prove the MLP half: reduce `out_claim` to a claim on `x2`, against COMMITTED
/// weights and with no caller claims to fuse: the inference chain.
#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_half_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    wit: &MlpHalfWitness,
    w: &MlpHalfWeights<'_>,
    rf: &[B],
    x2_frac: u32,
    dims: MlpHalfDims,
    out_claim: &EvalClaim<E>,
    x2: &DeviceResident<B>,
    t: &mut Transcript,
) -> (EvalClaim<E>, MlpHalfProof) {
    let (c, pr) = prove_mlp_half_sound_general(
        p,
        pcs,
        wit,
        &MlpWeightSide::Committed(w),
        rf,
        x2_frac,
        dims,
        out_claim,
        x2,
        &MlpFwdExtras::default(),
        t,
    );
    (c.x2, pr)
}

/// [`prove_mlp_half_sound`] with the weight side and the caller's extra
/// activation claims as parameters: the shape the TRAINING composition needs.
///
/// With `MlpWeightSide::Committed` and empty extras this IS
/// [`prove_mlp_half_sound`], transcript-identical.
#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_half_sound_general(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    wit: &MlpHalfWitness,
    w: &MlpWeightSide<'_>,
    rf: &[B],
    x2_frac: u32,
    dims: MlpHalfDims,
    out_claim: &EvalClaim<E>,
    x2: &DeviceResident<B>,
    extras: &MlpFwdExtras<'_>,
    t: &mut Transcript,
) -> (MlpHalfFwdClaims, MlpHalfProof) {
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);

    // out = h_op·Wdown  →  h_op-claim + Wdown-claim. The left operand is the fp8
    // OPERAND-EDGE copy (CODESIGN §2.1), not the wide `h`.
    let mut r_ph: Option<crate::nvtx::Range> = None;
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.down"));
    let (h_op_claim, wdown_claim, down) =
        reduce::matmul_reduce_v4(p, &wit.h_op, w.down_dev(), ns, nf, nm, out_claim, t, "down", None);
    let down_open = match w {
        MlpWeightSide::Committed(_) if crate::v4_route::on() => {
            if !crate::v4_route::msc_on() {
                crate::v4_route::claim("down", &wdown_claim.point, wdown_claim.value);
            }
            Some(crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()))
        }
        MlpWeightSide::Committed(cw) => {
            let (dv, o) = crate::profile::timed("pcs.open", || {
                pcs.open_ext(&cw.down.prover, &wdown_claim.point, t)
            });
            debug_assert_eq!(dv, wdown_claim.value);
            Some(o)
        }
        MlpWeightSide::Virtual(_) => None,
    };

    // MEET the caller's `h_op` claims: the BACKWARD's `grad_Wdown` contraction.
    // This must happen HERE, on the operand side of the cast: the backward
    // contracted the fp8 operand, so its claim is about `h_op`, not about the wide
    // `h` the cast hands back below. See [`MlpFwdExtras::h_op`].
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.hop_join"));
    let (h_op_claim, h_op_join) =
        join_extra(p, &wit.h_op, ns + nf, h_op_claim, extras.h_op, t);

    let h_arm = zkml_reduction::skel::silu_swap_on()
        || zkml_reduction::resident::mlp::sound::committed_h_arm(ns + nf, wit.h_op_frac);
    // ONE SPELLING of the refusal, shared with the prover's post-forward check
    // and with `examples/hfrac_preflight.rs`: both of which raise it EARLIER,
    // and neither of which could have re-derived this message without becoming
    // a second copy of the predicate.
    //
    // `None` for the layer, and not `p.weight_site_layer()`: the reverse chain
    // only sets that under `ckpt`, so on the resident arm it would report layer
    // 0 for every layer. The site does not know which layer it is; the
    // post-forward check does, and it fires first.
    if let Some(msg) =
        zkml_reduction::resident::mlp::sound::committed_h_refusal(None, ns + nf, wit.h_op_frac)
    {
        panic!("{msg}");
    }
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.h_cast"));
    let (h_claim, h_cast, h_committed) = if h_arm {
        let (c, cast, hc) = prove_committed_h(p, wit, ns + nf, &h_op_claim, t);
        (c, cast, Some(hc))
    } else {
        let (c, cast) = reduce::cast_reduce_blocked::<Fp8>(
            p, &wit.h, &wit.h_q, ns, nf, wit.h_frac, wit.h_op_frac, wit.h_op_block, &h_op_claim, t,
        );
        (c, cast, None)
    };

    // h = silu ⊙ up  →  silu-claim + up-claim (both at a fresh point).
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.swiglu"));
    let (silu_claim, up_claim, swiglu) =
        reduce::hadamard_reduce_port(p, &wit.silu, &wit.up, ns + nf, &h_claim, t, "swiglu");

    // MEET the caller's `silu` claim, then push the fused one through the lookup.
    let (silu_claim, silu_join) =
        join_extra(p, &wit.silu, ns + nf, silu_claim, extras.silu, t);

    // silu = table[gate]  →  gate-claim (same point).
    //
    // THE COMMITTED MLP-LOOKUP DISCHARGE, prover side. Off (the default) this is
    // the one call it always was, against the witness gather table. On, the
    // statement factors into the SAME chained lookup against the 256-row DERIVED
    // table plus a cast that states the fp8 rounding `silu_index` was already
    // doing: see `zkml_reduction::resident::mlp::sound::committed_mlp_lookup_on`.
    // The dispatch reads the VERIFIER's own predicate, so the two cannot drift.
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.lookup"));
    let (gate_claim, lookup, gate_cast, gate_logup) = if zkml_reduction::skel::silu_swap_on() {
        // VERSION 4 (spec 11.2): the layer's gate cast meets SILU_code at `r_h`;
        // its claim on the wide gate comes back at `rho_D`. No lookup, no anchor.
        let c = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::GATE, 0, &silu_claim, t);
        (c, reduce::LookupReduceProof::empty(), None, None)
    } else if committed_mlp_lookup_on() {
        let sigma = wit.gate_shift();

        let gate_h = p.materialize_secret(&wit.gate);
        let gate_q: Vec<Fp8> =
            gate_h.iter().map(|&v| fp8_of_rank(silu_index(v, wit.gate_frac, sigma))).collect();
        let gq_desc: Vec<B> =
            gate_q.iter().map(|&q| <Fp8 as crate::dyadic::Dyadic>::to_field::<B>(q)).collect();
        let (gq_claim, lookup, gate_logup) = if committed_mlp_lookup_version() >= 2 {
            let (c, gl) =
                prove_gate_logup(p, pcs, wit, &gq_desc, ns + nf, &silu_claim, t, extras.hide_activations);
            (c, reduce::LookupReduceProof::empty(), Some(gl))
        } else {
            let gq_dev = p.upload_base(&gq_desc);
            let (c, l) = reduce::lookup_reduce(p, &gq_dev, &wit.table, ns, nf, &silu_claim, t);
            (c, l, None)
        };
        let target = u32::try_from(wit.gate_frac as i64 + sigma)
            .expect("gate_frac + gate_shift is a representable frac");
        let (gate_claim, cast) = reduce::cast_reduce_scaled::<Fp8>(
            reduce::CastSite::CommittedEligible,
            p, &wit.gate, &gate_q, ns, nf, wit.gate_frac, target, &gq_claim, t,
        );
        (gate_claim, lookup, Some(GateCastProof { frac: wit.gate_frac, cast }), gate_logup)
    } else {
        let (c, l) = reduce::lookup_reduce(p, &wit.gate, &wit.table, ns, nf, &silu_claim, t);
        (c, l, None, None)
    };

    // MEET the caller's `gate` and `up` claims.
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.joins"));
    let (gate_claim, gate_join) = join_extra(p, &wit.gate, ns + nf, gate_claim, extras.gate, t);
    let (up_claim, up_join) = join_extra(p, &wit.up, ns + nf, up_claim, extras.up, t);

    // gate = normed_op·Wgate, up = normed_op·Wup  →  two claims on the OPERAND
    // the GEMMs multiplied (the fp8 input edge when it is on, the wide `normed`
    // when it is not: `gemm_operand` is the single definition).
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.gate_up_mm"));
    let operand = wit.gemm_operand();
    let (normed_a, wgate_claim, gate_mm) =
        reduce::matmul_reduce_v4(p, operand, w.gate_dev(), ns, nm, nf, &gate_claim, t, "gate", None);
    let gate_open = match w {
        MlpWeightSide::Committed(_) if crate::v4_route::on() => {
            if !crate::v4_route::msc_on() {
                crate::v4_route::claim("gate", &wgate_claim.point, wgate_claim.value);
            }
            Some(crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()))
        }
        MlpWeightSide::Committed(cw) => {
            let (gv, o) = crate::profile::timed("pcs.open", || {
                pcs.open_ext(&cw.gate.prover, &wgate_claim.point, t)
            });
            debug_assert_eq!(gv, wgate_claim.value);
            Some(o)
        }
        MlpWeightSide::Virtual(_) => None,
    };
    let (normed_b, wup_claim, up_mm) =
        reduce::matmul_reduce_v4(p, operand, w.up_dev(), ns, nm, nf, &up_claim, t, "up", None);
    let up_open = match w {
        MlpWeightSide::Committed(_) if crate::v4_route::on() => {
            if !crate::v4_route::msc_on() {
                crate::v4_route::claim("up", &wup_claim.point, wup_claim.value);
            }
            Some(crate::hash_pcs::LigeroProofExt::from_wire_parts(Vec::new(), Vec::new()))
        }
        MlpWeightSide::Committed(cw) => {
            let (uv, o) = crate::profile::timed("pcs.open", || {
                pcs.open_ext(&cw.up.prover, &wup_claim.point, t)
            });
            debug_assert_eq!(uv, wup_claim.value);
            Some(o)
        }
        MlpWeightSide::Virtual(_) => None,
    };

    let mut normed_claims = vec![normed_a, normed_b];
    let edge_on = wit.normed_edge.is_some();
    if !edge_on {
        // Edge OFF: the operand IS the wide buffer, so this is the pre-#5b
        // reduction verbatim: same claims, same order, same transcript.
        normed_claims.extend_from_slice(extras.normed);
    }
    let (mut normed_claim, normed_batch) =
        reduce::batch_claims_at(p, operand, ns + nm, &normed_claims, t, "normed_batch");
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.normed"));
    let mut normed_cast = None;
    let mut normed_wide_join = None;
    let mut normed_exhibit = None;
    if let Some(e) = &wit.normed_edge {

        let v4 = zkml_reduction::skel::silu_swap_on();
        let committed = zkml_reduction::resident::mlp::sound::committed_normed_arm() || v4;
        let site =
            if committed { reduce::CastSite::CommittedEligible } else { reduce::CastSite::RevealOnly };
        let (wide, cast) = if v4 {
            let c = fullp::p_cast(zkml_verifier::fasr_next::cast_kind::NORMED, 0, &normed_claim, t);
            (c, reduce::CastReduceProof::<Fp8>::skipped())
        } else {
            reduce::cast_reduce_scaled::<Fp8>(
                site, p, &wit.normed, &e.q, ns, nm, e.frac, e.op_frac, &normed_claim, t,
            )
        };
        normed_claim = wide;
        normed_cast = Some(cast);
        let mut wide_claims = vec![normed_claim.clone()];
        // CC-48 (F-3): at exact 0xF6 no exhibit is computed or sent (the fracs are F-1 constants, so no
        // max is pinned from below; the verifier hook `normed_exhibit_arm` refuses a present one by
        // name). This also drops the secret host scan of `normed`. Every other byte is unchanged.
        if normed_exhibit_emitted(zkml_reduction::skel::stmt_version(), committed) {
            use rayon::prelude::*;
            let host = p.materialize_secret(&wit.normed);
            // Hoist pow2 lookup out of the 134M-element scan (atomic registry walk).
            let pow2_frac = crate::wide::pow2::<B>(e.frac as i32);
            // Secret host scan: stack-only reduce emits only public exhibit (i, sign, mag).
            let (i, (sign, mag)) = host
                .par_chunks(1 << 15)
                .enumerate()
                .map(|(ci, ch)| {
                    let base = ci << 15;
                    let mut best: Option<(usize, (bool, u64))> = None;
                    for (j, v) in ch.iter().enumerate() {
                        let dec = crate::wide::decompose_exact_dyadic_at::<B>(
                            *v,
                            pow2_frac,
                            crate::scale::MANTISSA_BITS,
                        )
                        .expect("normed decodes at its declared frac");
                        let idx = base + j;
                        if best.map_or(true, |(_, (_, bm))| dec.1 >= bm) {
                            best = Some((idx, dec));
                        }
                    }
                    best
                })
                .reduce(
                    || None,
                    |a, b| match (a, b) {
                        (Some((ia, da)), Some((ib, db))) => {
                            if db.1 > da.1 || (db.1 == da.1 && ib > ia) {
                                Some((ib, db))
                            } else {
                                Some((ia, da))
                            }
                        }
                        (Some(x), None) | (None, Some(x)) => Some(x),
                        (None, None) => None,
                    },
                )
                .expect("normed is not empty");
            let x = (i as u32, sign, mag);
            wide_claims.push(zkml_reduction::resident::mlp::sound::exhibit_claim_at(
                0, x.0, x.1, x.2, 0, ns + nm, e.frac,
            ));
            normed_exhibit = Some(x);
        }
        wide_claims.extend_from_slice(extras.normed);
        // Exact 0xF6 has no exhibit (CC-48) and still runs the join: its port places count it.
        if wide_claims.len() > 1 || zkml_verifier::fasr_next::is_v6zk(zkml_reduction::skel::stmt_version()) {
            let (fused, j) = reduce::batch_claims_at(p, &wit.normed, ns + nm, &wide_claims, t, "normed_wide_join");
            normed_claim = fused;
            normed_wide_join = Some(j);
        }
    }
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.rowscale"));
    let (xc_claim, norm) = reduce::rowscale_reduce_site(
        p,
        &wit.xc,
        rf,
        extras.rowscale,
        ns,
        nm,
        &normed_claim,
        t,
        "mlp_norm",
    );

    let mut xc_extras: Vec<EvalClaim<E>> = Vec::with_capacity(1 + extras.xc.len());
    let xc_rowscale_cert = if crate::rowscale_certify::rowscale_cert_version() >= 1 {
        let rms = crate::rowscale_certify::site_params(nm, x2_frac, rf)
            .expect("the site's public row scale is a vector of positive dyadics");
        let (c, cert) = crate::rowscale_certify::prove_rowscale_certificate(p, &wit.xc, &rms, ns, t);
        xc_extras.push(c);
        Some(cert)
    } else {
        None
    };
    xc_extras.extend_from_slice(extras.xc);
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.xc_join"));
    let (xc_claim, xc_join) = join_extra(p, &wit.xc, ns + nm, xc_claim, &xc_extras, t);
    // `xc = bf16(x2)` is the IDENTITY on an already-bf16 `x2`. On the bf16
    // committed arm the cast is SKIPPED, not committed: the claim is forwarded
    // and the proof carries an empty cast (`xc_cast_skipped`'s doc for why that
    // is sound and why it costs nothing). Otherwise the reveal, as always.
    r_ph.take();
    r_ph = Some(crate::nvtx::range("mlp.xc_cast"));
    let (x2_claim, cast) = if zkml_reduction::resident::mlp::sound::xc_cast_skipped(ns + nm, x2_frac) {
        (xc_claim, reduce::CastReduceProof::<Bf16>::skipped())
    } else {
        reduce::cast_reduce::<Bf16>(p, x2, &wit.xc_q, ns, nm, x2_frac, &xc_claim, t)
    };

    r_ph.take();
    let reveal_bytes = cast.reveal_bytes
        + lookup.reveal_bytes
        + h_cast.reveal_bytes
        + normed_cast.as_ref().map_or(0, |c| c.reveal_bytes);
    let (normed_frac, normed_op_frac) =
        wit.normed_edge.as_ref().map_or((0, 0), |e| (e.frac, e.op_frac));
    (
        MlpHalfFwdClaims {
            x2: x2_claim,
            wgate: wgate_claim,
            wup: wup_claim,
            wdown: wdown_claim,
        },
        MlpHalfProof {
            xc_rowscale_cert,
            down, down_open, h_op_join, h_cast, h_frac: wit.h_frac, h_op_frac: wit.h_op_frac,
            h_op_block: wit.h_op_block, h_committed,
            swiglu, silu_join, lookup, gate_cast, gate_logup, gate_join, up_join, gate_mm,
            gate_open, up_mm, up_open,
            normed_batch, normed_cast, normed_frac, normed_op_frac, normed_wide_join,
            normed_exhibit, norm, xc_join, cast, reveal_bytes,
        },
    )
}

/// The three MLP weights as VIRTUAL resident buffers (commit-nothing): the
/// training path never commits an fp8 shadow, it discharges every weight claim
/// through the master tie, so the backward takes the device handles alone ,
/// unlike [`MlpHalfWeights`], which carries a Ligero commitment per weight
/// because the inference chain opens each one.
pub struct MlpHalfWeightsVirtual<'a> {
    pub gate: &'a DeviceResident<B>,
    pub up: &'a DeviceResident<B>,
    pub down: &'a DeviceResident<B>,
}

/// The resident BACKWARD witness of one MLP half: every gradient stays a device
/// handle; the only host object is the public SiLU-derivative table.
pub struct MlpHalfBwdWitness {
    /// `grad_h = grad_out·Wdownᵀ` (s×dff).
    pub grad_h: DeviceResident<B>,
    /// `grad_silu = grad_h ⊙ up` (s×dff).
    pub grad_silu: DeviceResident<B>,
    /// `grad_up = grad_h ⊙ silu` (s×dff).
    pub grad_up: DeviceResident<B>,
    /// `silu'(gate)`, a lookup in [`Self::deriv_table`] (s×dff).
    pub silu_prime: DeviceResident<B>,
    /// `grad_gate = grad_silu ⊙ silu'(gate)` (s×dff).
    pub grad_gate: DeviceResident<B>,
    /// `grad_normed_g = grad_gate·Wgateᵀ` (s×dm): the leg the residual split reveals.
    pub grad_normed_g: DeviceResident<B>,
    /// `grad_normed = grad_normed_g + grad_normed_u` (s×dm).
    pub grad_normed: DeviceResident<B>,
    /// `grad_xc = d-RMSNorm(grad_normed, xc)` (s×dm): the gradient this half PRODUCES.
    pub grad_xc: DeviceResident<B>,
    pub grad_wgate: DeviceResident<B>, // dm×dff
    pub grad_wup: DeviceResident<B>,   // dm×dff
    pub grad_wdown: DeviceResident<B>, // dff×dm
    /// Public proof parameter: sorted-unique gate values → their `silu'` outputs.
    pub deriv_table: Table<B>,
}

/// The three weight-gradient claims the spine must discharge. In T8 they arrive
/// from [`crate::resident::reduce::sgd_reduce`], one per `W' = W − lr·grad_W`.
#[derive(Clone)]
pub struct MlpGradWClaims {
    /// `grad_Wgate` (dm×dff), point `[dff ‖ dm]`.
    pub gate: EvalClaim<E>,
    /// `grad_Wup` (dm×dff), point `[dff ‖ dm]`.
    pub up: EvalClaim<E>,
    /// `grad_Wdown` (dff×dm), point `[dm ‖ dff]`.
    pub down: EvalClaim<E>,
}

/// Everything [`prove_mlp_bwd_adjoint_sound`] emits.
pub struct MlpBwdAdjointClaims {
    /// The chain's OUTPUT: the gradient at the MLP half's output, i.e. the claim
    /// the layer above must discharge (`grad_x3#B` in the plan's layer diamond).
    pub grad_out: EvalClaim<E>,
    /// FORWARD-activation claims. Each is the TRUE MLE of the forward witness at
    /// its point, and each must be BATCHED with the forward chain's claim on the
    /// same buffer by the caller: nothing here binds them to the forward.
    pub xc: EvalClaim<E>,
    pub normed: EvalClaim<E>,
    pub gate: EvalClaim<E>,
    pub silu: EvalClaim<E>,
    pub up: EvalClaim<E>,
    /// The OPERAND-EDGE claim: `grad_Wdown`'s contraction raises it on `h_op`,
    /// the fp8 buffer the forward's down-GEMM actually multiplied.
    ///
    /// Unlike its five siblings this one is not optional bookkeeping: the
    /// backward has NO internal discharge for it (the old `h --hadamard--> silu/up`
    /// diamond close is gone with the move to `h_op`), so a caller that drops it
    /// leaves the weight gradient unpinned to any particular operand. Feed it to
    /// the forward half as [`MlpFwdExtras::h_op`].
    pub h_op: EvalClaim<E>,
    /// VIRTUAL weight claims, for T8's fused fp32-master ↔ fp8 tie.
    pub wgate: EvalClaim<E>,
    pub wup: EvalClaim<E>,
    pub wdown: EvalClaim<E>,
}

pub struct MlpBwdAdjointProof {
    pub drms: crate::stark::train::ext::DrmsNormMatrixProofExt,
    /// The residual split's one revealed scalar `grad_normed_g(ρ)`.
    pub gng_at: E,
    pub bt_gate: reduce::MatmulBtReduceProof,
    pub bt_up: reduce::MatmulBtReduceProof,
    pub wg_down: crate::stark::train::ext::BackwardMatmulProofExt,
    pub wg_gate: crate::stark::train::ext::BackwardMatmulProofExt,
    pub wg_up: crate::stark::train::ext::BackwardMatmulProofExt,
    pub gate_batch: reduce::BatchClaimsProof,
    pub up_batch: reduce::BatchClaimsProof,
    pub dsilu: crate::stark::train::ext::DsiluProofExt,
    pub dmul: crate::stark::train::ext::DmulProofExt,
    pub bt_down: reduce::MatmulBtReduceProof,
    pub grad_out_batch: reduce::BatchClaimsProof,
    pub normed_batch: reduce::BatchClaimsProof,
    /// Total bytes the reveal-based steps of this spine move D→H.
    pub reveal_bytes: usize,
}

/// Reveal volume of one MLP-backward adjoint spine: the dSiLU lookup's perm (the
/// only O(2ⁿ) reveal: the forward SiLU lookup's twin), the d-RMSNorm's O(rows)
/// per-row reveals plus its one `t1`, and the residual split's one scalar.
pub fn mlp_bwd_reveal_bytes(dims: MlpHalfDims) -> usize {
    let (s, dff) = (1usize << dims.n_s_vars, 1usize << dims.n_ff_vars);
    // The dSiLU gather perm: one index per element, PACKED to the table's own
    // width (`lookup::perm_index_bytes`). Worst case here, as in
    // `reveal_projection`: every one of the `s·d_ff` gate values distinct.
    crate::lookup::perm_reveal_bytes(s * dff, s * dff)
        + s * DRMSNORM_ROW_BYTES + EXT_ELEM_BYTES // d-RMSNorm per-row reveals + t1
        + EXT_ELEM_BYTES // the residual split's revealed grad_normed_g(ρ)
}

#[allow(clippy::too_many_arguments)]
pub fn mlp_half_backward_sound(
    p: &mut GpuPipeline,
    fwd: &MlpHalfWitness,
    w: &MlpHalfWeightsVirtual<'_>,
    grad_out: &DeviceResident<B>,
    rf: &[B],
    dims: MlpHalfDims,
    silu_prime_out: &dyn Fn(B) -> B,
) -> MlpHalfBwdWitness {
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    assert_eq!(grad_out.len(), s * dm, "grad_out shape (s × dm)");
    assert_eq!(rf.len(), s, "one rsqrt scalar per row");

    let wdown_t = p.transpose_resident(w.down, dff, dm);
    let grad_h = p.witness_gemm(grad_out, &wdown_t, ns, nm, nf);
    let h_op_t = p.transpose_resident(&fwd.h_op, s, dff);
    let grad_wdown = p.witness_gemm(&h_op_t, grad_out, nf, ns, nm);

    // (grad_silu, grad_up) = dmul(grad_h, up, silu).
    let (grad_silu, grad_up) = p.dmul_resident(&grad_h, &fwd.up, &fwd.silu);

    // d-SiLU: silu'(gate) as a FAITHFUL table lookup over the same gate alphabet
    // the forward SiLU table uses.
    // LAZY-safe: read `gate` through the pipeline, not `host_view`.
    let gate_h = p.materialize_secret(&fwd.gate);
    let deriv_table = silu_table_for(&gate_h, silu_prime_out);
    let perm = crate::lookup::table_perm(&gate_h, &deriv_table);
    let deriv_dev = p.upload_base(&deriv_table.outputs);
    let silu_prime = p.gather_resident(&deriv_dev, &perm);
    let grad_gate = p.hadamard_resident(&grad_silu, &silu_prime);

    // The two projection legs + their weight gradients.
    let wgate_t = p.transpose_resident(w.gate, dm, dff);
    let grad_normed_g = p.witness_gemm(&grad_gate, &wgate_t, ns, nf, nm);
    let normed_t = p.transpose_resident(&fwd.normed, s, dm);
    let grad_wgate = p.witness_gemm(&normed_t, &grad_gate, nm, ns, nf);
    let wup_t = p.transpose_resident(w.up, dm, dff);
    let grad_normed_u = p.witness_gemm(&grad_up, &wup_t, ns, nf, nm);
    let grad_wup = p.witness_gemm(&normed_t, &grad_up, nm, ns, nf);

    // grad_normed = g + u ; grad_xc = d-RMSNorm(grad_normed, xc).
    let grad_normed = p.add_resident(&grad_normed_g, &grad_normed_u);
    let coef = crate::resident::mlp::ops::drmsnorm_coef(rf, crate::wide::pow2::<B>(-(nm as i32)));
    let grad_xc = p.drmsnorm_resident(&grad_normed, &fwd.xc, rf, &coef, s, dm);

    MlpHalfBwdWitness {
        grad_h,
        grad_silu,
        grad_up,
        silu_prime,
        grad_gate,
        grad_normed_g,
        grad_normed,
        grad_xc,
        grad_wgate,
        grad_wup,
        grad_wdown,
        deriv_table,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_bwd_adjoint_sound(
    p: &mut GpuPipeline,
    fwd: &MlpHalfWitness,
    bwd: &MlpHalfBwdWitness,
    w: &MlpHalfWeightsVirtual<'_>,
    // The gradient the half CONSUMED (s×dm): the buffer this chain lands on.
    grad_out: &DeviceResident<B>,
    rms: &crate::stark::norm::RmsNormParams,
    dims: MlpHalfDims,
    grad_xc_claim: &EvalClaim<E>,
    grad_w: &MlpGradWClaims,
    t: &mut Transcript,
) -> (MlpBwdAdjointClaims, MlpBwdAdjointProof) {
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    assert_eq!(rms.n_col, nm, "the d-RMSNorm row width must be d_model");

    // grad_xc = d-RMSNorm(grad_normed, xc) → grad_normed + xc.
    let (grad_normed_claim, xc_claim, drms) =
        reduce::drmsnorm_reduce(p, &bwd.grad_normed, &fwd.xc, rms, ns, grad_xc_claim, t);
    // grad_normed = grad_normed_g + grad_normed_u (reveal the g leg, as the host does).
    let (gnu_claim, gng_claim) =
        reduce::split_sum_claim(p, &bwd.grad_normed_g, ns, nm, &grad_normed_claim, t);

    // The two projection legs, weights VIRTUAL.
    let (grad_gate_proj, wgate_claim, bt_gate) =
        reduce::matmul_reduce_bt(p, &bwd.grad_gate, w.gate, ns, nf, nm, &gng_claim, t);
    let (grad_up_proj, wup_claim, bt_up) =
        reduce::matmul_reduce_bt(p, &bwd.grad_up, w.up, ns, nf, nm, &gnu_claim, t);

    let (h_op_claim, grad_out_wg, wg_down) =
        reduce::outer_reduce(p, &fwd.h_op, grad_out, ns, nf, nm, &grad_w.down, t);
    let (normed_g, grad_gate_wg, wg_gate) =
        reduce::outer_reduce(p, &fwd.normed, &bwd.grad_gate, ns, nm, nf, &grad_w.gate, t);
    let (normed_u, grad_up_wg, wg_up) =
        reduce::outer_reduce(p, &fwd.normed, &bwd.grad_up, ns, nm, nf, &grad_w.up, t);

    // Reconcile the two claims each gradient now carries.
    let (grad_gate_claim, gate_batch) =
        reduce::batch_claims(p, &bwd.grad_gate, ns + nf, &[grad_gate_proj, grad_gate_wg], t);
    let (grad_up_claim, up_batch) =
        reduce::batch_claims(p, &bwd.grad_up, ns + nf, &[grad_up_proj, grad_up_wg], t);

    // d-SiLU: grad_gate = grad_silu ⊙ silu'(gate), silu'(gate) = deriv_table[gate].
    let (grad_silu_claim, sp_claim, had) =
        reduce::hadamard_reduce(p, &bwd.grad_silu, &bwd.silu_prime, ns + nf, &grad_gate_claim, t);
    let (gate_dsilu, lookup) =
        reduce::lookup_reduce(p, &fwd.gate, &bwd.deriv_table, ns, nf, &sp_claim, t);
    let lookup_bytes = lookup.reveal_bytes;
    let dsilu = crate::stark::train::ext::DsiluProofExt { hadamard: had.into_host(), lookup: lookup.lookup };

    let (grad_h_claim, silu_claim, up_claim, dmul) = reduce::dmul_reduce(
        p, &bwd.grad_h, &fwd.silu, &fwd.up, ns + nf, &grad_silu_claim, &grad_up_claim, t,
    );

    // grad_h = grad_out·Wdownᵀ → the chain's output claim (plus the third weight).
    let (grad_out_bwd, wdown_claim, bt_down) =
        reduce::matmul_reduce_bt(p, grad_out, w.down, ns, nm, nf, &grad_h_claim, t);
    let (grad_out_claim, grad_out_batch) =
        reduce::batch_claims(p, grad_out, ns + nm, &[grad_out_wg, grad_out_bwd], t);

    let (normed_claim, normed_batch) =
        reduce::batch_claims(p, &fwd.normed, ns + nm, &[normed_g, normed_u], t);

    let reveal_bytes = lookup_bytes
        + drms.sum_sq.len() * 8
        + drms.r_magnitude.len() * 8
        + drms.dot.len() * 8
        + EXT_ELEM_BYTES // t1
        + EXT_ELEM_BYTES; // the residual split's revealed scalar
    (
        MlpBwdAdjointClaims {
            grad_out: grad_out_claim,
            xc: xc_claim,
            normed: normed_claim,
            gate: gate_dsilu,
            silu: silu_claim,
            up: up_claim,
            h_op: h_op_claim,
            wgate: wgate_claim,
            wup: wup_claim,
            wdown: wdown_claim,
        },
        MlpBwdAdjointProof {
            drms,
            gng_at: gng_claim.value,
            bt_gate,
            bt_up,
            wg_down,
            wg_gate,
            wg_up,
            gate_batch,
            up_batch,
            dsilu,
            dmul,
            bt_down,
            grad_out_batch,
            normed_batch,
            reveal_bytes,
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn verify_mlp_bwd_adjoint_sound(
    rms: &crate::stark::norm::RmsNormParams,
    dims: MlpHalfDims,
    deriv_table: &Table<B>,
    grad_xc_claim: &EvalClaim<E>,
    grad_w: &MlpGradWClaims,
    t: &mut Transcript,
    proof: &MlpBwdAdjointProof,
    silu_prime_out: &dyn Fn(B) -> B,
) -> Option<MlpBwdAdjointClaims> {
    let (ns, nm, nf) = (dims.n_s_vars, dims.n_model_vars, dims.n_ff_vars);
    if rms.n_col != nm {
        return None;
    }
    if !crate::stark::attn::ext::check_table_spec(deriv_table, silu_prime_out) {
        return None;
    }
    let (grad_normed_claim, xc_claim) =
        reduce::verify_drmsnorm_reduce(rms, ns, grad_xc_claim, t, &proof.drms)?;
    let (gnu_claim, gng_claim) =
        reduce::verify_split_sum_claim(&grad_normed_claim, proof.gng_at, t);

    let (grad_gate_proj, wgate_claim) =
        reduce::verify_matmul_reduce_bt(ns, nf, nm, &gng_claim, t, &proof.bt_gate)?;
    let (grad_up_proj, wup_claim) =
        reduce::verify_matmul_reduce_bt(ns, nf, nm, &gnu_claim, t, &proof.bt_up)?;

    let (h_op_claim, grad_out_wg) =
        reduce::verify_outer_reduce(ns, nf, nm, &grad_w.down, t, &proof.wg_down)?;
    let (normed_g, grad_gate_wg) =
        reduce::verify_outer_reduce(ns, nm, nf, &grad_w.gate, t, &proof.wg_gate)?;
    let (normed_u, grad_up_wg) =
        reduce::verify_outer_reduce(ns, nm, nf, &grad_w.up, t, &proof.wg_up)?;

    let grad_gate_claim =
        reduce::verify_batch_claims(ns + nf, &[grad_gate_proj, grad_gate_wg], t, &proof.gate_batch)?;
    let grad_up_claim =
        reduce::verify_batch_claims(ns + nf, &[grad_up_proj, grad_up_wg], t, &proof.up_batch)?;

    let (grad_silu_claim, gate_dsilu) = crate::stark::train::ext::verify_dsilu_ext(
        ns + nf, deriv_table, silu_prime_out, &grad_gate_claim, t, &proof.dsilu,
    )?;
    let (grad_h_claim, silu_claim, up_claim) = reduce::verify_dmul_reduce(
        ns + nf, &grad_silu_claim, &grad_up_claim, t, &proof.dmul,
    )?;
    let (grad_out_bwd, wdown_claim) =
        reduce::verify_matmul_reduce_bt(ns, nm, nf, &grad_h_claim, t, &proof.bt_down)?;
    let grad_out_claim =
        reduce::verify_batch_claims(ns + nm, &[grad_out_wg, grad_out_bwd], t, &proof.grad_out_batch)?;

    let normed_claim =
        reduce::verify_batch_claims(ns + nm, &[normed_g, normed_u], t, &proof.normed_batch)?;

    Some(MlpBwdAdjointClaims {
        grad_out: grad_out_claim,
        xc: xc_claim,
        normed: normed_claim,
        gate: gate_dsilu,
        silu: silu_claim,
        up: up_claim,
        h_op: h_op_claim,
        wgate: wgate_claim,
        wup: wup_claim,
        wdown: wdown_claim,
    })
}

/// One MLP weight on the TRAINING path.
pub struct MlpMasterWeight<'a> {
    /// The fp32 MASTER: wide field values, each an exact dyadic at
    /// [`MlpMasters::frac`]. The only committed weight object of a step.
    ///
    /// Host-side by necessity, not by omission: the tie REVEALS every element,
    /// so the master is forced across the bus whatever the prover does: the
    /// same argument `resident::attn::sound` makes for the host wide-exp provers.
    pub wide: &'a [B],
    /// The fp8 SHADOW (`wide` rounded). Its field image is the matrix the
    /// forward and the backward actually multiply by.
    pub fp8: &'a [crate::fp8::Fp8],
    /// Ligero prover state of `wide`.
    pub prover: &'a LigeroProverState<B>,
    /// fp8-view claims raised OUTSIDE this unit on the SAME transcript before it
    /// was entered: the forward chain's projection matmuls. They join the
    /// weight's fused tie, so one reveal discharges every view of the shadow.
    /// May be empty (a backward-only step); the plan's shape is one entry, the
    /// forward matmul, giving the `{W_fp8#bwd, W_fp8#fwd}` pair.
    pub fwd_views: &'a [EvalClaim<E>],
}

/// The three MLP masters plus the public optimizer parameters.
pub struct MlpMasters<'a> {
    pub gate: MlpMasterWeight<'a>,
    pub up: MlpMasterWeight<'a>,
    pub down: MlpMasterWeight<'a>,
    /// Shared frac of the three `wide` masters (a public proof parameter).
    pub frac: u32,
    /// The public learning rate.
    pub lr: B,
}

/// The three POST-UPDATE weight claims that drive a proven optimizer step. In
/// T14 their points are squeezed from the step's transcript (the D1 fix); here,
/// as in the host unit tests, the caller supplies them.
#[derive(Clone)]
pub struct MlpWPrimeClaims {
    pub gate: EvalClaim<E>,
    pub up: EvalClaim<E>,
    pub down: EvalClaim<E>,
}

/// Everything [`prove_mlp_bwd_sgd_sound`] emits.
pub struct MlpBwdSgdClaims {
    /// T7's output: the `grad_out` claim plus the forward-activation claims the
    /// layer must batch against its forward chain.
    pub adjoint: MlpBwdAdjointClaims,
    /// Per weight, the master claims the caller's ONE commitment must open at:
    /// the fused tie's point (post-reveal `ρ`) and the SGD split's point.
    pub master_gate: Vec<EvalClaim<E>>,
    pub master_up: Vec<EvalClaim<E>>,
    pub master_down: Vec<EvalClaim<E>>,
}

pub struct MlpBwdSgdProof {
    pub sgd_down: crate::stark::train::ext::SgdUpdateProofExt,
    pub sgd_gate: crate::stark::train::ext::SgdUpdateProofExt,
    pub sgd_up: crate::stark::train::ext::SgdUpdateProofExt,
    pub adjoint: MlpBwdAdjointProof,
    pub cast_gate: crate::cast::ChainedMultiDischarge<crate::fp8::Fp8>,
    pub cast_up: crate::cast::ChainedMultiDischarge<crate::fp8::Fp8>,
    pub cast_down: crate::cast::ChainedMultiDischarge<crate::fp8::Fp8>,
    /// One Ligero opening per master claim, in list order.
    pub open_gate: Vec<LigeroProofExt>,
    pub open_up: Vec<LigeroProofExt>,
    pub open_down: Vec<LigeroProofExt>,

    pub master_tie_bytes: usize,
    /// Every byte this unit's reveal-based steps move D→H (adjoint + ties + the
    /// three SGD scalars).
    pub reveal_bytes: usize,
}

/// Reveal volume of one MLP backward-SGD step: [`mlp_bwd_reveal_bytes`] plus the
/// three fused master ties (one record per parameter each: the O(#params) term
/// T2 found dominates a training step) plus one revealed `grad_W(ρ)` per weight.
pub fn mlp_bwd_sgd_reveal_bytes(dims: MlpHalfDims) -> usize {
    let w = 1usize << (dims.n_model_vars + dims.n_ff_vars);
    mlp_bwd_reveal_bytes(dims) + 3 * w * cast_proof_bytes_per_elem() + 3 * EXT_ELEM_BYTES
}

/// Reveal bytes of one cast discharge, read off what was actually emitted.
fn tie_reveal_bytes<T: crate::dyadic::Dyadic>(d: &crate::cast::ChainedMultiDischarge<T>) -> usize {
    match d {
        crate::cast::ChainedMultiDischarge::Reveal(p) => p.revealed.len() * cast_proof_bytes_per_elem(),

        crate::cast::ChainedMultiDischarge::LogupFixed { .. } => 0,
    }
}

/// The multi-claim cast returns ONE in-claim replicated to the out-claim arity
/// ([`crate::cast::prove_chained_multi_ext`]: every view is discharged at the
/// same post-reveal `ρ`), so the master list would otherwise carry the same
/// point once per view and open it once per view. Collapse claims that are
/// bit-identical to one already in the list: prover and verifier apply this
/// identically, and it can only ever drop a duplicate, never a distinct point.
fn dedupe_claims(v: &mut Vec<EvalClaim<E>>) {
    let mut out: Vec<EvalClaim<E>> = Vec::with_capacity(v.len());
    for c in v.drain(..) {
        if !out.iter().any(|o| o.point == c.point && o.value == c.value) {
            out.push(c);
        }
    }
    *v = out;
}

#[allow(clippy::too_many_arguments)]
pub fn prove_mlp_bwd_sgd_sound(
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    fwd: &MlpHalfWitness,
    bwd: &MlpHalfBwdWitness,
    w: &MlpHalfWeightsVirtual<'_>,
    grad_out: &DeviceResident<B>,
    rms: &crate::stark::norm::RmsNormParams,
    dims: MlpHalfDims,
    masters: &MlpMasters<'_>,
    grad_xc_claim: &EvalClaim<E>,
    wprime: &MlpWPrimeClaims,
    t: &mut Transcript,
) -> (MlpBwdSgdClaims, MlpBwdSgdProof) {
    use crate::fp8::Fp8;
    let (nm, nf) = (dims.n_model_vars, dims.n_ff_vars);

    // 1. The SGD splits. Each yields a master claim at the W' point and a
    //    gradient claim that is VACUOUS until the spine below discharges it.
    let (master_down_sgd, gwd, sgd_down) =
        reduce::sgd_reduce(p, &bwd.grad_wdown, masters.lr, nf, nm, &wprime.down, t);
    let (master_gate_sgd, gwg, sgd_gate) =
        reduce::sgd_reduce(p, &bwd.grad_wgate, masters.lr, nm, nf, &wprime.gate, t);
    let (master_up_sgd, gwu, sgd_up) =
        reduce::sgd_reduce(p, &bwd.grad_wup, masters.lr, nm, nf, &wprime.up, t);

    // 2. T7's adjoint spine, driven by those three gradient claims.
    let grad_w = MlpGradWClaims { gate: gwg, up: gwu, down: gwd };
    let (adjoint, adj_proof) = prove_mlp_bwd_adjoint_sound(
        p, fwd, bwd, w, grad_out, rms, dims, grad_xc_claim, &grad_w, t,
    );

    // 3. The FUSED master ties (#19): one point-independent reveal per weight
    //    converts every fp8-view claim into a master claim. Routed through the
    //    `maybe_logup` seam: which declines, see the module note.
    let tie = |m: &MlpMasterWeight<'_>, bwd_view: &EvalClaim<E>, n_vars: usize, t_: &mut Transcript| {
        assert_eq!(m.wide.len(), 1usize << n_vars, "master shape");
        assert_eq!(m.fp8.len(), m.wide.len(), "shadow shape");
        let mut views: Vec<EvalClaim<E>> = Vec::with_capacity(1 + m.fwd_views.len());
        views.push(bwd_view.clone());
        views.extend_from_slice(m.fwd_views);
        crate::profile::timed("mlp.master_tie", || {
            crate::cast::prove_chained_multi_ext_maybe_logup::<Fp8>(
                m.wide, m.fp8, n_vars, masters.frac, &views, t_,
            )
        })
    };
    let (mut master_gate, cast_gate) = tie(&masters.gate, &adjoint.wgate, nm + nf, t);
    let (mut master_up, cast_up) = tie(&masters.up, &adjoint.wup, nm + nf, t);
    let (mut master_down, cast_down) = tie(&masters.down, &adjoint.wdown, nf + nm, t);
    for l in [&mut master_gate, &mut master_up, &mut master_down] {
        dedupe_claims(l);
    }
    master_gate.push(master_gate_sgd);
    master_up.push(master_up_sgd);
    master_down.push(master_down_sgd);

    // 4. Open the ONE committed master at every point of its list.
    let open_all = |prover: &LigeroProverState<B>, list: &[EvalClaim<E>], t_: &mut Transcript| {
        list.iter()
            .map(|c| {
                let (v, o) = crate::profile::timed("pcs.open", || pcs.open_ext(prover, &c.point, t_));
                debug_assert_eq!(v, c.value, "master opening must reproduce the claimed value");
                o
            })
            .collect::<Vec<_>>()
    };
    let open_gate = open_all(masters.gate.prover, &master_gate, t);
    let open_up = open_all(masters.up.prover, &master_up, t);
    let open_down = open_all(masters.down.prover, &master_down, t);

    let master_tie_bytes =
        tie_reveal_bytes(&cast_gate) + tie_reveal_bytes(&cast_up) + tie_reveal_bytes(&cast_down);
    let reveal_bytes = adj_proof.reveal_bytes + master_tie_bytes + 3 * EXT_ELEM_BYTES;
    (
        MlpBwdSgdClaims { adjoint, master_gate, master_up, master_down },
        MlpBwdSgdProof {
            sgd_down,
            sgd_gate,
            sgd_up,
            adjoint: adj_proof,
            cast_gate,
            cast_up,
            cast_down,
            open_gate,
            open_up,
            open_down,
            master_tie_bytes,
            reveal_bytes,
        },
    )
}

/// The three weights' externally-raised fp8-view claims (gate, up, down), in the
/// order the prover was given them: see [`MlpMasterWeight::fwd_views`].
pub type MlpFwdViews<'a> = (&'a [EvalClaim<E>], &'a [EvalClaim<E>], &'a [EvalClaim<E>]);

#[allow(clippy::too_many_arguments)]
pub fn verify_mlp_bwd_sgd_sound(
    pcs: &LigeroPcs,
    master_c: (&LigeroCommitment, &LigeroCommitment, &LigeroCommitment), // gate, up, down
    fwd_views: MlpFwdViews<'_>,
    lr: B,
    master_frac: u32,
    rms: &crate::stark::norm::RmsNormParams,
    dims: MlpHalfDims,
    deriv_table: &Table<B>,
    grad_xc_claim: &EvalClaim<E>,
    wprime: &MlpWPrimeClaims,
    t: &mut Transcript,
    proof: &MlpBwdSgdProof,
    silu_prime_out: &dyn Fn(B) -> B,
) -> Option<MlpBwdSgdClaims> {
    use crate::fp8::Fp8;
    let (nm, nf) = (dims.n_model_vars, dims.n_ff_vars);
    let (gate_c, up_c, down_c) = master_c;

    let (master_down_sgd, gwd) = reduce::verify_sgd_reduce(lr, &wprime.down, t, &proof.sgd_down);
    let (master_gate_sgd, gwg) = reduce::verify_sgd_reduce(lr, &wprime.gate, t, &proof.sgd_gate);
    let (master_up_sgd, gwu) = reduce::verify_sgd_reduce(lr, &wprime.up, t, &proof.sgd_up);

    let grad_w = MlpGradWClaims { gate: gwg, up: gwu, down: gwd };
    let adjoint = verify_mlp_bwd_adjoint_sound(
        rms, dims, deriv_table, grad_xc_claim, &grad_w, t, &proof.adjoint, silu_prime_out,
    )?;

    let tie = |bwd_view: &EvalClaim<E>,
               extra: &[EvalClaim<E>],
               n_vars: usize,
               discharge: &crate::cast::ChainedMultiDischarge<Fp8>,
               t_: &mut Transcript| {
        let mut views: Vec<EvalClaim<E>> = Vec::with_capacity(1 + extra.len());
        views.push(bwd_view.clone());
        views.extend_from_slice(extra);
        crate::cast::verify_chained_multi_ext_maybe_logup::<Fp8>(
            &views, n_vars, master_frac, t_, discharge,
        )
        .ok()
    };
    let mut master_gate = tie(&adjoint.wgate, fwd_views.0, nm + nf, &proof.cast_gate, t)?;
    let mut master_up = tie(&adjoint.wup, fwd_views.1, nm + nf, &proof.cast_up, t)?;
    let mut master_down = tie(&adjoint.wdown, fwd_views.2, nf + nm, &proof.cast_down, t)?;
    for l in [&mut master_gate, &mut master_up, &mut master_down] {
        dedupe_claims(l);
    }
    master_gate.push(master_gate_sgd);
    master_up.push(master_up_sgd);
    master_down.push(master_down_sgd);

    // The master anchor: ONE commitment, opened at every claim point.
    let opens_ok = |c: &LigeroCommitment, list: &[EvalClaim<E>], os: &[LigeroProofExt], t_: &mut Transcript| {
        if list.len() != os.len() {
            return false;
        }
        let r: Vec<bool> = list
            .iter()
            .zip(os)
            .map(|(cl, o)| pcs.verify_ext(c, &cl.point, cl.value, o, nm + nf, t_))
            .collect();
        r.into_iter().all(|x| x)
    };
    if !opens_ok(gate_c, &master_gate, &proof.open_gate, t) {
        return None;
    }
    if !opens_ok(up_c, &master_up, &proof.open_up, t) {
        return None;
    }
    if !opens_ok(down_c, &master_down, &proof.open_down, t) {
        return None;
    }

    Some(MlpBwdSgdClaims { adjoint, master_gate, master_up, master_down })
}

/// Reveal-volume projection for one MLP half at the given dims: the D→H bytes
/// the reveal-based sub-arguments move, plus the public SiLU table that must be
/// transmitted with the proof. All three terms scale with the ACTIVATION.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RevealProjection {
    /// `(sign, magnitude, target)` per `x2` element.
    pub cast_bytes: usize,

    pub h_cast_bytes: usize,
    /// One gather index per `gate` element.
    pub lookup_bytes: usize,
    /// The public table (input + output field element per unique gate value);
    /// worst case every gate value is distinct.
    pub table_bytes: usize,
}

impl RevealProjection {
    pub fn total(&self) -> usize {
        self.cast_bytes + self.h_cast_bytes + self.lookup_bytes + self.table_bytes
    }
}

/// Project the per-MLP-half reveal volume at the given dims (worst-case table:
/// all `s·d_ff` gate values distinct, which is what random activations give).
pub fn reveal_projection(dims: MlpHalfDims) -> RevealProjection {
    let (s, dm, dff) =
        (1usize << dims.n_s_vars, 1usize << dims.n_model_vars, 1usize << dims.n_ff_vars);
    RevealProjection {
        // The Fiat-Shamir RECORD, matching what `resident::reduce`'s ledger
        // counts (`cast::REVEAL_RECORD_LEN`). It used to be
        // `1 + 8 + size_of::<T>()` = 12 B, the D→H transfer width, and
        // `mlp_half_chains_to_x2_and_verifies` compares the two: so this moved
        // with the ledger fix rather than being left to disagree with it.
        cast_bytes: s * dm * crate::cast::reveal_record_len::<Bf16>(),
        h_cast_bytes: s * dff * crate::cast::reveal_record_len::<Fp8>(),
        // Packed to the table's own width; the worst-case table this projection
        // assumes (all distinct) is `s·d_ff` wide, so this is `perm_index_bytes`
        // of that, not a fixed 8.
        lookup_bytes: crate::lookup::perm_reveal_bytes(s * dff, s * dff),
        table_bytes: s * dff * 2 * 8,
    }
}

/// INVENTORY-BASED projection of the ATTENTION half's reveal volume (that half
/// is NOT built yet: this counts the reveal-based steps its forward already
/// performs, so the decision has both halves in view).
///
/// Per layer the resident attention forward
/// ([`crate::resident::model::faithful_inference`]) performs: one fp8 cast of `n1`
/// (`s×dm`); per kv-group a K and a V fp8 cast (`s×dh` each); per q-head a Q fp8
/// cast (`s×dh`), a `wide_exp` over the score matrix (`s×s`), a per-row
/// denominator reveal, and a requant `q`/`rem` reveal (`s×dm`, two base elements
/// each: the term the harness ALREADY counts in `reveal_d2h_bytes`); and one
/// bf16 cast of `x2` (`s×dm`). The requant term dominates: it is per-head.
pub fn attention_reveal_projection(
    n_s_vars: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
) -> usize {
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let cast_elem = 1 + 8 + 2; // (sign, magnitude, quantized target)
    let n1 = s * dm * cast_elem;
    let kv = n_kv_heads * 2 * (s * dh * cast_elem);
    let per_head = s * dh * cast_elem            // Q cast
        + s * s * cast_elem                      // wide_exp reveal
        + s * 16                                 // per-row denominators (u128)
        + s * dm * 2 * 8; // requant q + rem (the dominant term)
    let x2 = s * dm * cast_elem;
    n1 + kv + n_q_heads * per_head + x2
}

/// Bytes one revealed cast record occupies IN THE PROOF (and in the Fiat-Shamir
/// preimage): `cast::reveal_record_len::<T>()` = the centred wide value (8 B) ‖
/// the target's packed encoding. It is 9 B for the FP8 master tie every
/// training projection below is denominated in; it was a flat 18 before the
/// cast-record compaction.
pub fn cast_proof_bytes_per_elem() -> usize {
    crate::cast::reveal_record_len::<Fp8>()
}

/// Bytes per cast record as the RESIDENT ledger counts the D→H transfer
/// ([`crate::resident::reduce::cast_reduce`]: `1 + 8 + size_of::<T>()`).
pub fn cast_d2h_bytes_per_elem<T>() -> usize {
    1 + 8 + std::mem::size_of::<T>()
}

/// Host RAM one reveal record occupies for as long as the proof holds it
/// (`CastProof::revealed: Vec<(bool, u64, T)>`, with alignment padding).
pub fn cast_ram_bytes_per_elem<T>() -> usize {
    std::mem::size_of::<(bool, u64, T)>()
}

/// The bus floor of a cast tie regardless of encoding: the wide (master) tensor
/// must be materialized off the device to state the rounding: 8 B per element.
pub const WIDE_ELEM_BYTES: usize = 8;

/// One GF(p²) element in a proof (two base field elements).
pub const EXT_ELEM_BYTES: usize = crate::goldilocks::EXT_DEGREE * 8;

/// Per-ROW bytes revealed by `stark::train::ext::DrmsNormMatrixProofExt`: `sum_sq`
/// (8) + `r_magnitude` (8) + `dot` (8). O(rows), NOT O(2ⁿ): the pleasant case.
/// (The 13 B/row rsqrt residual certificate is gone: the verifier recomputes the
/// residual from `r_magnitude` and `sum_sq`: see `reduce::check_rsqrt_approx`.)
pub const DRMSNORM_ROW_BYTES: usize = 8 + 8 + 8;

/// Per-ROW bytes revealed by `stark::train::ext::DsoftmaxProofExt`: `dot` (8).
pub const DSOFTMAX_ROW_BYTES: usize = 8;

/// Per-ELEMENT bytes revealed by `stark::requant_ext::SoftmaxRequantProofExt`:
/// ONE field element, the recombination `z = q·D + rem`.
///
/// It was `q` (8) + `rem_sign` (1) + `rem_mag` (8) = 17: a third denominator
/// again, since the Fiat-Shamir image spent a whole 8-byte element on that sign
/// bit and so charged 24. The reveal is now one element and all three
/// denominators agree.
pub const REQUANT_ELEM_BYTES: usize = 8;

/// The shape of one proven SGD step at model scale. Dims are log2 except the
/// head/layer counts.
#[derive(Clone, Copy, Debug)]
pub struct TrainingRevealDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_dim_vars: usize,
    /// PADDED vocab (the cast/lookup arguments are over 2ⁿ tensors).
    pub n_vocab_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub layers: usize,
    /// Tied embed/unembed (true for Llama-3.2-1B): ONE master, ONE cast tie.
    pub tied_embedding: bool,
}

impl TrainingRevealDims {
    /// Llama-3.2-1B: 16 layers, d_model 2048, d_ff 8192, head_dim 64, 32 q-heads
    /// / 8 kv-groups, vocab 128256 → padded 2^17, a 2^5 = 32-position window.
    pub fn llama_3_2_1b() -> Self {
        TrainingRevealDims {
            n_s_vars: 5,
            n_model_vars: 11,
            n_ff_vars: 13,
            n_dim_vars: 6,
            n_vocab_vars: 17,
            n_q_heads: 32,
            n_kv_heads: 8,
            layers: 16,
            tied_embedding: true,
        }
    }
}

/// One master tensor family and the element count of ONE of its cast ties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MasterTie {
    pub name: &'static str,
    /// How many tensors of this shape the step updates.
    pub count: usize,
    /// Elements in ONE such tensor (= records in ONE cast reveal).
    pub elems: usize,
}

#[derive(Clone, Debug)]
pub struct TrainingRevealProjection {
    /// Padded parameter count over every tensor the step updates.
    pub params: usize,
    /// Cast ties per step (one fused tie per master tensor).
    pub master_tensors: usize,
    pub per_tensor: Vec<MasterTie>,
    /// Master tie as PROOF bytes (`cast_proof_bytes_per_elem()` per element).
    pub master_tie_proof_bytes: usize,
    /// Master tie as the resident D→H ledger counts it.
    pub master_tie_d2h_bytes: usize,
    /// Master tie as host RAM the proof holds.
    pub master_tie_ram_bytes: usize,
    /// The irreducible bus term: materializing the wide masters (8 B/element).
    pub master_wide_d2h_bytes: usize,
    pub drmsnorm_invocations: usize,
    pub drmsnorm_bytes: usize,
    pub dsoftmax_invocations: usize,
    pub dsoftmax_bytes: usize,
    /// One revealed `grad_W(ρ)` per master tensor.
    pub sgd_scalars: usize,
    pub sgd_bytes: usize,
    /// CE head: wide-exp digits + requant q/rem + the onehot scalar.
    pub ce_head_bytes: usize,
    /// The FORWARD capture's activation reveals (the inference term, re-paid per
    /// step). The backward's own cast VJPs add a comparable O(activation) term,
    /// counted separately by [`Self::activation_bytes_fwd_bwd`].
    pub fwd_activation_bytes: usize,
}

impl TrainingRevealProjection {

    pub fn activation_bytes_fwd_bwd(&self) -> usize {
        2 * self.fwd_activation_bytes
    }

    /// Every per-step reveal that is NOT the master tie.
    pub fn non_master_bytes(&self) -> usize {
        self.drmsnorm_bytes
            + self.dsoftmax_bytes
            + self.sgd_bytes
            + self.ce_head_bytes
            + self.activation_bytes_fwd_bwd()
    }

    pub fn total_proof_bytes(&self) -> usize {
        self.master_tie_proof_bytes + self.non_master_bytes()
    }

    /// How many times the master tie outweighs every other per-step reveal.
    ///
    /// This doubles as the **crossover batch size**: every other reveal scales
    /// with the batch (activations, CE head, the per-row VJP reveals) while the
    /// tie is paid once per STEP, so at a data-parallel batch of this many
    /// sequences the tie stops being the dominant reveal term. That is the one
    /// lever available without changing the discharge.
    pub fn dominance_ratio(&self) -> f64 {
        self.master_tie_proof_bytes as f64 / self.non_master_bytes() as f64
    }
}

/// Seconds to move `bytes` at `gb_per_s` (decimal GB/s, the PCIe convention).
pub fn d2h_secs(bytes: usize, gb_per_s: f64) -> f64 {
    bytes as f64 / (gb_per_s * 1e9)
}

/// Project the per-STEP reveal volume of a proven training step (T2).
///
/// Weight side: the resident training port keeps every fp8 shadow virtual and
/// discharges it with the FUSED master tie (§4.1), so each master tensor pays
/// exactly ONE point-independent cast reveal per step: `#params` records,
/// independent of how many fp8-view claims the step raises and independent of
/// the sequence length.
pub fn training_reveal_projection(d: TrainingRevealDims) -> TrainingRevealProjection {
    let (s, dm, dff, dh, voc) = (
        1usize << d.n_s_vars,
        1usize << d.n_model_vars,
        1usize << d.n_ff_vars,
        1usize << d.n_dim_vars,
        1usize << d.n_vocab_vars,
    );

    // --- the master tie: one fused cast reveal per master tensor per step ---
    let mut per_tensor = vec![
        MasterTie { name: "Wq (per q-head)", count: d.layers * d.n_q_heads, elems: dm * dh },
        MasterTie { name: "Wo (per q-head)", count: d.layers * d.n_q_heads, elems: dh * dm },
        MasterTie { name: "Wk (per kv-grp)", count: d.layers * d.n_kv_heads, elems: dm * dh },
        MasterTie { name: "Wv (per kv-grp)", count: d.layers * d.n_kv_heads, elems: dm * dh },
        MasterTie { name: "Wgate", count: d.layers, elems: dm * dff },
        MasterTie { name: "Wup", count: d.layers, elems: dm * dff },
        MasterTie { name: "Wdown", count: d.layers, elems: dff * dm },
        MasterTie { name: "E (embed/unembed)", count: 1, elems: voc * dm },
    ];
    if !d.tied_embedding {
        per_tensor.push(MasterTie { name: "W_unemb (untied)", count: 1, elems: voc * dm });
    }
    let params: usize = per_tensor.iter().map(|m| m.count * m.elems).sum();
    let master_tensors: usize = per_tensor.iter().map(|m| m.count).sum();

    // --- the O(rows) hybrid reveals ---
    // d-RMSNorm: two per layer (attn-norm + mlp-norm) + the head's final norm.
    let drmsnorm_invocations = 2 * d.layers + 1;
    let drmsnorm_bytes = drmsnorm_invocations * (s * DRMSNORM_ROW_BYTES + EXT_ELEM_BYTES);
    // d-softmax: the attention VJP, one per q-head per layer (the LM-head loss
    // gradient goes through `prove_ce_grad_ext`, not `prove_dsoftmax_matrix_ext`).
    let dsoftmax_invocations = d.layers * d.n_q_heads;
    let dsoftmax_bytes = dsoftmax_invocations * (s * DSOFTMAX_ROW_BYTES + EXT_ELEM_BYTES);
    // SGD: one revealed grad_W(ρ) per master tensor.
    let sgd_scalars = master_tensors;
    let sgd_bytes = sgd_scalars * EXT_ELEM_BYTES;

    // --- the CE head (full-vocab, per step) ---
    let ce_elems = s * voc;
    let ce_head_bytes = s * 8                                   // wide-exp per-row s_max
        + ce_elems * 8                                          // wide-exp deltas (ONE u64 each)
        + ce_elems * REQUANT_ELEM_BYTES                         // softmax requant z
        + EXT_ELEM_BYTES; // onehot_at

    // --- the forward capture's activation reveals (the inference term) ---
    let mlp = reveal_projection(MlpHalfDims {
        n_s_vars: d.n_s_vars,
        n_model_vars: d.n_model_vars,
        n_ff_vars: d.n_ff_vars,
    });
    let attn = attention_reveal_projection(
        d.n_s_vars, d.n_model_vars, d.n_dim_vars, d.n_q_heads, d.n_kv_heads,
    );
    let fwd_activation_bytes = d.layers * (mlp.total() + attn);

    TrainingRevealProjection {
        params,
        master_tensors,
        per_tensor,
        master_tie_proof_bytes: params * cast_proof_bytes_per_elem(),
        master_tie_d2h_bytes: params * cast_d2h_bytes_per_elem::<crate::fp8::Fp8>(),
        master_tie_ram_bytes: params * cast_ram_bytes_per_elem::<crate::fp8::Fp8>(),
        master_wide_d2h_bytes: params * WIDE_ELEM_BYTES,
        drmsnorm_invocations,
        drmsnorm_bytes,
        dsoftmax_invocations,
        dsoftmax_bytes,
        sgd_scalars,
        sgd_bytes,
        ce_head_bytes,
        fwd_activation_bytes,
    }
}
