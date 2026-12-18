use std::collections::BTreeMap;

use crate::goldilocks::Goldilocks as B;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WitnessSite {
    /// **`mlp h (silu⊙up)`**: the SwiGLU product at layer `layer`, i.e. the WIDE
    /// value of record that the MLP's down-GEMM operand edge is cast from.
    ///
    /// The first site because it is the one with the deepest downstream check
    /// stack (all six rows of the table above), so it is the site at which the
    /// "ingestion bypasses nothing" claim is worth the most.
    MlpH { layer: usize },
}

impl WitnessSite {
    /// The site's tensor-kind name, matching the `scale::trace_buffer` site
    /// strings the guards' own diagnostics use: so a refusal reads the same
    /// whichever supplier produced the tensor.
    pub fn name(self) -> &'static str {
        match self {
            WitnessSite::MlpH { .. } => crate::resident::mlp::sound::H_SITE,
        }
    }

    /// Which layer of the stack this site is in.
    pub fn layer(self) -> usize {
        match self {
            WitnessSite::MlpH { layer } => layer,
        }
    }
}

/// **THE PUBLIC CONTRACT OF A SITE**: everything an outside supplier has to know
/// in order to produce a tensor the forward will accept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiteContract {
    pub site: WitnessSite,
    /// **SHAPE**, `rows × cols`: the properties the downstream cast and GEMM
    /// cannot see, because they take their dimensions from the caller, and
    /// therefore the things the seam itself checks.
    ///
    /// Both dimensions, not just their product: the flat buffer of a `rows × cols`
    /// tensor and of its `cols × rows` transpose have the same length, and the
    /// down-GEMM would happily contract the wrong axis of either. The M1
    /// witness dump (`python/m1/witness.py`) carries a `shape` list per tensor for
    /// exactly this reason, so the supplier always has both numbers to state.
    pub rows: usize,
    pub cols: usize,
    /// **The ANALYTIC exponent the forward declares at this site**, from public
    /// leaf exponents (here: `hadamard(frac(silu table), frac(up))`).
    ///
    /// This is contract, NOT a seam check. The forward derives the buffer's true
    /// shared frac by TIGHTENING this with `scale::guard_budget`, which is also
    /// what refuses an over-budget buffer: so an ingested tensor must go through
    /// that same derivation rather than declare an exponent of its own, and the
    /// seam deliberately does not test the values against it. It is carried
    /// because a supplier that does not know the site's declared exponent cannot
    /// produce a conforming tensor, and because `WitnessIngest::manifest` is how a
    /// supplier finds out.
    pub analytic: crate::scale::Frac,
}

impl SiteContract {
    /// The `mlp.h` contract for one layer at a given `rows × d_ff`.
    pub fn mlp_h(layer: usize, rows: usize, d_ff: usize, analytic: crate::scale::Frac) -> Self {
        Self { site: WitnessSite::MlpH { layer }, rows, cols: d_ff, analytic }
    }

    /// Element count: `rows · cols`.
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// **THE SUPPLIER.** Which sites' tensors come from outside; everything absent
/// comes from the internal forward.
///
/// [`WitnessIngest::internal`]: an empty supplier: is the default and is what
/// every production entry point passes today, so the forward is bit- and
/// transcript-identical to the pre-seam one.
/// A tensor as a supplier hands it over: the values, and the SHAPE the supplier
/// believes they have. The shape is the supplier's own claim, checked against the
/// site's contract: it is not inferred from the length, because inferring it is
/// precisely what makes a transpose invisible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuppliedTensor {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<B>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WitnessIngest {
    supplied: BTreeMap<WitnessSite, SuppliedTensor>,
    /// **THE MANIFEST**: every contract the forward resolved, in the order it
    /// resolved them, whether supplied or computed internally.
    ///
    /// This is the discovery half of the interface. A supplier cannot produce a
    /// conforming tensor without knowing the site's element count and declared
    /// exponent, and hard-coding either against a shape is how the two drift. So a
    /// run with `WitnessIngest::internal()` doubles as the query: run it once, read
    /// `manifest()`, supply against those contracts.
    manifest: Vec<SiteContract>,
}

impl WitnessIngest {
    /// **THE DEFAULT SUPPLIER: the internal forward.** No site is ingested.
    pub fn internal() -> Self {
        Self { supplied: BTreeMap::new(), manifest: Vec::new() }
    }

    /// Every site the forward resolved, in order: see the [`Self::manifest`]
    /// field docs. Empty until a forward has run with this supplier.
    pub fn manifest(&self) -> &[SiteContract] {
        &self.manifest
    }

    /// Supply `site`'s tensor from outside, with the SHAPE the supplier claims for
    /// it. Builder-style so a caller can chain several sites.
    ///
    /// The shape is required rather than inferred. A `rows × cols` tensor and its
    /// transpose flatten to the same length, so a length-only interface cannot
    /// tell them apart: and the down-GEMM, which takes its dimensions from the
    /// caller, would contract the wrong axis without complaint. The M1 witness
    /// container records `shape` per tensor, so a supplier reading that dump always
    /// has both numbers.
    pub fn supply(mut self, site: WitnessSite, rows: usize, cols: usize, values: Vec<B>) -> Self {
        self.supplied.insert(site, SuppliedTensor { rows, cols, values });
        self
    }

    /// [`Self::supply`] against a contract taken from [`Self::manifest`]: the
    /// intended workflow, and the one that cannot get the shape wrong.
    pub fn supply_for(mut self, contract: &SiteContract, values: Vec<B>) -> Self {
        self.supplied.insert(
            contract.site,
            SuppliedTensor { rows: contract.rows, cols: contract.cols, values },
        );
        self
    }

    /// True when nothing is ingested: i.e. this is the pre-seam forward exactly.
    pub fn is_internal(&self) -> bool {
        self.supplied.is_empty()
    }

    /// The sites this supplier covers, in a stable order.
    pub fn sites(&self) -> impl Iterator<Item = WitnessSite> + '_ {
        self.supplied.keys().copied()
    }

    fn get(&self, site: WitnessSite) -> Option<&SuppliedTensor> {
        self.supplied.get(&site)
    }
}

/// The panic text a shape refusal produces. Exposed so the gates can assert on it
/// rather than on a substring they invent.
pub fn shape_refusal(contract: &SiteContract, got_rows: usize, got_cols: usize, got_len: usize) -> String {
    format!(
        "INGESTED WITNESS REFUSED at site `{}` (layer {}): the supplier gave a \
         {got_rows}x{got_cols} tensor of {got_len} elements and the forward's contract here is \
         {}x{} = {} — SHAPE is the one defect the downstream checks cannot catch, because the \
         cast and the GEMM take their dimensions from the caller and would silently \
         re-interpret it. Note both dimensions are checked, not just the product: a transpose \
         has the same length and contracts the wrong axis.",
        contract.site.name(),
        contract.site.layer(),
        contract.rows,
        contract.cols,
        contract.len(),
    )
}

/// **THE SEAM.** Produce the site's tensor: from the supplier if it has one,
/// otherwise by running `compute`.
///
/// The returned handle is fed to the identical downstream code either way: which
/// is what makes "ingestion bypasses no check" a structural property rather than a
/// promise. See the module docs for the full inventory.
///
/// Panics (refuses) if a supplied tensor's SHAPE does not match the contract ,
/// both dimensions and the length they imply.
pub fn resolve_resident(
    p: &mut GpuPipeline,
    contract: &SiteContract,
    ingest: &mut WitnessIngest,
    compute: impl FnOnce(&mut GpuPipeline) -> DeviceResident<B>,
) -> DeviceResident<B> {
    ingest.manifest.push(*contract);
    let Some(t) = ingest.get(contract.site) else {
        return compute(p);
    };

    assert!(
        t.rows == contract.rows && t.cols == contract.cols && t.values.len() == contract.len(),
        "{}",
        shape_refusal(contract, t.rows, t.cols, t.values.len())
    );
    let _g = crate::profile::scope("wit.ingest");
    // UPLOAD, not adopt: this tensor crossed the host boundary and the ledger
    // must say so. See the module docs.
    p.upload_base(&t.values)
}
