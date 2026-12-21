pub use zkml_reduction::proof_wire::*;

/// Census over a spill decoded as the verifier decodes it: the masked tail is
/// keyed on byte 8 of the statement the prover adopted, restored afterwards.
#[cfg(feature = "skel")]
pub fn census_spilled_at_statement(
    p: &zkml_reduction::resident::model::sound::ModelSoundProof,
    layers: Option<&LayerSpill>,
) -> ProofSizeCensus {
    use zkml_reduction::resident::reduce::masked_port as mp;
    let prev = mp::statement_byte();
    mp::set_statement_byte(zkml_reduction::skel::sb13().and_then(|s| s.get(8).copied()).unwrap_or(0));
    let c = census_spilled(p, layers);
    mp::set_statement_byte(prev);
    c
}
