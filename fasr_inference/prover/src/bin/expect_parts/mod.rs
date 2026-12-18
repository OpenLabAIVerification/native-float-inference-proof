//! Submodules split out of `zkml_expect_from_model` (Seam S0Z pure move).

pub mod fracs;
pub mod register;

use zkml_verifier::expectation::ModelExpectation;
use zkml_verifier::statement_v13::{LayerDesign, StatementVersion};

/// Statement-version-4 auditor bundle carried across expectation arms.
pub type V4Spec = (StatementVersion, Option<LayerDesign>, u8);

/// What this file says about the RUN: one line on each arm, because the private
/// arm's whole content is what it declines to say.
pub fn print_run_pin(e: &ModelExpectation) {
    match &e.token_ids {
        Some(ids) => println!(
            "  pins the RUN: {} input token id(s) = {:?}, and the claim `prompt_len = {}, \
             response = {:?}` ({} claimed position(s), argmax at each), eos_ids = {:?}",
            ids.len(),
            &ids[..ids.len().min(8)],
            e.prompt_len,
            &e.response[..e.response.len().min(8)],
            e.response.len(),
            e.eos_ids
        ),
        None => {
            println!(
                "  pins the RUN: NO prompt (--private-prompt), and the claim \
                 `prompt_len = {}, response = {:?}`. REQUIRES the statement to name no token \
                 ids and to declare `hiding.x0`; `x0_root` is not compared. This arm proves \
                 ONE position: the statement is refused with `prompt_len` below the sequence \
                 length, because teacher forcing needs the ids it declines to name.",
                e.prompt_len,
                &e.response[..e.response.len().min(8)]
            );
            println!(
                "  WHAT THIS DOES NOT BUY: the PROOF still publishes the prompt at layer 0 \
                 through the attention row scales, the bf16 cast reveals and the MLP gather \
                 table. This pin is about \
                 the STATEMENT. `prompt_len` is the exact prompt length, and is public."
            );
        }
    }
}
