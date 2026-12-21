# Registered inference architecture

**DEV: private weights, not masked.** The client constructs the statement it expects independently of the inference proof. The registration digest must already identify the intended model to the client. A digest supplied alongside an untrusted proof cannot establish that identity.

```mermaid
flowchart TD
    R["Owner registration"] --> B["pt1_expect"]
    P["Trusted registration and template digests"] --> B
    T["Client prompt IDs and observed token"] --> B
    B -->|Local expectation and MR14| V["zkml_verify_file"]
    O["Owner prover"] -->|Inference proof| V
    V --> D["Bound DEV verdict or refusal"]
```

## Where the token comes from

On the owner side, [registration](../prover/src/bin/zkml_register.rs) uses the checkpoint and model key to commit to the weights. The [GPU prover](../prover/src/bin/zkml_prove_to_file.rs) uses that registration and the input sequence. Neither the checkpoint nor the key is a client input. Prompt IDs and the reply token are public statement fields.

In the [resident model](../prover/src/resident/model/sound.rs), `prompt_len == seq_len` leaves only the last input row for `row_argmax`. The forward pass supplies the logits for `OutputClaim.response`. This path has `generate = None`: there is no early generation callback. The prover CLI prints `OUT_TOKEN` after writing the proof.

## Two CPU programs

- [pt1_expect](../prover/src/bin/pt1_expect.rs) checks the registration, builds a local `ModelExpectation` and derives the registered model record (MR14). It does not read the inference proof.
- [zkml_verify_file](../prover/zkml-reduction/src/bin/zkml_verify_file.rs) reads both local files, compares the [expected fields](../prover/zkml-verifier/src/expectation/mod.rs) with the proof's statement, then [checks the streamed proof](../prover/zkml-reduction/src/verifier_boundary.rs). The [registered opening](../prover/zkml-reduction/src/fasr_next/c2p_verify/v4.rs) checks the model commitment against MR14.

[zkml-proto](../prover/Cargo.toml) depends on both [zkml-reduction](../prover/zkml-reduction/Cargo.toml) and [zkml-verifier](../prover/zkml-verifier/Cargo.toml). The reduction crate depends on the verifier crate, which has no dependencies. The CPU builder uses `zkml-proto` helpers. The standalone verifier lives in `zkml-reduction` and has no dependency on `zkml-proto`.

## Host memory

**Private proving is on hold.** The owner must trust its host and GPU with the weights. A bound verdict does not attest to the machine, execution history or memory erasure.

The resident model calls [`MaterializedSecret::into_public_vec`](../prover/src/gpu_pipeline.rs) on the full logits matrix. This moves the allocation out of the wrapper that wipes it on drop. `ModelSoundOutcome.logits` retains it as an ordinary `Vec`. The [head](../prover/src/resident/head/sound.rs) also copies the claimed row into `logit_rows`, and [decoded_row](../prover/zkml-reduction/src/resident/head/sound.rs) builds a vector of integer scores. Dropping these vectors does not guarantee erasure. This is a host-memory issue, not a claim that the proof transmits the full logits.
