# What remains open

The current interface is for development. Work on the GPU prover and CPU verifier can proceed independently, but a change to either side must preserve the statement the client checks.

## Before private proving resumes

The [resident model](prover/src/resident/model/sound.rs) moves the full logits allocation out of its erasing owner. Retain the original next-token decision while keeping logits, copied rows, decoded values and transfer buffers under explicit ownership. Check cleanup on success, refusal and early return. Start with synthetic data and a control that deliberately misses a wipe. Review the [other host copies](docs/ARCHITECTURE.md#host-memory) before lifting the hold.

## Before treating a verdict as a release

- Review the model registration, root binding, numerical bounds and proof format together. A development byte is not a release byte.
- Exercise the complete client on a separate machine with no checkpoint, owner credentials or GPU. Check that changing the registration, prompt or reply independently causes a refusal at the intended check.
- Review what the verifier can learn across registration, repeated proofs and refusals. Keeping the checkpoint off the client is not a privacy argument.
- Recheck the private device paths and wire diagnostics separately. This source package does not carry the records that authorize or calibrate them.

## Optimization work

Profile the owner and the client separately. On the owner, separate forward computation, witness construction, device transfers and proof generation. On the client, separate registration checks, expectation construction, proof decoding and verification. Preserve the original token, the independent CPU check and the rejection cases when comparing changes.

Keep single-token inference distinct from full-response generation. A full response needs its own token handoff and stopping rules.
