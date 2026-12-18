# Which code applies to F7?

**DEV: private weights, not masked.** Active means part of the [registered one-token interface](README.md), not approval to run the private prover.

## Active source

| Follow this question | Start here |
| --- | --- |
| How is the model identified? | [`pt1_expect::build`](../../prover/src/bin/pt1_expect.rs) calls [`v6zk::admit`](../../prover/zkml-verifier/src/registration_v4/v6zk.rs) with the [range verifier](../../prover/zkml-verifier/src/registration_v4/wrange.rs) and [C2' opener](../../prover/zkml-reduction/src/fasr_next/c2p_verify/joint.rs). The registered root goes into MR14. The [private statement](../../prover/zkml-verifier/src/statement_v14.rs) uses a zero weight-file hash. |
| Where does the owner use the registration? | [`registered::check_env_for`](../../prover/src/skel/v4.rs) checks the model record and owner state. [Forward inference](../../prover/src/resident/model/faithful_inference.rs) supplies the layer outputs used by the [model prover](../../prover/src/resident/model/sound.rs). |
| How is the request checked? | [`ModelExpectation::check`](../../prover/zkml-verifier/src/expectation/mod.rs) compares the prompt IDs, prompt length, response and stop IDs. [`open_v4`](../../prover/zkml-reduction/src/skel/v4v.rs) rejects a private response length other than one. |
| Where is the proof checked? | The [standalone verifier](../../prover/zkml-reduction/src/bin/zkml_verify_file.rs) calls `verify_sound_inference_streamed_sv`. The [proof-end check](../../prover/zkml-reduction/src/fasr_next/c2p_verify/v4.rs) uses `verify_end_registered`. The prover's internal check is not the client's verdict. |

## Shared names and older paths

- [Version dispatch](../../prover/zkml-verifier/src/fasr_next.rs) matters more than file names. `base_version(0xF7)` is `4`. `is_v6zk` covers both `0xF6` and `0xF7`; `is_v6_exact` excludes F7. `is_v7zk` selects F7 alone. The client fixes F7, with no fallback to an older byte.
- [`zkml_expect_from_model`](../../prover/src/bin/zkml_expect_from_model.rs) loads a model before its `--registered` branch. Its `--register` and `--rotate` modes are refused at F7. It is not the checkpoint-free builder.
- The [generation cache](../../prover/src/resident/model/faithful_inference.rs) serves a different path. Cached decoding, sampling and multi-token replies are outside this check.

## Pending

Private proving is on hold because of the [host erasure gaps](../ARCHITECTURE.md#host-memory). Privacy of the full verifier view, including repeated use, remains unestablished. F7 requires `stmt_dev`; a build without it refuses the byte. Neither a DEV verdict nor a `test-support` build establishes release readiness.
