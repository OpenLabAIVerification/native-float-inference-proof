# Registered F7 inputs and limits

**DEV: private weights, not masked.** This describes the [current code](active_legacy_future_map.md). Private proving is [on hold](../ARCHITECTURE.md#host-memory).

## Build the expectation

[`pt1_expect REG REG_SHA256 TEMPLATE_SHA256 IDS TOKEN OUT`](../../prover/src/bin/pt1_expect.rs) takes six positional arguments. It needs neither a checkpoint nor a GPU.

| Argument | Source and format |
| --- | --- |
| `REG` | Path to the registration bytes, including the weight range proof. This is not the MR14 file. |
| `REG_SHA256` | SHA-256 of `REG`, authenticated independently before the request. |
| `TEMPLATE_SHA256` | SHA-256 of the intended chat template. It must match the builder's fixed digest. Both digests are 64 hex characters, not paths. |
| `IDS` | Path to the client's own 4,096 comma-separated decimal prompt IDs, in order. |
| `TOKEN` | Path to one decimal ID, the token observed separately from the proof. |
| `OUT` | Fresh local path for the expectation. The builder creates `OUT.mr14` first, then `OUT`. |

The builder rejects `ZKML_` environment variables. It pins the [tokenizer digest](../../prover/zkml-verifier/src/registration_v4/v6zk.rs) but does not apply the template or tokenize text. Use both local files only if the builder succeeds. An expectation supplied by the prover would let the prover choose what to check.

## Check the inference proof

[`zkml_verify_file PROOF --expect OUT --registered-mr14 OUT.mr14`](../../prover/zkml-reduction/src/bin/zkml_verify_file.rs) takes the untrusted proof and the two local files. It [compares the 53-byte MR14 record](../../prover/zkml-verifier/src/registration_v4/v6zk.rs) in the expectation to the record at the start of the sidecar. This does not repeat registration verification.

Require a successful exit and a `VERIFIED` verdict bound to the local expectation for F7. `--unbound` cannot establish that claim. `--expect-reject` reverses the test outcome and is not an acceptance mode.

## Numerical scope

- The [statement](../../prover/zkml-verifier/src/statement_v13.rs) uses `field_k3` (Goldilocks extension `GF(p^3)`). The builder pins [C2' mode 7](../../prover/zkml-verifier/src/statement_v14.rs) and one layer per opening group.
- [FP8 casts](../../prover/zkml-verifier/src/fasr_next.rs) use OCP E4M3 with ties to even. The [non-saturating scan](../../prover/zkml-reduction/src/fasr_next/v4cast.rs) rejects magnitudes above `448 × 2^f` in integer units at fraction `f`. Attention values can have a [tighter cap](../../prover/zkml-reduction/src/fasr_next/requant.rs), for example `7.5` at `avn = 28`, `d_max = 2^32` and `qb = 31`.
- The [F7 RMSNorm relation](../../prover/zkml-reduction/src/fasr_next/n3_mode_t_v2.rs) requires `|X_i| < 2^35` for each integer input and uses a 34-bit row scale.
- The [head](../../prover/zkml-reduction/src/resident/head/sound.rs) selects the lowest ID tied for maximum. Only IDs `0` through `128255` compete, not padding up to `2^17`. The builder pins one reply and an empty early-stop set. This is not a BF16 equivalence check.
