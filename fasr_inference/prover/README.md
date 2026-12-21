# Prover and verifier workspace

Start with the [package guide](../README.md). This directory contains the source for a development statement, not a runnable private service.

| Location | Responsibility |
| --- | --- |
| [src/](src/) | `zkml-proto`: model arithmetic, witness generation, the owner binaries and the CPU expectation builder. |
| [cuda/](cuda/) | Device sources and local headers selected by [build.rs](build.rs), including the `1to1/` units. |
| [zkml-reduction/](zkml-reduction/) | CPU arithmetic, proof decoding and the standalone [file verifier](zkml-reduction/src/bin/zkml_verify_file.rs). This crate does not depend on the producer. |
| [zkml-verifier/](zkml-verifier/) | Statement types, wire checks, model expectations and registration logic. Its dependency table is empty. |
| [python/](python/) | Local snapshot conversion. Use the [setup wrapper](../experimental_setup/README.md) to select the public configuration. |
| [vendor/](vendor/) | The workspace's patched `ark-ec` dependency and its license files. |

The [registered client](src/bin/pt1_expect.rs) uses helpers from the root crate, so it is a separate CPU program, not an independent implementation of the protocol. The [source map](../docs/specs/active_legacy_future_map.md) traces the F7 path through the shared modules.

## Scope of the export

This is a source distribution, not a byte-for-byte mirror of the development repository. It includes selected self-contained tests. Checkpoint-derived fixtures, the original test census, the training example, historical size estimates and machine-specific launchers are not part of the package. Some shared modules still handle older statements and training.

The [device policy](src/v4_route.rs) has no private exceptions for `OPEN_ONLY_FLAGS`. Private profiles refuse those flags, including the [device witness](src/gpu1to1/wit_dev.rs). The open profile can still use them.

The optional `wire-classify` diagnostic requires trace records that are not distributed. The reduction crate refuses that build. Instrumentation hooks remain in the source. Use the [separate build commands](../scripts/README.md), not `--all-features`.

## Native tests

On Linux with the [build prerequisites](../deploy/README.md), run from `fasr_inference/prover/`:

```sh
cargo test --locked -p zkml-verifier --features field_k3,stmt_dev --lib
cargo test --locked -p zkml-proto --features field_k3,stmt_dev --bin pt1_expect
cargo test --locked -p zkml-proto --features field_k3,stmt_dev --test private_device_policy
```

The checks exercise statement and request handling and the [private device policy](tests/private_device_policy.rs). Test builds can enable development helpers. Do not use their binaries for verification. Private proving remains [on hold](../docs/ARCHITECTURE.md#host-memory).
