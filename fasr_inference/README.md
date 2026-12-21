# Native float inference proofs for Llama 3.2 1B Instruct

This package contains a Rust/CUDA prover and a separate CPU verifier. The client asks whether the token it observed is the greedy next token for its own input and a previously registered model, under FASR's exact FP8 arithmetic.

**Development only (`0xF7`): private weights, not masked.** Private proving is on hold. The prover can release host buffers containing logits without first erasing them. See [host memory](docs/ARCHITECTURE.md#host-memory) before working on the owner side. A successful CPU check does not establish confidentiality, equivalence to BF16 inference or release readiness.

## Terms

| Term | Meaning in this package |
| --- | --- |
| `1 × 4096 × 16` | One input of 4,096 token IDs through all 16 transformer layers. The claim covers **one** next token. |
| F7 | The development statement byte. The client pins it together with the input shape and arithmetic settings. |
| Registration | A public commitment to a model with a weight range proof. The client needs an independently trusted SHA-256 of the registration before the request. |
| Expectation | The client's local statement, built from the registration, public settings, original prompt IDs and separately observed reply. |
| MR14 | The model record derived from the accepted registration. The verifier uses it to check the model commitment in the inference proof. |

## Layout

| Path | Start here to |
| --- | --- |
| [deploy/](deploy/README.md) | Check a local Linux host for a CPU or H100 build. |
| [experimental_setup/](experimental_setup/README.md) | Inspect the model configuration or convert an authorized local snapshot. |
| [scripts/](scripts/README.md) | Check the package, build the binaries and run the registered client. |
| [docs/](docs/README.md) | Follow the two data flows and distinguish active code from older paths. |
| [prover/](prover/README.md) | Inspect the Cargo workspace, CUDA sources, verifier and selected tests. |
| [FUTURE_WORK.md](FUTURE_WORK.md) | Review the open work before private proving and further optimization. |

## How one proof is checked

The owner and the client supply different inputs. The owner produces an inference proof. The client runs `pt1_expect` without reading that proof, then gives its own expectation and MR14 to `zkml_verify_file`. Accept only a bound verdict from the latter. An expectation or registration digest chosen by the same untrusted sender as the proof cannot establish model identity.

See the [architecture diagram](docs/ARCHITECTURE.md), [client flow](docs/README.md#operator-steps) and [input formats](docs/specs/README.md). The check covers public token IDs, not text rendering, sampling, a full response or the history of a serving process.

## Dependencies and build environment

- Offline package checks: Bash 3.2 or newer and Python 3.9 or newer on macOS or Linux. No Python packages, GPU, model files or Rust installation required.
- CPU build: Linux, the [pinned Rust toolchain](rust-toolchain.toml), `cc` and `ar`. Cargo can fetch dependencies listed in `prover/Cargo.lock`. Offline builds require a populated cache.
- GPU build: also a C++ compiler and the CUDA toolkit with `nvcc`, cuBLAS and the CUDA runtime. The build targets `sm_90`. Set `CUDA_PATH` to the toolkit root.
- Model export only: see [setup](experimental_setup/README.md) and [requirements.txt](requirements.txt). Neither CPU verification nor the offline checks require a checkpoint.

## Running

Start in `fasr_inference/`. These steps do not provision a machine or launch a private proof.

### 0. Check the package offline

```sh
bash scripts/run_tests.sh --offline
```

### 1. Preview the local prerequisites

```sh
bash deploy/deploy_wizard.sh --target local --dry-run
bash scripts/build.sh --cpu --dry-run
bash scripts/build.sh --gpu --dry-run
```

### 2. Build on Linux

```sh
bash scripts/build.sh --cpu
```

For a source review that also needs the producer binaries, use `bash scripts/build.sh --gpu` instead. Both commands build the CPU tools separately. Only the producer enables `skel`, which pulls in `test-support`. `--release` is a Cargo optimization profile, not approval of the development statement.

### 3. Inspect the public model settings

```sh
sh experimental_setup/export_model.sh --dry-run
```

### 4. Check an independently supplied request and proof

Use the [registered client](scripts/README.md#registered-client) on Linux with the CPU binaries from step 2. Set the variables to files you are authorized to use and to the digest you trusted before the request. No example registration or inference proof is included.

```sh
python3 -I scripts/verify_registered.py \
  --registration "$REGISTRATION" --registration-sha256 "$TRUSTED_SHA256" \
  --ids "$MY_PROMPT_IDS" --reply "$OBSERVED_TOKEN" --proof "$PROOF"
```

Require exit status `0` **and** `VERIFIED BOUND DEV F7`. Otherwise keep the token unverified. The [source map](docs/specs/active_legacy_future_map.md) explains why the older checkpoint-based builder and unbound verification are not substitutes.
