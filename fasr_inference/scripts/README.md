# Build and client commands

Run these commands from `fasr_inference/`.

| Command | Purpose |
| --- | --- |
| `bash scripts/run_tests.sh --offline` | Check shell syntax, Python sources, model pins, local includes and guide links. Exercise the build plan and client with synthetic inputs. |
| `bash scripts/build.sh --cpu --dry-run` | Print the separate Cargo commands without invoking a toolchain. |
| `bash scripts/build.sh --cpu` | Build `pt1_expect` and `zkml_verify_file` on Linux. |
| `bash scripts/build.sh --gpu` | Also build `zkml_register` and `zkml_prove_to_file` for `sm_90`. This does not run them. |

The [host preflight](../deploy/README.md) checks the local machine. Build outputs go to `artifacts/bin/`, with separate Cargo target directories under `artifacts/target/`. Only use binaries from a successful build of the intended sources.

## Registered client

Use `python3 -I scripts/verify_registered.py --help` for the interface. Supply all five options exactly once:

| Option | Caller supplies |
| --- | --- |
| `--registration` | The public registration file, not an expectation or MR14 sidecar. |
| `--registration-sha256` | Its independently authenticated digest, in hex. Do not derive it from the received file. |
| `--ids` | A file containing the client's own 4,096 comma-separated decimal input IDs. |
| `--reply` | A file containing the single decimal token ID the client observed. |
| `--proof` | The inference proof to check. |

The wrapper starts the [expectation builder](../prover/src/bin/pt1_expect.rs) and [verifier](../prover/zkml-reduction/src/bin/zkml_verify_file.rs) with an empty environment. It keeps the expectation and MR14 in a private temporary directory and removes them at exit. This is not a sandbox. Use trusted local binaries and keep the input files stable while checking them.

The only positive verdict is `VERIFIED BOUND DEV F7` with exit status `0`. Argument errors, missing files, child failures and mismatched verdicts are not acceptances. The wrapper does not pass through `--unbound`, `--expect-reject` or a caller-supplied expectation.

## What the offline tests cover

[test_build.sh](test_build.sh) checks the feature sets and unsupported hosts. [test_package.py](test_package.py) checks the source layout and public config, including incompatible settings. [test_verify_registered.py](test_verify_registered.py) substitutes temporary executables to test argument handling, the handoff between programs and refusal paths. Those tests do not exercise the proof arithmetic. See [native tests](../prover/README.md#native-tests) for the Linux commands.
