# Local build preflight

Run from `fasr_inference/`. The wizard checks local prerequisites only. It does not install software or start a service.

```bash
bash deploy/deploy_wizard.sh --target local --dry-run
bash scripts/build.sh --cpu --dry-run
bash scripts/build.sh --gpu --dry-run
bash scripts/test_build.sh
```

These commands work offline with Bash 3.2 or newer. Omit `--dry-run` from the wizard to check Linux and tool presence. Add `--gpu` to include CUDA checks.

## Build on Linux

Use Rust and Cargo 1.100.0, `cc` and `ar`. Cargo may fetch locked dependencies. Set `CARGO_NET_OFFLINE=true` to use an existing cache.

- `bash scripts/build.sh --cpu` (default) builds `pt1_expect` and `zkml_verify_file` separately with `field_k3,stmt_dev`.
- `bash scripts/build.sh --gpu` also builds `zkml_register` and `zkml_prove_to_file` for `sm_90`. Set `CUDA_PATH` to the absolute toolkit root. This requires `c++`, `nvcc`, CUDA runtime and cuBLAS headers and libraries. Only the producer enables `skel`, which pulls in `test-support`.

The wrapper copies binaries to `artifacts/bin/` without running them. Cargo's `--release` selects a build profile. F7 is a development statement.
