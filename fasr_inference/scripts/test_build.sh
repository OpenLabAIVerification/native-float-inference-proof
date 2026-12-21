#!/usr/bin/env bash
set -euo pipefail
CDPATH= cd -- "$(dirname -- "$0")/.."

fail() {
    echo "Wrapper test failed: $1" >&2
    exit 1
}

tmp=$(mktemp -d)
[[ -d $tmp ]] || fail 'no temporary directory'
trap 'rm -rf -- "${tmp:?}"' EXIT
mkdir "$tmp/scripts" "$tmp/deploy" "$tmp/tools"
cp scripts/build.sh "$tmp/scripts/"
cp deploy/deploy_wizard.sh "$tmp/deploy/"
ln -s "$(type -P dirname)" "$tmp/tools/dirname"
printf '%s\n' '#!/bin/sh' 'echo "$TEST_OS"' > "$tmp/tools/uname"
chmod +x "$tmp/tools/uname"

# The copies can see only dirname and the simulated host, never a toolchain.
os=Other
run() (
    cd "$tmp"
    env -i PATH="$PWD/tools" TEST_OS="$os" "$BASH" "$@"
)

reject() {
    local status=$1 reason=$2 output rc
    shift 2
    if output=$(run "$@" 2>&1); then
        fail "accepted $*"
    else
        rc=$?
    fi
    [[ $rc == "$status" && $output == *"$reason"* ]] || fail "$*: $output"
}

plan() {
    local expected=$1 actual
    shift
    actual=$(run scripts/build.sh --dry-run "$@")
    [[ $actual == "$expected" ]] || fail "unexpected plan for $*: $actual"
}

common='cargo build --manifest-path prover/Cargo.toml --locked --release --no-default-features'
cpu="CARGO_TARGET_DIR=artifacts/target/expect $common -p zkml-proto --features field_k3,stmt_dev --bin pt1_expect
CARGO_TARGET_DIR=artifacts/target/verify $common -p zkml-reduction --features field_k3,stmt_dev --bin zkml_verify_file"
gpu="ZKML_CUDA_ARCH=sm_90 CARGO_TARGET_DIR=artifacts/target/producer-sm_90 $common -p zkml-proto --features cuda_kernels,field_k3,skel,stmt_dev --bin zkml_register --bin zkml_prove_to_file"
out='Output: artifacts/bin/'
plan "$cpu
$out"
plan "$cpu
$out" --cpu
plan "$cpu
$gpu
$out" --gpu

preview=$(run deploy/deploy_wizard.sh --target local --dry-run)
[[ $preview == *1.100.0* && $preview != *CUDA* ]] || fail 'CPU preflight'
preview=$(run deploy/deploy_wizard.sh --target local --gpu --dry-run)
[[ $preview == *sm_90* ]] || fail 'GPU preflight'
reject 2 Usage: deploy/deploy_wizard.sh --target remote --dry-run
reject 2 Usage: deploy/deploy_wizard.sh --target
reject 2 Usage: scripts/build.sh --cpu --gpu --dry-run
reject 2 Usage: scripts/build.sh --dry-run --features test-support
reject 1 'require Linux' scripts/build.sh
reject 1 'require Linux' scripts/build.sh --gpu
os=Linux
reject 1 'Missing cargo' scripts/build.sh --cpu
reject 1 'CUDA_PATH' scripts/build.sh --gpu
[[ ! -e $tmp/artifacts ]] || fail 'unexpected artifacts'
echo 'Build wrapper checks passed.'
