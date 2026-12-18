#!/usr/bin/env bash
set -euo pipefail
CDPATH= cd -- "$(dirname -- "$0")/.."

usage() {
    echo 'Usage: bash scripts/build.sh [--cpu | --gpu] [--dry-run]'
    exit "${1:-2}"
}

mode=
dry_run=0
for arg in "$@"; do
    case $arg in
        --cpu|--gpu) [[ -z $mode ]] || usage >&2; mode=$arg ;;
        --dry-run) (( ! dry_run )) || usage >&2; dry_run=1 ;;
        -h|--help) usage 0 ;;
        *) usage >&2 ;;
    esac
done
mode=${mode:---cpu}

if (( ! dry_run )); then
    "$BASH" deploy/deploy_wizard.sh --target local "$mode"
    export RUSTUP_AUTO_INSTALL=0
    for tool in cargo rustc; do
        version=$("$tool" --version)
        if [[ $version != "$tool 1.100.0 "* ]]; then
            echo "Build requires $tool 1.100.0." >&2
            exit 1
        fi
    done
    mkdir -p artifacts/bin
fi

build() {
    local target=artifacts/target/$1 package=$2 features=$3 bin
    shift 3
    local args=(build --manifest-path prover/Cargo.toml --locked --release
                --no-default-features -p "$package" --features "$features")
    for bin in "$@"; do
        args+=(--bin "$bin")
    done
    if (( dry_run )); then
        printf 'CARGO_TARGET_DIR=%s cargo %s\n' "$target" "${args[*]}"
        return
    fi
    CARGO_TARGET_DIR="$PWD/$target" cargo "${args[@]}"
    for bin in "$@"; do
        cp "$target/release/$bin" artifacts/bin/
    done
}

# skel pulls in test-support. Keep it out of both CPU builds.
build expect zkml-proto field_k3,stmt_dev pt1_expect
build verify zkml-reduction field_k3,stmt_dev zkml_verify_file
if [[ $mode == --gpu ]]; then
    export ZKML_CUDA_ARCH=sm_90
    if (( dry_run )); then
        printf 'ZKML_CUDA_ARCH=%s ' "$ZKML_CUDA_ARCH"
    else
        # build.rs probes PATH and cc uses NVCC. Select the same toolkit.
        export PATH="$CUDA_PATH/bin:$PATH" NVCC="$CUDA_PATH/bin/nvcc"
    fi
    build producer-sm_90 zkml-proto cuda_kernels,field_k3,skel,stmt_dev \
        zkml_register zkml_prove_to_file
fi
echo 'Output: artifacts/bin/'
