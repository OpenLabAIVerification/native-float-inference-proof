#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash deploy/deploy_wizard.sh --target local [--cpu | --gpu] [--dry-run]'
    exit "${1:-2}"
}

fail() {
    echo "Preflight: $1" >&2
    exit 1
}

target=
mode=
dry_run=0
while (( $# )); do
    case $1 in
        --target)
            [[ -z $target && ${2:-} == local ]] || usage >&2
            target=local
            shift ;;
        --cpu|--gpu) [[ -z $mode ]] || usage >&2; mode=$1 ;;
        --dry-run) (( ! dry_run )) || usage >&2; dry_run=1 ;;
        -h|--help) usage 0 ;;
        *) usage >&2 ;;
    esac
    shift
done
[[ $target == local ]] || usage >&2

if (( dry_run )); then
    echo 'Local preflight (dry run): Linux, Rust 1.100.0 (cargo and rustc), cc and ar.'
    if [[ $mode == --gpu ]]; then
        echo 'Also check c++, CUDA_PATH, nvcc for sm_90, CUDA runtime and cuBLAS.'
    fi
    exit 0
fi

[[ $(uname -s) == Linux ]] || fail 'Builds require Linux.'
tools=(cargo rustc cc ar)
if [[ $mode == --gpu ]]; then
    tools+=(c++)
    [[ ${CUDA_PATH:-} == /* ]] || fail 'Set CUDA_PATH to the absolute CUDA toolkit root.'
    [[ -f $CUDA_PATH/bin/nvcc && -x $CUDA_PATH/bin/nvcc ]] || fail 'Missing executable nvcc.'
    for file in include/cuda_runtime.h include/cublas_v2.h lib64/libcudart.so lib64/libcublas.so; do
        [[ -f $CUDA_PATH/$file ]] || fail "Missing ${file##*/} in the CUDA toolkit."
    done
fi
for tool in "${tools[@]}"; do
    command -v "$tool" >/dev/null || fail "Missing $tool."
done
echo 'Local build tools found (presence check only).'
