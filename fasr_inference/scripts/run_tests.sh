#!/usr/bin/env bash
set -euo pipefail
CDPATH= cd -- "$(dirname -- "$0")/.."

if [[ $# != 1 || ${1:-} != --offline ]]; then
    echo 'Usage: bash scripts/run_tests.sh --offline' >&2
    exit 2
fi

for script in deploy/*.sh scripts/*.sh; do
    bash -n "$script"
done
sh -n experimental_setup/export_model.sh
bash scripts/test_build.sh
python3 -I -B scripts/test_package.py
python3 -I -B scripts/test_verify_registered.py
echo 'Offline package checks passed. No native build or proof was run.'
