#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if [[ ! -f test/Manifest.toml ]]; then
    julia --project=test -e 'using Pkg; Pkg.instantiate()'
fi

echo "TEST_JULIA_FLAGS=default"
/usr/bin/time -p julia --project=test test/runtests.jl
