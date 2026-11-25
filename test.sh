#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if [[ ! -f test/Manifest.toml ]] ||
   ! grep -Fxq '[[deps.PointCountingFastGatePrecompile]]' test/Manifest.toml; then
    echo "Preparing the test environment"
    JULIA_PKG_PRECOMPILE_AUTO=0 /usr/bin/time -p julia --startup-file=no --project=test -e '
        using Pkg
        isfile("test/Manifest.toml") && Pkg.resolve()
        Pkg.instantiate(; allow_autoprecomp=false)
        Pkg.precompile(; strict=true)
    '
fi

echo "TEST_JULIA_FLAGS=default"
exec /usr/bin/time -p julia --startup-file=no --project=test test/runtests.jl
