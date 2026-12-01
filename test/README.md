# PointCounting tests

If an existing `test/Manifest.toml` predates `PointCountingFastGatePrecompile`,
resolve it first to add the local helper.

```sh
JULIA_PKG_PRECOMPILE_AUTO=0 julia --startup-file=no --project=test -e 'using Pkg; Pkg.resolve()'
```

Prepare the test environment after a fresh checkout or a change to the test
dependencies.

```sh
julia --startup-file=no --project=test -e 'using Pkg; Pkg.instantiate(; allow_autoprecomp=false); Pkg.precompile(; strict=true)'
```

Run the routine stored fixture correctness gate in a fresh process:

```sh
./test.sh
```

`test.sh` performs first use setup when the test manifest is absent. If the
local manifest predates the precompile helper, the script runs `Pkg.resolve()`
as part of setup to add the local dependency. The script reports setup time
separately. With the test environment prepared, it reports wall time for the
fresh correctness process, including imports, any remaining compilation,
fixture checks and process exit. It uses the default Julia compiler settings.

The test project includes a small PrecompileTools workload for supported
Metal installations. During ordinary package precompilation it exercises the
same fixture types and GPU call paths. The package cache holds compiled code.
The correctness process reads the fixture file again, builds its own tables
and checks newly computed GPU counts against the stored values. Changes to
the fixture file also invalidate the helper's cache.

The package manager entry point runs the same tests in Pkg's temporary test
environment:

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
```

To use the versions already resolved in the local test project, run
`julia --startup-file=no --project=test -e 'using Pkg; Pkg.test("PointCounting")'`.

The gate checks deterministic F3 fixtures against independently sourced
DeRham.jl counts and analytic projective counts. On Apple Silicon it requires a
functional Metal backend and reports the device used. It also runs CUDA cases
when CUDA is functional. A host without a functional GPU records a skipped GPU
case and still performs the fixture, provenance, and integer-width checks; a
skip is not a Metal correctness pass. The routine gate contains no CPU point
count oracle, random surface generation, large quartic-table build, or fixture
regeneration.

On Metal and CUDA the same gate checks cubic and quartic plans against the
stored counts and analytic fixtures, with additional scalar GPU comparisons.
It covers reused plans, method overrides, degree ranges and chunk boundaries.
The gate also checks the mixed batch API on Metal.

Run the opt-in large GPU width validation separately after the project is
instantiated:

```sh
julia --project=test test/extended.jl
```

That command counts analytic coordinate-plane fixtures at extension degrees
10 and 11 on each functional GPU backend. The tests compare against the
closed-form projective-plane counts recorded in
[`fixtures/point_counts.toml`](fixtures/point_counts.toml) through both the
scalar and prepared cubic plan calls.
