# PointCounting tests

Run the routine stored-fixture correctness gate with:

```sh
./test.sh
```

On first use, `test.sh` instantiates the ignored `test/Manifest.toml`; after
that setup, its timed correctness process is a fresh Julia process using the
default compiler settings. `test.sh` reports the fresh process wall time. The
equivalent package-manager entry point is:

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

The gate checks deterministic F3 fixtures against independently sourced
DeRham.jl counts and analytic projective counts. On Apple Silicon it requires a
functional Metal backend and reports the device used. It also runs CUDA cases
when CUDA is functional. A host without a functional GPU records a skipped GPU
case and still performs the fixture, provenance, and integer-width checks; a
skip is not a Metal correctness pass. The routine gate contains no CPU point
count oracle, random surface generation, large quartic-table build, or fixture
regeneration.

Run the opt-in large GPU width validation separately after the project is
instantiated:

```sh
julia --project=test test/extended.jl
```

That command counts analytic coordinate-plane fixtures at extension degrees
10 and 11 on each functional GPU backend. The tests compare against the
closed-form projective-plane counts recorded in
[`fixtures/point_counts.toml`](fixtures/point_counts.toml).
