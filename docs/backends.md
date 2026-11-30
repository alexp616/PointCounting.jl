# Backends and counting methods

PointCounting uses KernelAbstractions for portable kernels. CUDA remains the
default when `CUDA.functional()` is true; otherwise the package selects a
functional Metal backend, then KernelAbstractions' CPU backend. A caller can
select a backend explicitly:

Metal.jl is optional and remains a weak dependency. Add it to the active Julia
environment, then load both `PointCounting` and `Metal` to activate the
`PointCountingMetalExt` package extension through Julia's normal extension
loading. When Metal is absent, PointCounting continues to use its available
CUDA or CPU backend paths.

```julia
using PointCounting, Metal, KernelAbstractions, GaloisFields

backend = Metal.MetalBackend()
@assert KernelAbstractions.functional(backend)
tables = generate_tables(8; backend)
count = naive_point_count(f, GF(3^8), tables; backend)
```

Build reusable tables with the same backend used for counting. A
`PointCountTable` stores its backend, so calls using that table inherit the
selection unless `backend` is passed explicitly.

For repeated Metal calls using the generic selectors, build the exact fallback
tables once and pass the same `PointCountTable` each time:

```julia
tables = generate_tables(8; cubic=:generic, quartic=:generic, backend)
count = naive_point_count(f, GF(3^8), tables;
                          cubic=:generic, quartic=:generic)
```

On Metal, `generate_tables` retains the Zech or degree-four tables needed by
the exact generic fallback, so the reusable table avoids rebuilding them.
For repeated Metal calls through the cached entry point, pass a reusable
generic fallback table with `fallback_table`; Metal's exact fallback uses a
Zech table rather than a `ZeroTable`:

```julia
fallback_table = PointCounting.generate_zech_leader_table(8; backend)
count = PointCounting.cached_naive_point_count(f, GF(3^8); backend, fallback_table)
```
For a polynomial with a nonzero `w^4` term, use a `ZechCachedTable` or
`Deg4CachedTable` as the fallback table instead.

The cubic selector is `:ztrace` by default, `:zech` for the case-table Zech
algorithm, or `:generic` for the GF(3^n) polynomial reference. The quartic
selector is `:deg4table` for reusable tables and table-taking calls (limited to
extension degree 9 by its quadratic-size table), `:gcd` for the Zech
Frobenius/GCD method, or `:generic`. The no-table `naive_point_count(f, K)`
overload defaults to `:gcd` so a one-shot quartic count does not rebuild the
large degree-four table; pass `quartic=:deg4table` when that table method is
preferred.
For example, `generate_tables(8; cubic=:zech, quartic=:gcd, backend)` reuses a
single Zech table for both slots. The direct methods are
`ztrace_naive_point_count`, `zech_naive_point_count`,
`deg4table_naive_point_count`, and `zech_naive_point_count_deg4`.

Scalar CUDA calls use the CUDA kernels, including the Zech warp-level
reductions. Portable scalar calls use KernelAbstractions workgroups and
`@groupreduce`. Each group writes an `Int64` partial and the host combines
partials with checked addition. The portable and CUDA scalar kernels share
field arithmetic, polynomial evaluation, and root-counting helpers. The
routine correctness suite compares GPU counts against independently sourced
fixtures and analytic projective counts. On Apple Silicon it requires
functional Metal, and it also runs CUDA cases when
CUDA is functional. See [`test/README.md`](../test/README.md) for the gate and
opt-in large GPU checks. Per-coordinate and orbit weights are widened before
multiplication. Point-count entry points reject extension degrees
above 13 because the total projective-space count `Q³+Q²+Q+1` can exceed Int64
from degree 14 onward. Algorithm table limits are lower: the cached Zech cubic
and Frobenius/GCD methods require case tables limited to degree 11, while the
quadratic-size quartic table method is limited to degree 9. The trace cubic
method avoids the cached case tables and supports degrees through the Int64
counting limit, subject to its field and trace-table construction cost. Above
degree 9, `generate_tables` with its default `quartic=:deg4table` selector
leaves the quartic slot empty because that table is capped at degree 9. The
`:gcd` method builds Zech data through degree 11. The convenience
`naive_point_count(f, K)` overload selects tables after checking whether the
surface dispatches as cubic (including a coordinate swap) or quartic, so a
cubic call does not build an unused degree-four table. On Metal, a generic
quartic count without a supplied table uses the Zech Frobenius/GCD fallback
through degree 11. When `quartic=:generic` and `cubic=:ztrace`,
`generate_tables` and the convenience overload select the degree-four table
for quartic inputs through degree 9, then use the Zech GCD table at degrees
10 and 11. The other cubic selectors use the Zech GCD table for those
quartic counts. Closed-form plane counts are above `typemax(Int32)` at degree
10 and above `typemax(UInt32)` at degree 11. Both fit Int64.

The portability lead was checked against [KernelIntrinsics.jl's upstream
project metadata](https://github.com/epilliat/KernelIntrinsics.jl/blob/main/Project.toml)
and [KernelAbstractions' KernelInterface documentation](https://juliagpu.github.io/KernelAbstractions.jl/stable/kernelinterface/).
KernelIntrinsics 0.1.8 advertises CUDA, ROCm, and Metal support, but its current
compatibility entry is KernelAbstractions 0.9.38, while this package uses
KernelAbstractions 0.10.8. KernelInterface documents Metal subgroup support
and notes that `@kernel` code should use KernelAbstractions collectives such as
`@groupreduce`, which use subgroups internally when supported. The port
therefore uses `@groupreduce` for the portable kernel path and does not add an
incompatible KernelIntrinsics dependency.

The Metal compiler currently produces inconsistent results for the generic
GF(3^n) polynomial-root kernel. The generic and cached entry points therefore
use the exact Zech cubic, Zech Frobenius/GCD, or degree-four table methods on
Metal, depending on the input and selected table. The four named methods run
their KernelAbstractions kernels on Metal. The routine suite runs
actual Metal counts for the mixed selectors and convenience routes, comparing
them with stored DeRham-derived counts and analytic expectations. It does not
run a CPU point-count oracle. See
[`benchmarks/README.md`](../benchmarks/README.md) for the matched-input Metal
benchmark workflow and recorded results.

## Prepared Metal batches

Load `Metal` before setup. `prepare_point_count_batch` prepares the field,
method tables, and launch sizes for one extension degree or a consecutive
range. Reuse the setup for as many lists of surfaces as needed.

```julia
using PointCounting, Metal, Oscar

backend = Metal.MetalBackend()
_, (w, x, y, z) = polynomial_ring(GF(3), 4)
f = w^3*x + w*y^2*z + x^4 + y^4 + z^4
g = w^4 + 2*x^4 + y^4 + z^4 + w*x*y*z

exact = prepare_point_count_batch(8; backend, quartic=:none)
counts = batch_point_count([f, 2*f], 8, exact)

surfaces = [f, g, f]
range_setup = prepare_point_count_batch(1:3; backend)
by_degree = batch_point_counts(surfaces, 1:3, range_setup)
same_counts = batch_point_counts(surfaces, 3, range_setup)  # degrees 1, 2, and 3
```

`batch_point_count` returns a `Vector{Int64}` for exactly the specified degree.
It also accepts a characteristic-three Oscar field in place of the degree.
`batch_point_counts` returns a `Matrix{Int64}` with rows in surface order and
columns in degree order. The counts at each degree are independent. Both
functions preserve repeated surfaces and accept an empty vector or tuple.
Each surface must be a homogeneous polynomial of degree at most four in four
variables with coefficients that lift to F₃. The zero polynomial is accepted.
The setup must cover every requested degree and surface family.

Setup accepts `cubic=:ztrace`, `:zech`, or `:none` and
`quartic=:deg4table`, `:gcd`, or `:none`. With the default `:auto`, the
cubic path uses ztrace at degrees 8 and 10 based on the measured mixed batches.
Zech remains an override for degree-8 inputs similar to the seeded generic
shape, where it had higher measured throughput. At degree 11 the default uses
ztrace when the coefficient of `w^2` is identically zero after the usual
coordinate permutation and Zech otherwise. The degree-11 rule is based on
representative shapes and can be overridden at setup. At the other degrees
ztrace is the supported conservative choice. The automatic quartic path uses
the degree-four table through degree 9 and Frobenius/GCD at degrees 10 and 11.
At degrees 12 and 13 the automatic setup covers cubic surfaces. Zech and GCD
overrides are capped at degree 11, the degree-four table at degree 9, and
ztrace at degree 13. Use `quartic=:none` for cubic-only workloads or
`quartic=:gcd` to avoid building the quadratic-size table at supported
degrees. The quartic lookup payload alone is about 43 MB at degree 8 and
387 MB at degree 9.

The mixed `PointCountBatch` setup requires a functional Metal backend. The
mixed calls group surfaces by counting method at each degree and launch
workgroups with a surface dimension. Each chunk reduces partials on the device
and returns one count per surface. `chunk_size` defaults to 32 and caps the
number of surfaces in one launch, subject to a per-degree scratch memory
bound. Tables are shared across methods where possible and reused across calls. See
[`benchmarks/README.md`](../benchmarks/README.md#prepared-metal-batches) for the
matched workload, chunk sizes, and setup timing procedure.

Typed cubic and quartic plans use the same portable batch kernels on Metal
and CUDA. Each prepared degree stores squares, cubes, and fourth powers of
field elements. Both chart coordinates reuse the table across surfaces.
`batch_point_count` returns one `Int64` per surface at an exact degree.
`batch_point_counts` accepts a consecutive range or an integer `n` for
`1:n` and returns a matrix with a column per degree. Prepare a plan that
covers the requested degrees, then reuse it across blocks of raw or packed
surfaces. For quartic plans, automatic scalar selection uses GCD. On Metal,
automatic bulk selection uses the degree-four table through degree 9 and GCD
at degrees 10 and 11. CUDA uses GCD as its bulk default. The degree-four table
adds one-time setup and quadratic storage in the field size.
