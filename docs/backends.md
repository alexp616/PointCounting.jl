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

CUDA calls continue to use the existing CUDA kernels, including the Zech
warp-level reduction paths. Other backends use KernelAbstractions workgroups
and `@groupreduce`; each group writes an `Int64` partial and the host combines
partials with checked addition. The launch, enumeration, and reduction kernels
remain backend-specific, while field arithmetic, polynomial evaluation, and
root-counting helpers are shared. The routine correctness suite compares
actual GPU counts against checked-in independently sourced fixtures and
analytic projective counts; it does not compute a CPU point-count oracle. On
Apple Silicon it requires functional Metal, and it also runs CUDA cases when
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
