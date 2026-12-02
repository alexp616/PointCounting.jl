# [API reference](@id api)

```@meta
CurrentModule = PointCounting
```

All PointCounting exports are documented on this page. For the optimized
counts, supply an Oscar polynomial in four ordered variables `(w, x, y, z)`.
Use homogeneous inputs of total degree at most four with coefficients in or
lifting to the prime field of characteristic three. Write `GF(3^n)` for an
Oscar counting field of extension degree `n`. The count is taken in
projective three-space over that field.

## Scalar counts and reusable tables

```@docs
naive_point_count
oscar_naive_point_count
generate_tables
PointCountTable
```

Without a typed plan, `naive_point_count` can permute coordinates to find a
variable whose pure fourth power is absent. The call then uses the cubic
selector. If all four pure powers are present, it uses the quartic selector.
With a typed plan, the first variable always controls family validation.

### [Scalar method and backend limits](@id scalar-methods)

| Fiber | Selector | Extension degrees | Behavior |
| --- | --- | --- | --- |
| Cubic | `:ztrace` | 1–13 | Default cubic method. Zech arithmetic and a compact trace table. |
| Cubic | `:zech` | 1–11 | Zech arithmetic and cached cubic cases. |
| Quartic | `:gcd` | 1–11 | Default quartic method for the call without a table. Zech Frobenius/GCD. |
| Quartic | `:deg4table` | 1–9 | Default quartic method for `generate_tables(n)` and table-taking counts. Quadratic-size lookup. |
| Both | `:generic` | CPU and CUDA 1–13. Metal cubic 1–13 and quartic 1–11. | Polynomial-basis root counting on CPU and CUDA. Metal selects a Zech-based method as described below. |

The optimized entry points enforce an extension degree of 1–13 so that the
total number of projective points fits in `Int64`. The table limits in the
list are additional constraints, and time and memory costs can be large
before those limits. The [Oscar reference](@ref oscar_naive_point_count)
implements direct enumeration for small fields.

For `:generic` on Metal, give `generate_tables` and the table-taking scalar
call matching selectors. Metal dispatches by the table type. Cubic fallback
uses `:ztrace` when the other selector is `:deg4table` or the degree is above
11, and uses `:zech` otherwise. In eager `generate_tables`, explicitly
requesting `quartic=:gcd` alongside `cubic=:generic` builds the shared Zech
case table, which requires degree at most 11. The Metal quartic fallback
selects `:deg4table` through degree 9 when `cubic=:ztrace`, and `:gcd` at other
supported degrees or with other cubic selectors.

The standalone calls and builders use functional CUDA, then functional
Metal if its extension is loaded, then CPU. Table-taking calls inherit the
table's backend. Build the tables on the backend where they will be used,
and pass matching selectors explicitly when overriding the defaults.

```julia
tables = generate_tables(2; cubic=:zech, quartic=:gcd, backend)
count = naive_point_count(f, GF(9), tables; cubic=:zech, quartic=:gcd)
```

## Typed plans and packing

```@docs
prepare_cubic_plan
prepare_quartic_plan
CubicPointCountPlan
QuarticPointCountPlan
pack_point_count_surfaces
PackedPointCountSurfaces
```

Use the preparation functions to construct plans. An integer prepares exactly
that degree. A range must have integer endpoints, step one, and at least one
element. Both selected methods must support all requested degrees. A plan
belongs to its backend and, in CUDA, to the device active at preparation.
Scalar calls support CPU, Metal and CUDA. Typed batch calls require
functional Metal or CUDA.

| Plan | Accepted `scalar` or `bulk` override | `scalar=:auto` | `bulk=:auto` |
| --- | --- | --- | --- |
| Cubic | `:ztrace` (1–13), `:zech` (1–11) | `:ztrace` | `:ztrace` |
| Quartic | `:gcd` (1–11), `:deg4table` (1–9) | `:gcd` | Metal uses `:deg4table` at 1–9 and `:gcd` at 10–11. CUDA uses `:gcd`. |

`PackedPointCountSurfaces(surfaces, plan)` provides the same packing operation
as `pack_point_count_surfaces(surfaces, plan)`. Reuse a packed block with any
plan of the same family and treat its storage as read-only. Cubic plans
require an absent `w^4` term and accept the zero polynomial. Quartic plans
require a nonzero `w^4` term in the supplied coordinates. A mixed input needs
separate plans or the Metal mixed API below.

## Exact degree and range batches

```@docs
batch_point_count
batch_point_counts
```

Both functions accept a vector or tuple. Typed plans also take a
[packed block](@ref PackedPointCountSurfaces). A legacy mixed setup takes raw
polynomials, groups them by counting method, and preserves their original row
order. Empty batches and repeated surfaces are supported. With an empty
input, the exact-degree result is an empty `Vector{Int64}` and the range
result is a `Matrix{Int64}` with zero rows and one column per requested degree.

`batch_point_count` takes an exact integer degree or an Oscar
characteristic-three field. `batch_point_counts` takes a nonempty consecutive
increasing integer range or the shorthand `n` for `1:n`. The setup or plan
must cover all requested degrees. The optional `backend` must match the
prepared backend. Positive `chunk_size` defaults to 32 and caps the launch
size. The implementation may lower it to fit device scratch or launch limits.

## Legacy mixed batching on Metal

```@docs
prepare_point_count_batch
PointCountBatch
```

Load Metal before calling [`prepare_point_count_batch`](@ref).
It requires functional Metal and defaults to that backend even on a machine
where the standalone default would choose CUDA. The same setup can handle
both families. It may move a coordinate with an absent pure fourth power
into the first slot to use a cubic method.

- `cubic=:auto` uses `:ztrace` except at degree 11. There it uses `:ztrace`
  when the `w^2` coefficient is identically zero after any coordinate swap
  and `:zech` otherwise. Overrides are `:ztrace` at 1–13, `:zech` at 1–11,
  and `:none` to disable cubic surfaces.
- `quartic=:auto` uses `:deg4table` at 1–9, `:gcd` at 10–11, and disables
  quartic surfaces at 12–13. Overrides are `:deg4table` at 1–9, `:gcd` at
  1–11, and `:none` to disable quartic surfaces.

```julia
mixed = prepare_point_count_batch(1:2; backend)
counts = batch_point_counts([f, g, f], 2, mixed) # 3 rows, 2 degrees
```

## Qualified reference and method entry points

The names below are available with the `PointCounting.` prefix. Use the
exported functions above for family selection and reusable plans.

| Qualified name | Related selector or path | Optional prepared input |
| --- | --- | --- |
| `ztrace_naive_point_count` | Cubic `:ztrace` | `ZechLeaderTable` from `generate_zech_leader_table(n; backend)` |
| `zech_naive_point_count` | Cubic `:zech` | `ZechCachedTable` from `generate_zech_table(n; backend)` |
| `zech_naive_point_count_deg4` | Quartic `:gcd` | `ZechCachedTable` from `generate_zech_table(n; backend)` |
| `deg4table_naive_point_count` | Quartic `:deg4table` | `Deg4CachedTable` from `generate_deg4_table(n; backend)` |
| `gpu_naive_point_count` | Generic scalar reference | `table` keyword for the Metal fallback |
| `cached_naive_point_count` | Legacy cached cubic reference on CPU and CUDA | `ZeroTable` from `generate_table(n; backend)`, or `ZeroTables` from `generate_tables(; backend)` |

All six accept `(f, K; backend)` or `(f; backend)` with the latter using
`base_ring(f)`. The first four also accept `(f, K, table; backend)` using a
table of the corresponding type and degree. These methods expect the family
to be appropriate in the supplied coordinates. The cached reference on Metal
uses the exact Zech fallback and can reuse a `fallback_table`. Use a
`ZechLeaderTable` or `ZechCachedTable` for cubic input and a `ZechCachedTable`
or `Deg4CachedTable` for quartic input. See the
[scalar dispatch source](https://github.com/alexp616/PointCounting.jl/blob/main/src/KernelAbstractionsDispatch.jl).
