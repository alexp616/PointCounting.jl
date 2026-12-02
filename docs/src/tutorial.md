# [Tutorial](@id tutorial)

## [Install and count your first surface](@id first-count)

In a Julia environment, install PointCounting from its repository. Add Oscar
to construct finite fields and polynomials, and KernelAbstractions to choose
a backend explicitly.

```julia
using Pkg
Pkg.add(url="https://github.com/jjgarzella/PointCounting.jl.git")
Pkg.add(["Oscar", "KernelAbstractions"])
```

From a local checkout, use `Pkg.develop(path="/path/to/PointCounting.jl")` in
place of the first `Pkg.add`.

A projective point is a nonzero tuple `(w, x, y, z)` considered up to
multiplying all four coordinates by the same nonzero field element. Julia's
`GF(3^n)` constructs the field of size `3^n`, called the field of extension
degree `n`. To count points on one surface over a bigger field, keep the
polynomial fixed and change the counting field.

Create an Oscar polynomial ring in four variables in the order `(w, x, y, z)`.
Write a homogeneous polynomial of total degree at most four. Every nonzero
term must have the same total degree, and its coefficient must be in or lift
to the prime field `GF(3)`.

The Oscar reference count runs on the CPU. With no field argument it counts
over the coefficient field, so the first result is the count over `GF(3)`.

```@example first_count
using PointCounting
using Oscar: GF, polynomial_ring

_, (w, x, y, z) = polynomial_ring(GF(3), ["w", "x", "y", "z"])
f = w^3*x - w*x^3        # cubic in w
g = w^4 - x^4            # quartic in w

oscar_naive_point_count(f)  # 40
```

## Cubic and quartic counting

Both `f` and `g` above are homogeneous quartics because every term has total
degree four. PointCounting chooses between its cubic and quartic methods by
the degree in the **counting variable**. For example, on the affine chart
`z = 1`, fixing `x` and `y` leaves a polynomial in `w`. A nonzero `w^4`
coefficient makes it quartic in `w`. With total degree at most four, every
term involving `w` and another variable has power at most three in `w`,
which the cubic method can handle.

The automatic scalar call `naive_point_count(f, K)` checks the four pure
fourth-power coefficients and puts a variable without a fourth power first
when it can. For `g = w^4 - x^4`, it can choose `y` and use the cubic method.
For `w^4 + x^4 + y^4 + z^4`, every coordinate has a pure fourth power, so
the scalar call uses a quartic method. Such a polynomial can also contain
mixed terms.

## Choose a backend

With `backend` omitted, the scalar entry points and typed plan constructors
try functional CUDA first, then functional Metal if the package extension is
loaded, then the KernelAbstractions CPU backend. These defaults and the
automatic method selectors encode the library's current policy. Preparation
cost and throughput depend on the device, extension degree, and workload.

### Metal on Apple Silicon

Run `Pkg.add("Metal")` in your environment and import it alongside
PointCounting to load the optional extension. If Metal is functional and CUDA
is unavailable, the call with no `backend` uses Metal.

```julia
using PointCounting
using Oscar: GF, polynomial_ring
import Metal
import KernelAbstractions

_, (w, x, y, z) = polynomial_ring(GF(3), ["w", "x", "y", "z"])
f = w^3*x - w*x^3
backend = Metal.MetalBackend()
@assert KernelAbstractions.functional(backend)
@assert naive_point_count(f, GF(9)) == 334          # automatic
@assert naive_point_count(f, GF(9); backend) == 334 # explicit Metal
```

### CUDA on an NVIDIA host

Install CUDA.jl in the environment with `Pkg.add("CUDA")` so you can import it
directly. A functional CUDA setup also needs a supported NVIDIA device and
driver. CUDA is the first choice for the automatic call.

```julia
using PointCounting
using Oscar: GF, polynomial_ring
import CUDA

_, (w, x, y, z) = polynomial_ring(GF(3), ["w", "x", "y", "z"])
f = w^3*x - w*x^3
@assert CUDA.functional()
backend = CUDA.CUDABackend()
@assert naive_point_count(f, GF(9)) == 334          # automatic CUDA
@assert naive_point_count(f, GF(9); backend) == 334 # explicit CUDA
```

The prepared examples were exercised on a Metal device. CUDA launch argument
conversion and CUDA-targeted Julia IR inference have been checked for both
families. Those checks leave CUDA device execution and PTX generation
unverified.

### CPU

Use `CPU()` explicitly to count on the host even when a GPU is available.
Prepared scalar calls can also use CPU plans. Both typed batch functions
require functional Metal or CUDA, and the legacy mixed batch requires
functional Metal.

```@example cpu
using PointCounting
using Oscar: GF, polynomial_ring
using KernelAbstractions: CPU

_, (w, x, y, z) = polynomial_ring(GF(3), ["w", "x", "y", "z"])
f = w^3*x - w*x^3
cpu = CPU()
@assert naive_point_count(f, GF(9); backend=cpu) == 334
@assert naive_point_count(w^4 + x^4 + y^4 + z^4, GF(3); backend=cpu) == 16

cpu_plan = prepare_cubic_plan(1:2; backend=cpu)
cpu_surfaces = [f, x^4]
[naive_point_count(h, n, cpu_plan) for h in cpu_surfaces, n in 1:2]
```

The comprehension makes a matrix with one row per surface and one column
per degree. For a small CPU reference calculation, the same approach works
with `oscar_naive_point_count(h, GF(3^n))`. See the
[API backend and method limits](@ref scalar-methods) before running larger
degrees.

## Count with prepared plans

Run each example on its own after installation. The snippets load Metal on
macOS when it is installed and let PointCounting choose the backend. Batch
examples require a functional Metal or CUDA backend. In
`prepare_cubic_plan(2)`, the integer is an exact degree. A range such as
`1:3` prepares every degree in the range.

### 1. One surface at an exact extension degree

Pass an integer to the prepared scalar call. Each result is one projective
count over the field of size `3^n`. A field such as `GF(9)` can also stand for
degree `2`.

```julia
using PointCounting
using Oscar: GF, polynomial_ring
if Sys.isapple() && Base.find_package("Metal") !== nothing
    import Metal
end

_, (w, x, y, z) = polynomial_ring(GF(3), ["w", "x", "y", "z"])
f = w^3*x - w*x^3
g = w^4 - x^4
cubic_plan = prepare_cubic_plan(2)
quartic_plan = prepare_quartic_plan(2)

@assert naive_point_count(f, 2, cubic_plan) == 334
@assert naive_point_count(g, 2, quartic_plan) == 334
```

### Before batching

Prepared batch calls use the first variable in the supplied coordinate order.
With `(w, x, y, z)`, put surfaces with a zero `w^4` coefficient in a cubic
batch and surfaces with a nonzero `w^4` coefficient in a quartic batch. Make
a separate plan and call for each batch. To use a different counting variable,
put it first before batching.

### 2. One surface across consecutive degrees

Pass `[f]` to [`batch_point_counts`](@ref) to count one surface over a range
in a single call. The range method packs the surface once and returns one
row with a column for each degree. Use `vec` to get the counts as a vector.
This call requires Metal or CUDA. On CPU, call `naive_point_count` once per
degree using a plan that covers the range.

```julia
using PointCounting
using Oscar: GF, polynomial_ring
if Sys.isapple() && Base.find_package("Metal") !== nothing
    import Metal
end

_, (w, x, y, z) = polynomial_ring(GF(3), ["w", "x", "y", "z"])
f = w^3*x - w*x^3
degrees = 1:3
plan = prepare_cubic_plan(degrees)

counts = vec(batch_point_counts([f], degrees, plan))
@assert counts == [40, 334, 2944]
```

### 3. A batch at an exact extension degree

[`batch_point_count`](@ref) returns a `Vector{Int64}`. Position `i` contains
the count of surface `i`. Here `x^4` and `w^4` each define a projective plane
with 91 points over `GF(9)`.

```julia
using PointCounting
using Oscar: GF, polynomial_ring
if Sys.isapple() && Base.find_package("Metal") !== nothing
    import Metal
end

_, (w, x, y, z) = polynomial_ring(GF(3), ["w", "x", "y", "z"])
cubics = [w^3*x - w*x^3, x^4]
quartics = [w^4 - x^4, w^4]
cubic_plan = prepare_cubic_plan(2)
quartic_plan = prepare_quartic_plan(2)

@assert batch_point_count(cubics, 2, cubic_plan) == [334, 91]
@assert batch_point_count(quartics, 2, quartic_plan) == [334, 91]
```

### 4. A batch across consecutive degrees

[`batch_point_counts`](@ref) returns a `Matrix{Int64}`. Rows follow the
surface order and columns follow the requested degree order. An integer
argument `n` to this plural function means degrees `1:n`.

```julia
using PointCounting
using Oscar: GF, polynomial_ring
if Sys.isapple() && Base.find_package("Metal") !== nothing
    import Metal
end

_, (w, x, y, z) = polynomial_ring(GF(3), ["w", "x", "y", "z"])
cubics = [w^3*x - w*x^3, x^4]
quartics = [w^4 - x^4, w^4]
cubic_plan = prepare_cubic_plan(2:3)
quartic_plan = prepare_quartic_plan(1:3)

cubic_counts = batch_point_counts(cubics, 2:3, cubic_plan)
quartic_counts = batch_point_counts(quartics, 3, quartic_plan)
@assert cubic_counts == [334 2944; 91 757]
@assert quartic_counts == [22 334 1486; 13 91 757]
@assert quartic_counts == batch_point_counts(quartics, 1:3, quartic_plan)
```

## Mixed inputs and repeated work

For mixed inputs, keep the original row indices when you split the surfaces.
Use those indices to put the counts back in input order, including repeated
surfaces.

```julia
using PointCounting
using Oscar: GF, coeff, polynomial_ring
if Sys.isapple() && Base.find_package("Metal") !== nothing
    import Metal
end

_, (w, x, y, z) = polynomial_ring(GF(3), ["w", "x", "y", "z"])
f = w^3*x - w*x^3
g = w^4 - x^4
surfaces = [g, f, x^4, g]
cubic_plan = prepare_cubic_plan(1:3)
quartic_plan = prepare_quartic_plan(1:3)

has_w4 = [!iszero(coeff(h, [4, 0, 0, 0])) for h in surfaces]
cubic_rows = findall(!, has_w4)
quartic_rows = findall(identity, has_w4)
counts = Matrix{Int64}(undef, length(surfaces), 3)
counts[cubic_rows, :] = batch_point_counts(surfaces[cubic_rows], 3, cubic_plan)
counts[quartic_rows, :] = batch_point_counts(surfaces[quartic_rows], 3, quartic_plan)
@assert counts == [22 334 1486; 40 334 2944; 13 91 757; 22 334 1486]
```

To count the same block in separate calls, pack it once with
[`pack_point_count_surfaces`](@ref). A raw vector or tuple is already
packed once within each `batch_point_counts` call, even for several degrees.
Reuse plans across blocks on the same backend and CUDA device.

```julia
using PointCounting
using Oscar: GF, polynomial_ring
if Sys.isapple() && Base.find_package("Metal") !== nothing
    import Metal
end

_, (w, x, y, z) = polynomial_ring(GF(3), ["w", "x", "y", "z"])
quartics = [w^4 - x^4, w^4]
quartic_plan = prepare_quartic_plan(1:3)

packed = pack_point_count_surfaces(quartics, quartic_plan)
@assert batch_point_count(packed, 2, quartic_plan) == [334, 91]
@assert batch_point_counts(packed, 3, quartic_plan) == [22 334 1486; 13 91 757]
```

### Stream quartic blocks on CUDA

When the input or output is too large for memory, pass an iterator of
`(surface_id, polynomial)` pairs. Use IDs without tabs or newlines.
`block_size` limits host input and output held at once. The separate
`chunk_size` batch keyword limits the number of surfaces per device launch.
The output has an ID column followed by counts for degrees `1:n`.

```julia
using PointCounting
using Oscar: GF, polynomial_ring
import CUDA

function write_quartic_counts(io, records, n; block_size, backend=CUDA.CUDABackend())
    plan = prepare_quartic_plan(1:n; backend)
    for block in Iterators.partition(records, block_size)
        counts = batch_point_counts([h for (_, h) in block], n, plan)
        for (row, (id, _)) in enumerate(block)
            println(io, id, '\t', join(view(counts, row, :), '\t'))
        end
        flush(io)
    end
end

@assert CUDA.functional()
_, (w, x, y, z) = polynomial_ring(GF(3), ["w", "x", "y", "z"])
g = w^4 - x^4
open("quartic_counts.tsv", "w") do io
    records = (("surface-$id", h) for (id, h) in ((17, g), (4, w^4), (29, g)))
    write_quartic_counts(io, records, 2; block_size=2)
end
```

See the [API reference](@ref api) for options and the
[algorithm guide](@ref algorithms) for the cost of each preparation.
