# [Algorithms](@id algorithms)

## From projective points to roots

Let `n` be the extension degree and `Q = 3^n` the field size. Homogeneity gives
`f(λw, λx, λy, λz) = λ^d f(w, x, y, z)` for total degree `d`. Each projective
point has a unique representative with its last nonzero coordinate equal
to one. This partitions projective three-space into four disjoint charts.

| Chart | Coordinates | Work |
| --- | --- | --- |
| Dimension 3 | `(w, x, y, 1)` | For each `(x, y)`, count the roots of `f(w, x, y, 1)` in `w`. |
| Dimension 2 | `(w, x, 1, 0)` | For each `x`, count the roots of `f(w, x, 1, 0)` in `w`. |
| Dimension 1 | `(w, 1, 0, 0)` | Count the roots of one polynomial in `w`. |
| Dimension 0 | `(1, 0, 0, 0)` | Add one if the polynomial vanishes there. |

The last three charts count the points on the boundary `z = 0`. Adding all
four counts includes each projective point once. A fiber that vanishes
identically contributes `Q` choices of `w`. The total is at most
`Q^3 + Q^2 + Q + 1`, which fits in `Int64` up to extension degree 13.
The [scalar dispatch source](https://github.com/alexp616/PointCounting.jl/blob/main/src/KernelAbstractionsDispatch.jl)
shows the chart launches and boundary calculations.

In a degree-four homogeneous input, a term containing `w^4` must be a pure
power. Its coefficient is therefore constant across all the univariate
fibers. If it vanishes, the fibers have degree at most three. A permutation
of the projective coordinates is a bijection on the zero sets, so a scalar
or legacy mixed call can move any variable with a missing pure fourth power
into the first slot. Typed plans use the caller's order and know their
family before packing.

## Why field and orbit data can be shared

The Frobenius map `a ↦ a^3` is a field automorphism. Coefficients in the
prime field are fixed by it. If `w` is a root for `(x, y)`, then `w^3` is a
root for `(x^3, y^3)`. In the Zech methods, the kernel can count at one
representative of a Frobenius orbit and multiply by the orbit length.

In the largest chart the code first chooses a representative for the orbit
of `y`. If this orbit has size `s`, the `s`-fold Frobenius fixes `y` and
acts on `x`. The pair orbit length is `s` times the orbit length of `x`
under that residual action. On the dimension-two chart, only the `x`
coordinate needs representatives. These orbits depend on the field and
can be prepared once per degree.
[Kernel and orbit enumeration source](https://github.com/alexp616/PointCounting.jl/blob/main/src/KernelAbstractionsKernels.jl)

The same separation applies to polynomial evaluation. In the largest chart
the kernels substitute each representative's `y` into the sparse surface
once, keeping coefficients of powers of `w` and `x` for reuse. Bulk
preparation stores squares, cubes, and fourth powers for every field
element. The same linear-size power table serves both `x` and `y` and
every surface. A workgroup applies the exponents and coefficients of a
particular surface to those powers. The surface-specific coefficients
and partial reductions are computed per chunk.
[Batch preparation](https://github.com/alexp616/PointCounting.jl/blob/main/src/BatchPointCount.jl)
and [bulk kernels](https://github.com/alexp616/PointCounting.jl/blob/main/src/KernelAbstractionsBatch.jl).

## Cubic fibers

Zech arithmetic represents a nonzero element as `α^k` for a fixed
multiplicative generator `α`. Multiplication adds exponents modulo `Q-1`.
Addition factors out one summand and uses a prepared logarithm of
`1 + α^j`. A sentinel handles zero, and an even exponent identifies a
nonzero square. This arithmetic is shared by the two cubic methods.
[Zech arithmetic source](https://github.com/alexp616/PointCounting.jl/blob/main/src/ZechArithmetic.jl)

For a cubic, divide by its leading coefficient and write it as
`w^3 + a*w^2 + b*w + c`. When `a` is nonzero, a translation and a scaling
transform it to `v^3 + v^2 + t`. When `a` vanishes, the polynomial is
already of the form `w^3 + b*w + c`. If both `b` and `c` are nonzero, a
scaling transforms it to `v^3 + λ*v + 1`. The changes of variable are
bijections on the field. Cubes are bijective in characteristic three,
and lower-degree fibers can be counted directly.

- `:zech` caches root counts indexed by `t` and `λ` for the two normalized
  families. For each possible root `v`, a table builder computes the
  corresponding parameter and increments its count. The field and case
  tables are reused across surfaces.
  [Zech cubic source](https://github.com/alexp616/PointCounting.jl/blob/main/src/GPUCountingZech.jl)
- `:ztrace` uses square tests and a trace predicate in place of the cubic
  case tables. For example, in `w^3 + b*w + c` with `-b = s^2 ≠ 0`,
  substituting `w = s*u` gives `u^3 - u = -c/s^3`. The map
  `u ↦ u^3 - u` has kernel `F₃` and image equal to the trace-zero subspace.
  The trace telescopes to zero on its image, and both the image and that
  subspace have size `Q/3`. The reduced equation has three roots when its
  right-hand side has trace zero and zero roots otherwise. The implementation
  looks up the absolute trace-zero predicate in a one-bit-per-element
  table. This keeps setup compact and removes the cubic case-table degree
  limit. [Trace cubic source](https://github.com/alexp616/PointCounting.jl/blob/main/src/GPUCountingZechTrace.jl)

## Quartic fibers

All elements of the counting field are roots of `w^Q - w`, and each occurs
once. For a nonzero fiber `g`, the degree of `gcd(g, w^Q - w)` therefore gives
its number of distinct field roots, even when `g` has repeated factors.
The `:gcd` method makes the fiber monic, computes `w^Q` modulo `g` with `n`
repeated cubings, and then computes the GCD. Reduction keeps intermediate
polynomials small. Scalar `:gcd` uses cached Zech data. Prepared bulk GCD
can operate with field and leader data without using the cubic case
lookups. [Zech polynomial source](https://github.com/alexp616/PointCounting.jl/blob/main/src/ZechPoly.jl)

The `:deg4table` method divides by the leading coefficient and translates
`w` to cancel the cubic term. In characteristic three, four is one, so for
`w^4 + a*w^3 + b*w^2 + c*w + d` the substitution `w = v - a` cancels it.
If the new linear coefficient `ℓ` is nonzero, scale `v = μ*u` with
`μ^3 = ℓ` and divide by `μ^4`. The resulting form is
`u^4 + p*u^2 + u + r`, and `(p, r)` indexes a prepared lookup. For each
`(u, p)`, the builder increments the entry for the unique `r` that makes
`u` a root. A zero linear coefficient uses Frobenius/GCD. The lookup takes
`Q^2` bytes, about 387 MB at degree 9, before field data or per-launch
storage. [Quartic lookup source](https://github.com/alexp616/PointCounting.jl/blob/main/src/GPUCountingZechDeg4Table.jl)

## Preparation and backend trade-offs

A standalone scalar call builds the data needed by the selected family.
A scalar table can be reused for the same degree, and a typed plan
prepares both the scalar and bulk methods for each requested degree.
Compatible methods share field and leader data. Picking the degree-four
lookup for either method adds its quadratic setup, even if later calls
only use the other method. The lookup can amortize that setup across
many fibers and surfaces, while `:gcd` avoids the lookup and computes
root counts per fiber.

Scalar CUDA routes include CUDA-specific kernels with warp reductions.
Portable Metal and CPU paths use KernelAbstractions workgroups and
combine partial counts on the host. Typed bulk kernels on Metal and CUDA
add a surface dimension to the launch and reduce partials on the device
before copying one count per surface. Increasing the number of surfaces
per launch can amortize launch overhead while increasing scratch use.
The [API reference](@ref api) gives the current automatic policies and
available overrides. The [benchmark guide](https://github.com/alexp616/PointCounting.jl/blob/main/benchmarks/README.md)
describes matched workloads and how to measure setup and counting times.
