# Benchmark: degree-4 (nonzero-w^4) Zech path vs the generic
# Frobenius+GCD path. Correctness is covered by test/runtests.jl.

using PointCounting
using Oscar
using GaloisFields
using BenchmarkTools
using CUDA

isdefined(Main, :random_k3) || include("../test/utils.jl")

p = 3

# The generic path becomes very slow past q≈8 (seconds → minutes), so
# benchmark it only up to generic_max; the Zech path runs the full range.
generic_max = 8

println("=== zech_naive_point_count() (with w^4) ===")
for q in 1:9
    f = random_k3_with_w4(p)
    K = GF(p^q)
    t = PointCounting.generate_zech_table(q)
    PointCounting.zech_naive_point_count(f, K, t)   # warmup/compile
    print("q = $q: ")
    @btime CUDA.@sync PointCounting.zech_naive_point_count($f, $K, $t)
end
