# Benchmark: generic Frobenius+GCD path (works for any degree).
# Correctness is covered by test/runtests.jl.

using PointCounting
using Oscar
using GaloisFields
using BenchmarkTools
using CUDA

isdefined(Main, :random_k3) || include("../test/utils.jl")

p = 3

# random_k3 includes w^4 terms (the nonzero-w^4, degree-4 case).
# The generic path is the slow baseline (q=8 ≈ 7.6 s); past that a single
# call takes minutes, so cap the sweep.
println("=== gpu_naive_point_count() ===")
for q in 1:7
    f = random_k3(p)
    K = GF(p^q)
    PointCounting.gpu_naive_point_count(f, K)   # warmup/compile
    print("q = $q: ")
    @btime CUDA.@sync PointCounting.gpu_naive_point_count($f, $K)
end
