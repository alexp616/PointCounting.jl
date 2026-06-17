# Benchmark: table-free trace cubic path (w^4 = 0). No case tables —
# only the Zech field table + Frobenius leaders. Correctness is covered
# by test/runtests.jl.

using PointCounting
using Oscar
using GaloisFields
using BenchmarkTools
using CUDA

isdefined(Main, :random_k3) || include("../test/utils.jl")

p = 3

println("=== ztrace_naive_point_count() (table-free, without w^4) ===")
for q in 7:11
    f = random_k3_no_w4(p)
    K = GF(p^q)
    t = PointCounting.generate_zech_leader_table(q)
    PointCounting.ztrace_naive_point_count(f, K, t)   # warmup/compile
    print("q = $q: ")
    # display(@benchmark CUDA.@sync PointCounting.ztrace_naive_point_count($f, $K, $t))
    @btime CUDA.@sync PointCounting.ztrace_naive_point_count($f, $K, $t)
end
