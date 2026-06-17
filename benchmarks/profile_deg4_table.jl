# Benchmark: degree-4 (nonzero-w^4) 2-D-table path vs the existing
# Frobenius+GCD Zech deg-4 path. Correctness is covered by test/runtests.jl.
#
# Note: the 2-D table is built once per q (excluded from @btime). Its
# CPU build is O(3^{2n}); past q≈8 the build itself takes a while, so
# this sweep stops at q=8 (the method supports up to DEG4_TABLE_MAX_Q=9).

using PointCounting
using Oscar
using GaloisFields
using BenchmarkTools
using CUDA

isdefined(Main, :random_k3) || include("../test/utils.jl")

p = 3

println("=== deg4table vs zech-deg4 (with w^4) ===")
for q in 7:9
    f = random_k3_with_w4(p)
    K = GF(p^q)
    dt = PointCounting.generate_deg4_table(q)            # 2-D table (build excluded below)
    zt = PointCounting.generate_zech_table(q)            # for the Frobenius+GCD baseline
    PointCounting.deg4table_naive_point_count(f, K, dt)  # warmup/compile
    PointCounting.zech_naive_point_count(f, K, zt)       # warmup/compile
    print("q = $q  table: ")
    @btime CUDA.@sync PointCounting.deg4table_naive_point_count($f, $K, $dt)
    print("q = $q  frob+gcd: ")
    @btime CUDA.@sync PointCounting.zech_naive_point_count($f, $K, $zt)
end
