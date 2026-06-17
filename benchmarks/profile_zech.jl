using PointCounting
using Oscar
using GaloisFields
using BenchmarkTools
using CUDA

isdefined(Main, :random_k3) || include("../test/utils.jl")

p = 3

println("=== zech_naive_point_count() (without w^4) ===")
for q in 7:11
    f = random_k3_no_w4(p)
    K = GF(p^q)
    t = PointCounting.generate_zech_table(q)
    PointCounting.zech_naive_point_count(f, K, t)   # warmup/compile
    print("q = $q: ")
    @btime CUDA.@sync PointCounting.zech_naive_point_count($f, $K, $t)
    # display(@benchmark CUDA.@sync PointCounting.zech_naive_point_count($f, $K, $t))
end
