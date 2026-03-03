using Oscar
# using PointCounting
include("src/PointCounting.jl")
using .PointCounting
using BenchmarkTools



function main()
    p = 3
    q = 9

    R, (x, y, z, w) = polynomial_ring(GF(p), 4)

    println("Field elements: $(collect(GF(q)))")
    f = 2*x^4 + y^4 + z^4 + w^4 + x*y*z*w

    res1 = PointCounting.naive_point_count(f, GF(q))
    return 
end

main()