using PointCounting
using Oscar
using Test

function count1()
    p = 2
    q = 2

    R, (x, y, z, w) = polynomial_ring(GF(p), 4)

    f = x^4 + y^4 + z^4 + w^4 + x*y*z*w

    res1 = PointCounting.naive_point_count(f, GF(q))
    res2 = PointCounting.naive_point_count(f)

    println(res1)
    # println(res2)

    @test res1 == res2
end


function run_tests()
    count1()
end

run_tests()