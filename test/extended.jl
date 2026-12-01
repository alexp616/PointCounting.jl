using PointCounting
using Oscar
using Test
using GaloisFields
using CUDA

include("utils.jl")

const FIXTURES = load_point_count_fixtures()
const FIXTURE_BY_ID = Dict(fixture["id"] => fixture for fixture in FIXTURES)
const LARGE_GPU_COUNT_RAN = Ref(false)

println("JULIA_VERSION=$(VERSION)")
println("ACTIVE_PROJECT=$(realpath(Base.active_project()))")
println("POINTCOUNTING_SOURCE=$(realpath(pathof(PointCounting)))")
const LARGE_SUITE_STARTED_NS = time_ns()
@testset "PointCounting opt-in large GPU validation" begin
    inventory = point_counting_backend_inventory()
    println("CUDA_STATUS=$(inventory.cuda_status)")
    println("METAL_STATUS=$(inventory.metal_status)")

    if isempty(inventory.backends)
        println("LARGE_GPU_STATUS=skipped (no functional CUDA or Metal backend)")
        @test_skip false
    else
        LARGE_GPU_COUNT_RAN[] = true
        for degree in (10, 11)
            fixture = FIXTURE_BY_ID["analytic-plane-x4-q$degree"]
            polynomial = fixture_polynomial(fixture)
            K = field_for_fixture(fixture)
            expected = Int64(fixture["expected_count"])

            for backend_info in inventory.backends
                println("LARGE_GPU_BACKEND=$(backend_info.label) " *
                        "device=$(backend_info.device) q=$degree")
                @testset "$(backend_info.label) q=$degree" begin
                    plan = prepare_cubic_plan(degree; backend=backend_info.backend)
                    count = naive_point_count(polynomial, K, plan)
                    @test count isa Int64
                    @test count == expected
                    @test batch_point_count((polynomial, 2 * polynomial), K, plan) ==
                          Int64[expected, expected]
                end
            end
        end
    end
end
LARGE_GPU_COUNT_RAN[] && println("LARGE_GPU_STATUS=passed")
println("TEST_SUITE_SECONDS=$(round((time_ns() - LARGE_SUITE_STARTED_NS) / 1e9; digits=3))")
