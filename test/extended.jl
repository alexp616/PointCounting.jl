using PointCounting
using Oscar
using Test
using GaloisFields
using CUDA

include("utils.jl")

const FIXTURES = load_point_count_fixtures()
const FIXTURE_BY_ID = Dict(fixture["id"] => fixture for fixture in FIXTURES)
const LARGE_GPU_COUNT_RAN = Ref(false)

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
                    table = PointCounting.generate_zech_leader_table(
                        degree; backend=backend_info.backend)
                    count = PointCounting.ztrace_naive_point_count(
                        polynomial, K, table; backend=backend_info.backend)
                    @test count isa Int64
                    @test count == expected
                    if backend_info.label == "Metal"
                        setup = prepare_point_count_batch(
                            degree; backend=backend_info.backend, quartic=:none)
                        @test batch_point_count((polynomial, 2 * polynomial), K, setup) ==
                              Int64[expected, expected]
                    end
                end
            end
        end
    end
end
LARGE_GPU_COUNT_RAN[] && println("LARGE_GPU_STATUS=passed")
