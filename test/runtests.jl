const TEST_FILE_SETUP_STARTED_NS = time_ns()
const GPU_COUNT_RAN = Ref(false)

using PointCounting
using Oscar
using Test
using GaloisFields
using CUDA

include("utils.jl")
include("batch.jl")
include("plans.jl")

const FIXTURES = load_point_count_fixtures()
const FIXTURE_BY_ID = Dict(fixture["id"] => fixture for fixture in FIXTURES)
const EXPECTED_TEST_ROOT = realpath(joinpath(@__DIR__, ".."))
const ACTIVE_TEST_PROJECT = realpath(Base.active_project())
const POINTCOUNTING_SOURCE = realpath(pathof(PointCounting))
const FAST_GATE_PRECOMPILE_SOURCE = realpath(pathof(PointCountingFastGatePrecompile))
const JULIA_IMAGE_POINTER = Base.JLOptions().image_file
const JULIA_IMAGE_FILE = JULIA_IMAGE_POINTER == C_NULL ? "none" :
                         unsafe_string(JULIA_IMAGE_POINTER)
const KAIMON_CITY_SYSIMAGE = get(ENV, "KAIMON_CITY_SYSIMAGE", "unset")
const POINTCOUNTING_METAL_EXTENSION = Base.get_extension(
    PointCounting, :PointCountingMetalExt)
const POINTCOUNTING_METAL_EXTENSION_SOURCE =
    POINTCOUNTING_METAL_EXTENSION === nothing ? "none" :
    realpath(pathof(POINTCOUNTING_METAL_EXTENSION))

@assert dirname(dirname(POINTCOUNTING_SOURCE)) == EXPECTED_TEST_ROOT
@assert FAST_GATE_PRECOMPILE_SOURCE == realpath(joinpath(
    @__DIR__, "PointCountingFastGatePrecompile", "src", "PointCountingFastGatePrecompile.jl"))
println("JULIA_VERSION=$(VERSION)")
println("ACTIVE_PROJECT=$ACTIVE_TEST_PROJECT")
println("POINTCOUNTING_SOURCE=$POINTCOUNTING_SOURCE")
println("FAST_GATE_PRECOMPILE_SOURCE=$FAST_GATE_PRECOMPILE_SOURCE")
println("JULIA_IMAGE_FILE=$JULIA_IMAGE_FILE")
println("KAIMON_CITY_SYSIMAGE=$KAIMON_CITY_SYSIMAGE")
println("JULIA_COMPILE_MODE=$(Base.JLOptions().compile_enabled)")
println("JULIA_OPT_LEVEL=$(Base.JLOptions().opt_level)")
println("KERNELABSTRACTIONS_VERSION=$(Base.pkgversion(PointCounting.KernelAbstractions))")
println("METAL_VERSION=$(TEST_ON_APPLE_SILICON ? Base.pkgversion(Metal) : "unavailable")")
println("METAL_SOURCE=$(TEST_ON_APPLE_SILICON ? realpath(pathof(Metal)) : "unavailable")")
println("METAL_EXTENSION_SOURCE=$POINTCOUNTING_METAL_EXTENSION_SOURCE")
println("TEST_FIXTURE_SETUP_SECONDS=$(round((time_ns() - TEST_FILE_SETUP_STARTED_NS) / 1e9; digits=3))")
flush(stdout)

const TEST_SUITE_STARTED_NS = time_ns()
println("TEST_SUITE_START")
flush(stdout)
@testset "PointCounting fast correctness" begin
    @testset "stored fixture provenance and analytic widths" begin
        if TEST_ON_APPLE_SILICON
            @test POINTCOUNTING_METAL_EXTENSION !== nothing
            @test POINTCOUNTING_METAL_EXTENSION_SOURCE ==
                  realpath(joinpath(EXPECTED_TEST_ROOT, "ext", "PointCountingMetalExt.jl"))
        end
        @test length(FIXTURES) == 7

        cubic = FIXTURE_BY_ID["derham-cubic-row17-q2"]
        quartic = FIXTURE_BY_ID["derham-quartic-row3-q2"]
        @test cubic["source_commit"] == "e94e0994daf4b63bd371ffade20df2a6cdc6900a"
        @test cubic["source_row"] == 17
        @test quartic["source_row"] == 3
        @test cubic["independent_validation_status"] == "copied from the historical DeRham.jl result corpus"
        @test quartic["independent_validation_status"] == "copied from the historical DeRham.jl result corpus"

        for fixture in FIXTURES
            @test fixture["expected_count"] isa Int64
            @test all(sum(term[2:5]) == 4 for term in fixture["terms"])
        end

        for (degree, expected_id) in ((10, "analytic-plane-x4-q10"),
                                      (11, "analytic-plane-x4-q11"))
            fixture = FIXTURE_BY_ID[expected_id]
            q = Int64(3)^degree
            expected = Int64(fixture["expected_count"])
            @test expected == q^2 + q + 1
            @test expected <= typemax(Int64)
            if degree == 10
                @test expected > typemax(Int32)
            else
                @test expected > typemax(UInt32)
            end
        end
    end

    @testset "stored GPU counts, selector pairs, and dispatch" begin
        inventory_started = begin_test_phase("backend_inventory")
        inventory = point_counting_backend_inventory()
        end_test_phase("backend_inventory", inventory_started)
        println("CUDA_STATUS=$(inventory.cuda_status)")
        println("METAL_STATUS=$(inventory.metal_status)")
        flush(stdout)

        if isempty(inventory.backends)
            println("GPU_COUNT_STATUS=skipped (no functional CUDA or Metal backend)")
            @test_skip false
        else
            GPU_COUNT_RAN[] = true
            cubic_fixture = FIXTURE_BY_ID["derham-cubic-row17-q2"]
            quartic_fixture = FIXTURE_BY_ID["derham-quartic-row3-q2"]
            plane_x4_fixture = FIXTURE_BY_ID["analytic-plane-x4-q2"]
            plane_w4_fixture = FIXTURE_BY_ID["analytic-plane-w4-q2"]
            union_fixture = FIXTURE_BY_ID["analytic-union-planes-q2"]
            deg4_table = nothing
            zech_table = nothing

            for backend_info in inventory.backends
                backend = backend_info.backend
                println("GPU_COUNT_BACKEND=$(backend_info.label) device=$(backend_info.device)")
                @testset "$(backend_info.label) stored counts" begin
                    ring_started = begin_test_phase("fixture_rings_and_fields")
                    cubic = fixture_polynomial(cubic_fixture)
                    quartic = fixture_polynomial(quartic_fixture)
                    K = field_for_fixture(cubic_fixture)
                    cubic_expected = Int64(cubic_fixture["expected_count"])
                    quartic_expected = Int64(quartic_fixture["expected_count"])
                    end_test_phase("fixture_rings_and_fields", ring_started)

                    # Every mixed pair reuses one selected table set across
                    # both independently expected fixture shapes and checks a
                    # convenience route on an alternating cubic/quartic case.
                    # The default route below checks both shapes. Together
                    # these cover generic, ztrace, zech, deg4table, and GCD
                    # without repeating direct-method count calls.
                    for (pair_index, (cubic_method, quartic_method)) in
                        enumerate(MIXED_SELECTOR_PAIRS)
                        pair_label = "mixed_$(cubic_method)_$(quartic_method)"
                        pair_started = begin_test_phase(pair_label)
                        tables = PointCounting.generate_tables(
                            2; cubic=cubic_method, quartic=quartic_method,
                            backend=backend)
                        cubic_method == :zech && (zech_table = tables.cubic)
                        quartic_method == :deg4table &&
                            (deg4_table = tables.quartic)
                        for (polynomial, expected) in
                            ((cubic, cubic_expected),
                             (quartic, quartic_expected))
                            @test PointCounting.naive_point_count(
                                polynomial, K, tables;
                                cubic=cubic_method, quartic=quartic_method,
                                backend=backend) == expected
                        end
                        convenience_fixture = isodd(pair_index) ? quartic : cubic
                        convenience_expected = isodd(pair_index) ?
                                               quartic_expected : cubic_expected
                        @test PointCounting.naive_point_count(
                            convenience_fixture, K;
                            cubic=cubic_method, quartic=quartic_method,
                            backend=backend) == convenience_expected
                        end_test_phase(pair_label, pair_started)
                    end

                    convenience_started = begin_test_phase("default_convenience")
                    @test PointCounting.DEFAULT_CONVENIENCE_QUARTIC == :gcd
                    @test PointCounting.naive_point_count(
                        cubic, K; backend=backend) == cubic_expected
                    @test PointCounting.naive_point_count(
                        quartic, K; backend=backend) == quartic_expected
                    end_test_phase("default_convenience", convenience_started)

                    # Analytic fixtures exercise a repeated coordinate plane,
                    # the w^4 coordinate swap, and the union of two planes.
                    analytic_started = begin_test_phase("analytic_boundaries")
                    for fixture in (plane_x4_fixture, plane_w4_fixture,
                                    union_fixture)
                        polynomial = fixture_polynomial(fixture)
                        expected = Int64(fixture["expected_count"])
                        @test PointCounting.naive_point_count(
                            polynomial, K; backend=backend) == expected
                    end
                    if backend_info.label == "Metal"
                        @test PointCounting.naive_point_count(
                            fixture_polynomial(plane_w4_fixture), K;
                            cubic=:generic, quartic=:deg4table, backend=backend) ==
                            Int64(plane_w4_fixture["expected_count"])
                    end
                    end_test_phase("analytic_boundaries", analytic_started)

                    # Invalid field and backend/table combinations fail before
                    # a count is launched.
                    validation_started = begin_test_phase("validation_errors")
                    K_other = GF(5^2)
                    @test zech_table !== nothing
                    @test deg4_table !== nothing
                    @test_throws ArgumentError PointCounting.zech_naive_point_count(
                        cubic, K_other, zech_table; backend=backend)
                    @test_throws ArgumentError PointCounting.deg4table_naive_point_count(
                        quartic, K_other, deg4_table; backend=backend)
                    cpu_table = PointCounting.generate_zech_table(
                        2; backend=PointCounting.KernelAbstractions.CPU())
                    @test_throws ArgumentError PointCounting.zech_naive_point_count(
                        cubic, K, cpu_table; backend=backend)
                    @test_throws ArgumentError PointCounting.generate_tables(
                        2; cubic=:unknown, quartic=:gcd, backend=backend)
                    end_test_phase("validation_errors", validation_started)
                end
                plans_started = begin_test_phase("$(lowercase(backend_info.label))_plans")
                test_point_count_plans(backend; bulk_tests=backend_info.label == "Metal")
                end_test_phase("$(lowercase(backend_info.label))_plans", plans_started)
                if backend_info.label == "Metal"
                    batch_started = begin_test_phase("metal_prepared_batches")
                    test_metal_batch(backend)
                    end_test_phase("metal_prepared_batches", batch_started)
                end
            end
        end
    end
end
GPU_COUNT_RAN[] && println("GPU_COUNT_STATUS=passed")
println("TEST_SUITE_SECONDS=$(round((time_ns() - TEST_SUITE_STARTED_NS) / 1e9; digits=3))")
flush(stdout)

println("Tests passed!")
