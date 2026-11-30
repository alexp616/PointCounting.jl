function test_point_count_plans(backend)
    @testset "Point-count plans" begin
        cubic_fixture = FIXTURE_BY_ID["derham-cubic-row17-q2"]
        quartic_fixture = FIXTURE_BY_ID["derham-quartic-row3-q2"]
        plane_fixture = FIXTURE_BY_ID["analytic-plane-w4-q2"]
        cubic, quartic, w_plane = fixture_polynomial.((cubic_fixture, quartic_fixture, plane_fixture))
        cubic_expected, quartic_expected, plane_expected =
            (fixture["expected_count"] for fixture in (cubic_fixture, quartic_fixture, plane_fixture))
        K = field_for_fixture(cubic_fixture)

        cubic_default = prepare_cubic_plan(1:2; backend)
        quartic_default = prepare_quartic_plan(1:2; backend)
        @test cubic_default isa CubicPointCountPlan
        @test quartic_default isa QuarticPointCountPlan
        @test cubic_default.prepared[2].tables.cubic === cubic_default.prepared[2].bulk.table
        quartic_data = quartic_default.prepared[2]
        @test quartic_data.scalar isa Val{:gcd}
        if PointCounting._is_metal_backend(backend)
            @test quartic_data.bulk.selector isa Val{:table}
            @test quartic_data.tables.quartic.leaders === quartic_data.bulk.table.leader.leaders
        else
            @test quartic_data.bulk.selector isa Val{:gcd}
            @test quartic_data.tables.quartic === quartic_data.bulk.table
        end
        @test PointCounting._plan_bulk_method(Val(:quartic), 10, :auto, backend) == :gcd
        @test naive_point_count(cubic, K, cubic_default) == cubic_expected
        @test naive_point_count(quartic, 2, quartic_default) == quartic_expected
        @test naive_point_count(w_plane, 2, quartic_default) == plane_expected

        cubic_scalar = prepare_cubic_plan(2; scalar=:zech, bulk=:ztrace, backend)
        quartic_scalar = prepare_quartic_plan(2; scalar=:deg4table, bulk=:gcd, backend)
        @test cubic_scalar.prepared[1].tables.cubic.field_table === cubic_scalar.prepared[1].bulk.table.field_table
        @test cubic_scalar.prepared[1].tables.cubic.leaders === cubic_scalar.prepared[1].bulk.table.leaders
        @test quartic_scalar.prepared[1].tables.quartic.leader === quartic_scalar.prepared[1].bulk.table
        @test naive_point_count(cubic, 2, cubic_scalar) == cubic_expected
        @test naive_point_count(quartic, K, quartic_scalar) == quartic_expected
        @test naive_point_count(w_plane, 2, quartic_scalar) == plane_expected

        @test_throws ArgumentError naive_point_count(w_plane, K, cubic_default)
        @test_throws ArgumentError naive_point_count(cubic, K, quartic_default)
        @test_throws ArgumentError naive_point_count(cubic, 1, cubic_scalar)
        @test_throws ArgumentError naive_point_count(cubic, GF(5^2), cubic_default)
        cpu = PointCounting.KernelAbstractions.CPU()
        @test_throws ArgumentError naive_point_count(cubic, K, cubic_default; backend=cpu)
        @test_throws ArgumentError prepare_cubic_plan(1:2:3; backend)
        @test_throws ArgumentError prepare_cubic_plan(10:12; scalar=:zech, backend)
        @test_throws ArgumentError prepare_cubic_plan(2; bulk=:generic, backend)
        @test_throws ArgumentError prepare_quartic_plan(9:10; bulk=:deg4table, backend)
        @test_throws ArgumentError prepare_quartic_plan(12; backend)

        test_plan_batches(backend, cubic_default, quartic_default, quartic_scalar,
                          cubic, quartic, w_plane, cubic_expected, quartic_expected, plane_expected)
    end
end

function test_plan_batches(backend, cubic_default, quartic_default, quartic_gcd,
                           cubic, quartic, w_plane, cubic_expected, quartic_expected, plane_expected)
    cubic_bulk = prepare_cubic_plan(2; scalar=:ztrace, bulk=:zech, backend)
    quartic_bulk = prepare_quartic_plan(2; scalar=:gcd, bulk=:deg4table, backend)
    @test cubic_bulk.prepared[1].tables.cubic.field_table === cubic_bulk.prepared[1].bulk.table.field_table
    @test quartic_bulk.prepared[1].tables.quartic.leaders === quartic_bulk.prepared[1].bulk.table.leader.leaders

    _, (w, x, _, _) = polynomial_ring(GF(3), 4)
    cubic_input = (x^4, cubic, zero(w), cubic)
    cubic_counts = Int64[plane_expected, cubic_expected, 9^3 + 9^2 + 9 + 1, cubic_expected]
    cubic_packed = pack_point_count_surfaces(cubic_input, cubic_default)
    @test cubic_packed isa PackedPointCountSurfaces{:cubic}
    cubic_exact = batch_point_count(cubic_input, 2, cubic_default; chunk_size=2)
    @test cubic_exact isa Vector{Int64}
    @test cubic_exact == cubic_counts
    @test batch_point_count(cubic_packed, 2, cubic_bulk; chunk_size=2) == cubic_counts
    @test batch_point_count(cubic_packed, 2, cubic_default) == cubic_counts
    planes = pack_point_count_surfaces((x^4, zero(w)), cubic_default)
    @test batch_point_count(planes, 1, cubic_default) == Int64[13, 40]
    @test batch_point_count(planes, GF(9), cubic_default) == cubic_counts[[1, 3]]

    # w^4 - x^4 splits into four planes over F9 meeting at one line.
    union_planes = 2 * (w^4 - x^4)
    quartic_input = [w_plane, quartic, union_planes, w_plane]
    quartic_counts = Int64[plane_expected, quartic_expected, 4 * 9^2 + 9 + 1, plane_expected]
    quartic_packed = pack_point_count_surfaces(quartic_input, quartic_default)
    @test quartic_packed isa PackedPointCountSurfaces{:quartic}
    @test batch_point_count(quartic_input, 2, quartic_default; chunk_size=1) == quartic_counts
    @test batch_point_count(quartic_packed, GF(9), quartic_bulk; chunk_size=2) == quartic_counts
    @test batch_point_count(quartic_packed, 2, quartic_gcd; chunk_size=2) == quartic_counts
    @test batch_point_count(quartic_packed, 2, quartic_default) == quartic_counts
    @test batch_point_count((), 2, quartic_default) == Int64[]

    @testset "Plan ranges" begin
        cubic_q1 = naive_point_count(cubic, 1, cubic_default)
        cubic_range = hcat(Int64[13, cubic_q1, 40, cubic_q1], cubic_counts)
        @test batch_point_counts(cubic_input, 2, cubic_default; chunk_size=2) == cubic_range
        cubic_results = batch_point_counts(cubic_packed, 1:1:2, cubic_default)
        @test cubic_results isa Matrix{Int64}
        @test cubic_results == cubic_range
        @test batch_point_counts(cubic_packed, 2:2, cubic_default) == reshape(cubic_counts, :, 1)
        @test batch_point_counts(cubic_packed, 2:2, cubic_bulk) == reshape(cubic_counts, :, 1)

        # The union splits into two planes over F3, still meeting at one line.
        quartic_q1 = naive_point_count(quartic, 1, quartic_default)
        quartic_range = hcat(Int64[13, quartic_q1, 2 * 3^2 + 3 + 1, 13], quartic_counts)
        @test batch_point_counts(quartic_input, 1:2, quartic_default; chunk_size=3) == quartic_range
        @test batch_point_counts(quartic_packed, 2, quartic_default; chunk_size=2) == quartic_range
        @test batch_point_counts(quartic_packed, 2:2, quartic_gcd) == reshape(quartic_counts, :, 1)

        @test batch_point_counts([], 2, cubic_default) == Matrix{Int64}(undef, 0, 2)
        @test batch_point_counts((), 2:2, quartic_default) == Matrix{Int64}(undef, 0, 1)
        @test_throws ArgumentError batch_point_counts((), 0, cubic_default)
        @test_throws ArgumentError batch_point_counts((), 2:1, cubic_default)
        @test_throws ArgumentError batch_point_counts((), 1:2:3, cubic_default)
        @test_throws ArgumentError batch_point_counts((), 1:3, cubic_default)
        @test_throws ArgumentError batch_point_counts((), 2, quartic_gcd)
        @test_throws ArgumentError batch_point_counts((), 2, cubic_default; chunk_size=0)
        @test_throws ArgumentError batch_point_counts((), 2, cubic_default;
                                                      backend=PointCounting.KernelAbstractions.CPU())
        @test_throws ArgumentError batch_point_counts(cubic_packed, 2, quartic_default)
    end

    _, extension_vars = polynomial_ring(GF(9), 4)
    _, other_vars = polynomial_ring(GF(5), 4)
    _, three_vars = polynomial_ring(GF(3), 3)
    @test batch_point_count((extension_vars[1]^4,), 2, quartic_default) == Int64[plane_expected]
    @test_throws ArgumentError batch_point_count((w_plane,), 2, cubic_default)
    @test_throws ArgumentError batch_point_count(cubic_packed, 2, quartic_default)
    @test_throws ArgumentError batch_point_count((), 3, cubic_default)
    @test_throws ArgumentError batch_point_count((), 2, cubic_default; chunk_size=0)
    @test_throws ArgumentError batch_point_count((), GF(5^2), cubic_default)
    @test_throws ArgumentError pack_point_count_surfaces((zero(w),), quartic_default)
    @test_throws ArgumentError pack_point_count_surfaces((w^4 + x,), quartic_default)
    @test_throws ArgumentError pack_point_count_surfaces((x^5,), cubic_default)
    @test_throws ArgumentError pack_point_count_surfaces((other_vars[1]^4,), quartic_default)
    @test_throws ArgumentError pack_point_count_surfaces((three_vars[1]^4,), quartic_default)
    @test_throws ArgumentError pack_point_count_surfaces(
        (gen(base_ring(extension_vars[1])) * extension_vars[1]^4,), quartic_default)
end
