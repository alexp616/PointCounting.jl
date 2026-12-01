function test_metal_batch(backend)
    @testset "Metal prepared batches" begin
        cubic_fixture = FIXTURE_BY_ID["derham-cubic-row17-q2"]
        quartic_fixture = FIXTURE_BY_ID["derham-quartic-row3-q2"]
        plane_fixture = FIXTURE_BY_ID["analytic-plane-w4-q2"]
        union_fixture = FIXTURE_BY_ID["analytic-union-planes-q2"]
        cubic, quartic, plane, union_planes =
            fixture_polynomial.((cubic_fixture, quartic_fixture, plane_fixture, union_fixture))

        surfaces = [quartic, cubic, plane, quartic, union_planes, zero(plane), quartic, cubic]
        expected_q2 = Int64[quartic_fixture["expected_count"], cubic_fixture["expected_count"],
                            plane_fixture["expected_count"], quartic_fixture["expected_count"],
                            union_fixture["expected_count"], 9^3 + 9^2 + 9 + 1,
                            quartic_fixture["expected_count"], cubic_fixture["expected_count"]]

        setup = prepare_point_count_batch(1:2; backend)
        @test setup.prepared[2].cubic.table === setup.prepared[2].quartic.table.leader
        q2_counts = batch_point_count(surfaces, 2, setup; chunk_size=2)
        @test q2_counts isa Vector{Int64}
        @test q2_counts == expected_q2
        @test batch_point_count((plane,), GF(9), setup) == expected_q2[3:3]
        @test batch_point_count(surfaces, 2, setup) == expected_q2
        @test batch_point_count([], 1, setup) == Int64[]
        @test batch_point_counts([], 1:2, setup) == Matrix{Int64}(undef, 0, 2)

        counts = batch_point_counts(surfaces, 1:1:2, setup; chunk_size=2)
        @test counts isa Matrix{Int64}
        @test size(counts) == (length(surfaces), 2)
        @test counts[:, 2] == expected_q2
        @test counts[3, 1] == 3^2 + 3 + 1
        @test batch_point_counts(surfaces, 2, setup) == counts
        @test batch_point_counts(surfaces, 2:2, setup) == reshape(expected_q2, :, 1)

        overrides = prepare_point_count_batch(1:2; cubic=:zech, quartic=:gcd, backend)
        @test overrides.prepared[2].cubic.table === overrides.prepared[2].quartic.table
        @test batch_point_counts(surfaces, 1:2, overrides; chunk_size=2) == counts
        t = overrides.prepared[1].cubic.table
        scalar_tables = PointCountTable(1, t, t, backend)
        @test counts[:, 1] == [naive_point_count(f, GF(3), scalar_tables; cubic=:zech, quartic=:gcd)
                               for f in surfaces]

        cubic_only = prepare_point_count_batch(2; quartic=:none, backend)
        @test cubic_only.prepared[1].quartic === nothing
        @test batch_point_count([plane, cubic], 2, cubic_only) == expected_q2[[3, 2]]
        @test_throws ArgumentError batch_point_count(surfaces, 2, cubic_only)
        @test_throws ArgumentError batch_point_counts([cubic], 2, cubic_only)

        lean_gcd = prepare_point_count_batch(2; cubic=:ztrace, quartic=:gcd, backend)
        @test lean_gcd.prepared[1].cubic.table === lean_gcd.prepared[1].quartic.table
        @test batch_point_count([quartic], 2, lean_gcd) == expected_q2[1:1]

        _, (a, b, _, _) = polynomial_ring(GF(3), 4)
        _, extension_vars = polynomial_ring(GF(9), 4)
        _, other_vars = polynomial_ring(GF(5), 4)
        _, three_vars = polynomial_ring(GF(3), 3)
        @test batch_point_count([extension_vars[1]^4, a^2 + b^2], 2, setup) ==
              [expected_q2[3], naive_point_count(a^2 + b^2, GF(9); backend)]
        @test_throws ArgumentError batch_point_count([cubic], GF(5^2), setup)
        @test_throws ArgumentError batch_point_count([other_vars[1]^4], 2, setup)
        @test_throws ArgumentError batch_point_count([gen(base_ring(extension_vars[1])) * extension_vars[1]^4],
                                                     2, setup)
        @test_throws ArgumentError batch_point_count([three_vars[1]^4], 2, setup)
        @test_throws ArgumentError batch_point_count([a^4 + b], 2, setup)
        @test_throws ArgumentError batch_point_count([a^5], 2, setup)
        @test_throws ArgumentError batch_point_count([3], 2, setup)
        @test_throws ArgumentError batch_point_count([], 3, setup)
        @test_throws ArgumentError batch_point_count([], 14, setup)
        @test_throws ArgumentError batch_point_counts([], 0, setup)
        @test_throws ArgumentError batch_point_counts([], 2:1, setup)
        @test_throws ArgumentError batch_point_counts([], 1:2:3, setup)
        @test_throws ArgumentError batch_point_count([], 2, setup; chunk_size=0)

        cpu = PointCounting.KernelAbstractions.CPU()
        @test_throws ArgumentError batch_point_count([], 2, setup; backend=cpu)
        @test_throws ArgumentError prepare_point_count_batch(2; backend=cpu)
        @test_throws ArgumentError prepare_point_count_batch(0:2; backend)
        @test_throws ArgumentError prepare_point_count_batch(8:10; quartic=:deg4table, backend)
        @test_throws ArgumentError prepare_point_count_batch(11:12; cubic=:zech, backend)
        @test_throws ArgumentError prepare_point_count_batch(11:12; quartic=:gcd, backend)
        @test_throws ArgumentError prepare_point_count_batch(2; cubic=:generic, backend)
        @test_throws ArgumentError prepare_point_count_batch(2; cubic=:none, quartic=:none, backend)
    end
end
