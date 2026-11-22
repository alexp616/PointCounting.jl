using PointCounting
using Oscar
using Test
using GaloisFields

include("utils.jl")

const P = 3

# ============================================================
# Structured edge cases — exercise degenerate strata (constant /
# zero g, low-degree g, missing monomials) that random surfaces
# rarely hit.
# ============================================================

# Structured edge cases must be homogeneous quartics (genuine K3 forms):
# the CPU oracle computes projective points as (#affine − 1)/(q−1), which
# is only exact for homogeneous f.

# Homogeneous quartics with w^4 coefficient = 0 (cubic / table path).
function edge_cases_no_w4()
    _, (w, x, y, z) = polynomial_ring(GF(P), 4)
    [
        z * w^3,                                  # g degree 3, drops to <3 when z0=0
        x^4,                                      # g constant (0 or nonzero) — no w
        w * x * y * z,
        y^4 + z^4,                                # g often constant
        x * w^3 + y * z * w^2 + y^2 * w^2,        # mixed degrees in w
        w^3 * x + x^3 * y + y^3 * z + z^3 * w,    # cyclic, full P^3 coverage
        w^2 * x^2 + w * y^2 * z + x * y * z^2,
    ]
end

# Homogeneous quartics with a nonzero w^4 coefficient (degree-4 / Frobenius path).
function edge_cases_w4()
    _, (w, x, y, z) = polynomial_ring(GF(P), 4)
    [
        w^4 + z^4,
        w^4 + x * y * z * w,
        w^4 + w^2 * x^2 + y^4,
        w^4 + w^3 * x + w * z^3,
        2 * w^4 + w^2 * x * y + x^2 * z^2,
        w^4 + x^4 + y^4 + z^4,
        w^4 + w * x^3 + y^2 * z^2,
    ]
end

# Compare two point-count methods (both called as method(f, K)) over a
# set of randomly generated surfaces and the supplied edge cases.
function compare(methodA, methodB, gen, qs; ntrials = 4, edges = ())
    for q in qs
        K = GF(P^q)
        for _ in 1:ntrials
            f = gen(P)
            ra = methodA(f, K)
            rb = methodB(f, K)
            @test ra == rb
        end
        for f in edges
            ra = methodA(f, K)
            rb = methodB(f, K)
            @test ra == rb
        end
    end
end

# Like `compare`, but methodA needs a per-q precomputed table built by
# `mktable(q)` (built ONCE per q and reused across trials/edges, so the
# table construction isn't repeated for every surface).
function compare_tabled(methodA, mktable, methodB, gen, qs; ntrials = 4, edges = ())
    for q in qs
        K = GF(P^q)
        t = mktable(q)
        for _ in 1:ntrials
            f = gen(P)
            @test methodA(f, K, t) == methodB(f, K)
        end
        for f in edges
            @test methodA(f, K, t) == methodB(f, K)
        end
    end
end

@testset "PointCounting" begin

    # ---- CPU baseline self-consistency ----
    @testset "CPU naive overload" begin
        for _ in 1:3
            f = random_k3(2)
            @test PointCounting.oscar_naive_point_count(f, GF(2)) ==
                  PointCounting.oscar_naive_point_count(f)
        end
    end

    # ---- Generic GPU vs CPU oracle. CPU brute force is O(q^4); keep it
    #      small (q ≤ 3) since gpu_naive is cross-validated more widely below. ----
    @testset "generic GPU vs CPU naive (q ≤ 3)" begin
        compare(PointCounting.gpu_naive_point_count,
                PointCounting.oscar_naive_point_count,
                random_k3, 1:3; ntrials = 2,
                edges = vcat(edge_cases_no_w4()[1:3], edge_cases_w4()[1:3]))
        # default-base-ring overload (over F_3) matches the explicit one
        f = random_k3(P)
        @test PointCounting.gpu_naive_point_count(f) ==
              PointCounting.oscar_naive_point_count(f)
    end

    # ---- Cached vs generic GPU (no w^4); generic slow → q ≤ 7 ----
    @testset "cached vs generic GPU (no w^4, q ≤ 7)" begin
        compare(PointCounting.cached_naive_point_count,
                PointCounting.gpu_naive_point_count,
                random_k3_no_w4, 1:7; ntrials = 4,
                edges = edge_cases_no_w4())
    end

    # ---- Zech (cubic path) vs generic GPU (no w^4); q ≤ 7 ----
    @testset "zech vs generic GPU (no w^4, q ≤ 7)" begin
        compare(PointCounting.zech_naive_point_count,
                PointCounting.gpu_naive_point_count,
                random_k3_no_w4, 1:7; ntrials = 4,
                edges = edge_cases_no_w4())
    end

    # ---- Zech (degree-4 path) vs generic GPU (w^4 ≠ 0); generic slow → q ≤ 7 ----
    @testset "zech degree-4 vs generic GPU (w^4, q ≤ 7)" begin
        compare(PointCounting.zech_naive_point_count,
                PointCounting.gpu_naive_point_count,
                random_k3_with_w4, 1:7; ntrials = 4,
                edges = edge_cases_w4())
    end

    # ---- Higher-q validation without the slow generic oracle: the two
    #      fast methods (zech cubic path, cached) must agree (no w^4) ----
    @testset "zech vs cached (no w^4, q = 8..9)" begin
        compare(PointCounting.zech_naive_point_count,
                PointCounting.cached_naive_point_count,
                random_k3_no_w4, 8:9; ntrials = 3)
    end

    # ---- Table-free trace cubic method vs generic GPU (no w^4); q ≤ 7 ----
    @testset "zech-trace cubic vs generic GPU (no w^4, q ≤ 7)" begin
        compare_tabled(PointCounting.ztrace_naive_point_count,
                       PointCounting.generate_zech_leader_table,
                       PointCounting.gpu_naive_point_count,
                       random_k3_no_w4, 1:7; ntrials = 4,
                       edges = edge_cases_no_w4())
    end

    # ---- Degree-4 2-D-table method vs generic GPU (w^4 ≠ 0); q ≤ 7 ----
    @testset "deg4-table vs generic GPU (w^4, q ≤ 7)" begin
        compare_tabled(PointCounting.deg4table_naive_point_count,
                       PointCounting.generate_deg4_table,
                       PointCounting.gpu_naive_point_count,
                       random_k3_with_w4, 1:7; ntrials = 4,
                       edges = edge_cases_w4())
    end

    # ---- Higher-q cross-check: deg4-table vs the existing Frobenius+GCD
    #      deg-4 Zech path must agree (w^4 ≠ 0). Capped at q=8 — the q=9
    #      table build is O(3^18) and too slow for the routine suite. ----
    @testset "deg4-table vs zech-deg4 (w^4, q = 8)" begin
        compare_tabled(PointCounting.deg4table_naive_point_count,
                       PointCounting.generate_deg4_table,
                       PointCounting.zech_naive_point_count,
                       random_k3_with_w4, 8:8; ntrials = 3)
    end

    # ---- Unified dispatcher: auto cubic/quartic + variable-swap to the
    #      cubic path. random_k3 hits both branches; the w^4 edge cases
    #      cover the swap (w^4+z^4 ⇒ x^4=0) and the true quartic
    #      (w^4+x^4+y^4+z^4, all four nonzero). ----
    @testset "unified naive_point_count vs generic GPU (q ≤ 7)" begin
        compare_tabled((f, K, t) -> PointCounting.naive_point_count(f, K, t),
                       q -> PointCounting.generate_tables(q),
                       PointCounting.gpu_naive_point_count,
                       random_k3, 1:7; ntrials = 4,
                       edges = vcat(edge_cases_no_w4(), edge_cases_w4()))
    end

    # ---- Unified dispatcher with the tableless :generic escape hatch
    #      (no tables built) vs the generic GPU oracle. ----
    @testset "unified naive_point_count :generic vs generic GPU (q ≤ 3)" begin
        compare_tabled((f, K, t) -> PointCounting.naive_point_count(
                           f, K, t; cubic = :generic, quartic = :generic),
                       q -> PointCounting.generate_tables(q; cubic = :generic, quartic = :generic),
                       PointCounting.gpu_naive_point_count,
                       random_k3, 1:3; ntrials = 2,
                       edges = vcat(edge_cases_no_w4()[1:3], edge_cases_w4()[1:3]))
    end

    @testset "KernelAbstractions matched methods and selector" begin
        KA = PointCounting.KernelAbstractions
        # Keep the fallback explicit so CUDA-only hosts still exercise the portable KA kernels.
        metal_backend = PointCounting._metal_backend()
        backend = if metal_backend !== nothing && KA.functional(metal_backend)
            metal_backend
        else
            KA.CPU()
        end
        @test KA.functional(backend)

        R, (w, x, y, z) = polynomial_ring(GF(P), 4)
        K = GF(P^2)
        cubic = w^3*x + x^3*y + y^3*z + z^4
        quartic = w^4 + x^4 + y^4 + z^4

        cubic_expected = PointCounting.oscar_naive_point_count(cubic, K)
        cubic_dispatch_tables = PointCounting._generate_dispatch_tables(
            cubic, 2; cubic=:ztrace, quartic=:deg4table, backend=backend)
        @test cubic_dispatch_tables.cubic isa PointCounting.ZechLeaderTable
        @test cubic_dispatch_tables.quartic === nothing
        @test PointCounting.naive_point_count(cubic, K; backend=backend) == cubic_expected
        @test_throws ArgumentError PointCounting.naive_point_count(
            cubic, K; cubic=:ztrace, quartic=:unknown, backend=backend)

        cubic_swap = w^4 + x^3*y + y^3*z + z^4
        cubic_swap_expected = PointCounting.oscar_naive_point_count(cubic_swap, K)
        cubic_swap_tables = PointCounting._generate_dispatch_tables(
            cubic_swap, 2; cubic=:ztrace, quartic=:deg4table, backend=backend)
        @test cubic_swap_tables.quartic === nothing
        @test PointCounting.naive_point_count(cubic_swap, K; backend=backend) ==
              cubic_swap_expected

        ztrace_table = PointCounting.generate_zech_leader_table(2; backend=backend)
        zech_table = PointCounting.generate_zech_table(2; backend=backend)
        @test PointCounting.ztrace_naive_point_count(cubic, K, ztrace_table;
                                                       backend=backend) == cubic_expected
        @test PointCounting.zech_naive_point_count(cubic, K, zech_table;
                                                     backend=backend) == cubic_expected

        quartic_expected = PointCounting.oscar_naive_point_count(quartic, K)
        @test PointCounting.DEFAULT_CONVENIENCE_QUARTIC == :gcd
        @test PointCounting.naive_point_count(quartic, K) == quartic_expected
        default_quartic_tables = PointCounting._generate_dispatch_tables(
            quartic, 2; cubic=:ztrace,
            quartic=PointCounting.DEFAULT_CONVENIENCE_QUARTIC, backend=backend)
        @test default_quartic_tables.quartic isa PointCounting.ZechCachedTable
        quartic_dispatch_tables = PointCounting._generate_dispatch_tables(
            quartic, 2; cubic=:ztrace, quartic=:deg4table, backend=backend)
        @test quartic_dispatch_tables.cubic === nothing
        @test quartic_dispatch_tables.quartic isa PointCounting.Deg4CachedTable
        @test PointCounting.naive_point_count(quartic, K; backend=backend) == quartic_expected
        deg4_table = PointCounting.generate_deg4_table(2; backend=backend)
        @test PointCounting.deg4table_naive_point_count(quartic, K, deg4_table;
                                                          backend=backend) == quartic_expected
        @test PointCounting.zech_naive_point_count_deg4(quartic, K, zech_table;
                                                          backend=backend) == quartic_expected

        reusable = PointCounting.PointCountTable(2, ztrace_table, deg4_table)
        @test PointCounting.naive_point_count(cubic, K, reusable;
                                               cubic=:generic, quartic=:generic,
                                               backend=backend) == cubic_expected
        @test PointCounting.naive_point_count(quartic, K, reusable;
                                               cubic=:generic, quartic=:generic,
                                               backend=backend) == quartic_expected

        K_other = GF(5^2)
        @test_throws ArgumentError PointCounting.zech_naive_point_count_deg4(
            quartic, K_other, zech_table; backend=backend)
        @test_throws ArgumentError PointCounting.deg4table_naive_point_count(
            quartic, K_other, deg4_table; backend=backend)
        @test_throws ArgumentError PointCounting.gpu_naive_point_count(
            quartic, K_other; backend=backend)
        @test_throws ArgumentError PointCounting.naive_point_count(
            quartic, K_other, reusable; cubic=:generic, quartic=:generic,
            backend=backend)

        if PointCounting._is_metal_backend(backend)
            generic_tables = PointCounting.generate_tables(2; cubic=:generic,
                                                              quartic=:generic,
                                                              backend=backend)
            @test generic_tables.cubic isa PointCounting.ZechCachedTable
            @test generic_tables.quartic === generic_tables.cubic
            @test PointCounting.naive_point_count(cubic, K, generic_tables;
                                                   cubic=:generic, quartic=:generic,
                                                   backend=backend) == cubic_expected
            @test PointCounting.naive_point_count(quartic, K, generic_tables;
                                                   cubic=:generic, quartic=:generic,
                                                   backend=backend) == quartic_expected
        end

        cpu_backend = KA.CPU()
        cpu_zech_table = PointCounting.generate_zech_table(2; backend=cpu_backend)
        if metal_backend !== nothing
            @test_throws ArgumentError PointCounting.zech_naive_point_count(
                cubic, K, cpu_zech_table; backend=metal_backend)
        end
        cpu_ztrace_table = PointCounting.generate_zech_leader_table(
            2; backend=cpu_backend)
        cpu_deg4_table = PointCounting.generate_deg4_table(
            2; backend=cpu_backend)
        @test PointCounting.zech_naive_point_count(
            cubic, K, cpu_zech_table; backend=cpu_backend) == cubic_expected
        @test PointCounting.ztrace_naive_point_count(
            cubic, K, cpu_ztrace_table; backend=cpu_backend) == cubic_expected
        @test PointCounting.deg4table_naive_point_count(
            quartic, K, cpu_deg4_table; backend=cpu_backend) == quartic_expected
        @test PointCounting.naive_point_count(
            cubic, K; cubic=:generic, quartic=:generic,
            backend=cpu_backend) == cubic_expected
        @test PointCounting.naive_point_count(
            quartic, K; cubic=:generic, quartic=:generic,
            backend=cpu_backend) == quartic_expected
        @test PointCounting.naive_point_count(
            quartic, K; backend=cpu_backend) == quartic_expected

        cpu_zero_table = PointCounting.generate_table(2; backend=cpu_backend)
        cpu_zero_tables = PointCounting.ZeroTables([nothing, cpu_zero_table])
        @test PointCounting.cached_naive_point_count(cubic, K, cpu_zero_tables) == cubic_expected

        if PointCounting._is_metal_backend(backend)
            metal_zero_table = PointCounting.generate_table(2; backend=backend)
            metal_fallback_table = PointCounting.generate_zech_leader_table(2; backend=backend)
            @test PointCounting.cached_naive_point_count(cubic, K; backend=backend,
                                                          fallback_table=metal_fallback_table) == cubic_expected
            for f in edge_cases_no_w4()
                expected = PointCounting.oscar_naive_point_count(f, K)
                @test PointCounting.ztrace_naive_point_count(f, K, ztrace_table;
                                                               backend=backend) == expected
                @test PointCounting.zech_naive_point_count(f, K, zech_table;
                                                             backend=backend) == expected
                @test PointCounting.cached_naive_point_count(f, K, metal_zero_table;
                                                               backend=backend,
                                                               fallback_table=metal_fallback_table) == expected
            end
            for f in edge_cases_w4()
                expected = PointCounting.oscar_naive_point_count(f, K)
                @test PointCounting.deg4table_naive_point_count(f, K, deg4_table;
                                                                  backend=backend) == expected
                @test PointCounting.zech_naive_point_count_deg4(f, K, zech_table;
                                                                  backend=backend) == expected
                @test PointCounting.cached_naive_point_count(
                    f, K, metal_zero_table; backend=backend,
                    fallback_table=zech_table) == expected
                @test PointCounting.cached_naive_point_count(
                    f, K, metal_zero_table; backend=backend,
                    fallback_table=deg4_table) == expected
            end
        end

        selected = PointCounting.generate_tables(2; cubic=:zech, quartic=:gcd,
                                                  backend=backend)
        @test PointCounting.naive_point_count(cubic, K; cubic=:zech, quartic=:gcd,
                                               backend=backend) == cubic_expected
        @test PointCounting.naive_point_count(quartic, K; cubic=:zech, quartic=:gcd,
                                               backend=backend) == quartic_expected
        @test PointCounting.naive_point_count(cubic, K, selected;
                                               cubic=:zech, quartic=:gcd,
                                               backend=backend) == cubic_expected
        @test PointCounting.naive_point_count(quartic, K, selected;
                                               cubic=:zech, quartic=:gcd,
                                               backend=backend) == quartic_expected

        if PointCounting._is_metal_backend(backend)
            # A plane has Q²+Q+1 projective points. The q=10 and q=11 cases
            # cross signed Int32 and UInt32 respectively without CPU enumeration.
            for q_large in (10, 11)
                K_large = GF(P^q_large)
                expected_large = Int64(3)^(2q_large) + Int64(3)^q_large + 1
                cubic_plane = x^4
                trace_large = PointCounting.generate_zech_leader_table(q_large; backend=backend)
                zech_large = PointCounting.generate_zech_table(q_large; backend=backend)
                @test PointCounting.ztrace_naive_point_count(cubic_plane, K_large, trace_large;
                                                               backend=backend) == expected_large
                @test PointCounting.zech_naive_point_count(cubic_plane, K_large, zech_large;
                                                             backend=backend) == expected_large

                quartic_plane = w^4
                @test PointCounting.zech_naive_point_count_deg4(quartic_plane, K_large, zech_large;
                                                                  backend=backend) == expected_large
            end
        end
    end

    # point counts computed from DeRham.jl
    @testset "specific point counts" begin
        tables = [generate_tables(r) for r in 1:11]
        R, (w, x, y, z) = polynomial_ring(GF(P), 4)
        for (k,v) in Base.@locals
            @eval $k = $v
        end
        open("sampled_surfaces_h1_pointcounts.txt", "r") do io
            
            while !eof(io)
                line = readline(io)
                parts = split(line, "|")
                f = eval(Meta.parse(parts[1]))
                pointCounts = eval(Meta.parse("[ $(parts[2]) ]"))
                MAX_Q = PointCounting.can_use_cubic(f) ? 11 : 9
                for q in 1:MAX_Q
                    pointCount = PointCounting.naive_point_count(f, GF(P^q), tables[q])
                    @test pointCount == pointCounts[q]
                end
                
                # entire file takes too long to run, just do it randomly
                for i in 1:rand(1:10)
                    readline(io)
                end
            end
        end
    end
end

println("Tests passed!")
