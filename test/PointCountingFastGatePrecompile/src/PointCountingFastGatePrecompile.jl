module PointCountingFastGatePrecompile

using Oscar: GF, polynomial_ring
import PointCounting
using PrecompileTools: @setup_workload, @compile_workload
import TOML

const TEST_DIR = realpath(joinpath(@__DIR__, "..", ".."))
const FIXTURE_PATH = joinpath(TEST_DIR, "fixtures", "point_counts.toml")
Base.include_dependency(FIXTURE_PATH)

const MIXED_SELECTOR_PAIRS = (
    (:generic, :deg4table),
    (:generic, :gcd),
    (:ztrace, :generic),
    (:zech, :generic),
)

function load_point_count_fixtures()
    data = TOML.parsefile(FIXTURE_PATH)
    data["schema_version"] == 1 || error("unsupported point-count fixture schema")
    data["fixtures"]
end

function field_for_fixture(fixture)
    p = Int(fixture["characteristic"])
    n = Int(fixture["extension_degree"])
    GF(p^n)
end

function fixture_polynomial(fixture)
    p = Int(fixture["characteristic"])
    _, vars = polynomial_ring(GF(p), 4)
    polynomial = zero(vars[1])
    for term in fixture["terms"]
        coefficient, ew, ex, ey, ez = Int.(term)
        monomial = vars[1]^ew * vars[2]^ex * vars[3]^ey * vars[4]^ez
        polynomial += coefficient * monomial
    end
    polynomial
end

function precompile_counts(backend)
    fixtures = Dict(fixture["id"] => fixture for fixture in load_point_count_fixtures())
    cubic_fixture = fixtures["derham-cubic-row17-q2"]
    cubic = fixture_polynomial(cubic_fixture)
    quartic = fixture_polynomial(fixtures["derham-quartic-row3-q2"])
    K = field_for_fixture(cubic_fixture)
    degree = Int(cubic_fixture["extension_degree"])

    for (index, (cubic_method, quartic_method)) in enumerate(MIXED_SELECTOR_PAIRS)
        tables = PointCounting.generate_tables(
            degree; cubic=cubic_method, quartic=quartic_method, backend)
        for polynomial in (cubic, quartic)
            PointCounting.naive_point_count(
                polynomial, K, tables; cubic=cubic_method, quartic=quartic_method, backend)
        end
        convenience = isodd(index) ? quartic : cubic
        PointCounting.naive_point_count(
            convenience, K; cubic=cubic_method, quartic=quartic_method, backend)
    end
    for polynomial in (cubic, quartic)
        PointCounting.naive_point_count(polynomial, K; backend)
    end
    for id in ("analytic-plane-x4-q2", "analytic-plane-w4-q2", "analytic-union-planes-q2")
        PointCounting.naive_point_count(fixture_polynomial(fixtures[id]), K; backend)
    end

    # Metal's launch guard above is valid during precompilation, when the
    # public setup's runtime functional check is unavailable.
    degrees = 1:degree
    for (c, r) in ((:ztrace, :deg4table), (:zech, :gcd))
        prepared = PointCounting._BatchDegree[
            PointCounting._prepare_batch_degree(q, c, r, backend) for q in degrees]
        setup = PointCounting.PointCountBatch(backend, degrees, prepared)
        PointCounting.batch_point_counts([quartic, cubic, cubic], degrees, setup; chunk_size=2)
    end
    return nothing
end

@static if Sys.isapple() && Sys.ARCH == :aarch64
    import Metal

    @setup_workload begin
        # Metal.functional() describes runtime initialization, which Metal
        # skips during precompilation. Use its workload guard here.
        if VERSION >= v"1.11" && isdefined(Metal, :can_precompile_launches) &&
           Metal.can_precompile_launches()
            root = dirname(TEST_DIR)
            source = realpath(pathof(PointCounting))
            @assert source == realpath(joinpath(root, "src", "PointCounting.jl"))
            extension = Base.get_extension(PointCounting, :PointCountingMetalExt)
            @assert extension !== nothing
            ext_source = realpath(pathof(extension))
            @assert ext_source == realpath(joinpath(root, "ext", "PointCountingMetalExt.jl"))
            @info("Precompiling stored fixture Metal calls",
                  julia=VERSION, project=Base.active_project(), source, ext_source,
                  metal=Base.pkgversion(Metal), device=Metal.device())
            @compile_workload precompile_counts(Metal.MetalBackend())
        end
    end
end

end
