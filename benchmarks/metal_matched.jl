# Matched-input Metal comparisons for the two cubic and two quartic methods.
# Tables are built once per field and timed separately. Each timed call includes
# the polynomial upload, counter/partial allocation, launch, synchronization and
# result transfer performed by the public counting method.

using PointCounting
using Oscar
using GaloisFields
using BenchmarkTools
using Random
using Metal

const KA = PointCounting.KernelAbstractions
const BACKEND = Metal.MetalBackend()
KA.functional(BACKEND) || error("Metal backend is not functional")
const DEVICE = string(Metal.device())
const JULIA_VERSION = string(VERSION)
const KA_VERSION = string(Base.pkgversion(KA))
const METAL_VERSION = string(Base.pkgversion(Metal))
const RESULT_PATH = joinpath(@__DIR__, "metal-matched-results.csv")
const CONVENIENCE_RESULT_PATH = joinpath(@__DIR__, "convenience-setup-results.csv")
const SAMPLES = parse(Int, get(ENV, "POINTCOUNTING_BENCH_SAMPLES", "3"))

function csv_cell(value)
    s = string(value)
    occursin(r"[,\"\n]", s) ? "\"" * replace(s, "\"" => "\"\"") * "\"" : s
end

function timed_samples(countfn, q, surface, method, count, setup_seconds, table_bytes)
    trial = run(@benchmarkable($countfn()) ; samples=SAMPLES, evals=1)
    times = trial.times
    sorted = sort(times)
    middle = length(sorted) ÷ 2
    median_ns = isodd(length(sorted)) ? sorted[middle + 1] : (sorted[middle] + sorted[middle + 1]) / 2
    row = [JULIA_VERSION, KA_VERSION, METAL_VERSION, DEVICE, q, surface, method,
           count, setup_seconds, table_bytes, join(times, ";"), minimum(times),
           median_ns, trial.memory, trial.allocs]
    open(RESULT_PATH, "a") do io
        println(io, join(csv_cell.(row), ","))
    end
    println("q=$q $surface $method count=$count samples_ns=$(join(times, ';'))")
end

function measure(expected_count, q, surface, method, countfn, setup_seconds, table_bytes)
    KA.synchronize(BACKEND)
    timed_samples(countfn, q, surface, method, expected_count, setup_seconds, table_bytes)
end

function table_bytes(t::PointCounting.ZechLeaderTable)
    sizeof(eltype(t.field_table.zech_table)) * length(t.field_table.zech_table) +
    sizeof(eltype(t.leaders)) * length(t.leaders) +
    sizeof(eltype(t.leader_sizes)) * length(t.leader_sizes) +
    sizeof(eltype(t.leader_steps)) * length(t.leader_steps) +
    sizeof(eltype(t.leader_reps)) * length(t.leader_reps) +
    sizeof(eltype(t.trace_bits)) * length(t.trace_bits)
end

function table_bytes(t::PointCounting.ZechCachedTable)
    sizeof(eltype(t.field_table.zech_table)) * length(t.field_table.zech_table) +
    sizeof(eltype(t.case1_log)) * length(t.case1_log) +
    sizeof(eltype(t.case3b_log)) * length(t.case3b_log) +
    sizeof(eltype(t.leaders)) * length(t.leaders) +
    sizeof(eltype(t.leader_sizes)) * length(t.leader_sizes) +
    sizeof(eltype(t.leader_steps)) * length(t.leader_steps) +
    sizeof(eltype(t.leader_reps)) * length(t.leader_reps)
end

function table_bytes(t::PointCounting.Deg4CachedTable)
    table_bytes(t.leader) + sizeof(eltype(t.table2d)) * length(t.table2d) +
    sizeof(eltype(t.cbrt_log)) * length(t.cbrt_log)
end

function elapsed_table(f)
    started = time_ns()
    value = f()
    value, (time_ns() - started) / 1e9
end

function measure_cubic_convenience_setup(f, K, q, surface, expected_count)
    selected, table_setup_seconds = elapsed_table(() ->
        PointCounting._generate_dispatch_tables(
            f, q; cubic=:ztrace, quartic=:deg4table, backend=BACKEND))
    selected.quartic === nothing || error("cubic convenience call selected a quartic table")
    selected.cubic isa PointCounting.ZechLeaderTable ||
        error("default Metal cubic fallback did not select a ZechLeaderTable")
    stored_bytes = table_bytes(selected.cubic)

    warm_count = PointCounting.naive_point_count(f, K; backend=BACKEND)
    warm_count == expected_count || error("convenience count mismatch for $surface at q=$q")

    samples_seconds = Float64[]
    host_bytes = Int[]
    for _ in 1:SAMPLES
        timed = @timed PointCounting.naive_point_count(f, K; backend=BACKEND)
        timed.value == expected_count || error("convenience count mismatch for $surface at q=$q")
        push!(samples_seconds, timed.time)
        push!(host_bytes, timed.bytes)
    end
    sorted = sort(samples_seconds)
    middle = length(sorted) ÷ 2
    median_seconds = isodd(length(sorted)) ? sorted[middle + 1] :
                     (sorted[middle] + sorted[middle + 1]) / 2
    row = [JULIA_VERSION, KA_VERSION, METAL_VERSION, DEVICE, q, surface,
           "ztrace", "deg4table", expected_count, "none", table_setup_seconds,
           stored_bytes, join(samples_seconds, ";"), minimum(samples_seconds),
           median_seconds, maximum(host_bytes)]
    open(CONVENIENCE_RESULT_PATH, "a") do io
        println(io, join(csv_cell.(row), ","))
    end
    println("q=$q $surface convenience count=$expected_count " *
            "quartic_table=none table_setup_seconds=$table_setup_seconds " *
            "end_to_end_samples_seconds=$(join(samples_seconds, ';'))")
end

function seeded_surface(w, x, y, z, seed; include_w4)
    Random.seed!(seed)
    f = zero(w)
    vars = (w, x, y, z)
    for ew in 0:4, ex in 0:4, ey in 0:4, ez in 0:4
        ew + ex + ey + ez == 4 || continue
        (!include_w4 && ew == 4) && continue
        c = rand(0:2)
        c == 0 && continue
        f += c * w^ew * x^ex * y^ey * z^ez
    end
    if include_w4
        for (j, v) in enumerate(vars)
            exponents = ntuple(i -> i == j ? 4 : 0, 4)
            iszero(coeff(f, collect(exponents))) && (f += v^4)
        end
    end
    f
end

open(RESULT_PATH, "w") do io
    println(io, "julia,kernelabstractions,metal,device,degree,surface,method,count,table_setup_seconds,table_storage_bytes,samples_ns,min_ns,median_ns,host_memory_bytes,host_allocations")
end
open(CONVENIENCE_RESULT_PATH, "w") do io
    println(io, "julia,kernelabstractions,metal,device,degree,surface,cubic_method,quartic_selector,count,quartic_table,table_setup_seconds,table_storage_bytes,end_to_end_samples_seconds,min_seconds,median_seconds,host_memory_bytes")
end

println("Metal matched-input benchmark")
println("Julia $JULIA_VERSION; KernelAbstractions $KA_VERSION; Metal.jl $METAL_VERSION")
println("Device: $DEVICE")
println("Samples: $SAMPLES; each sample uses evals=1; result file: $RESULT_PATH")

P = 3
R, (w, x, y, z) = polynomial_ring(GF(P), 4)
depressed = w^3*x + w*x^3 + w*y^2*z + x^4 + y^4 + z^4 + x*y*z^2
quartic_structured = w^4 + 2*x^4 + y^4 + z^4 + w*x*y*z + x^2*y^2

for q in (8, 10, 11)
    generic = seeded_surface(w, x, y, z, 0x706f696e74 + q; include_w4=false)
    K = GF(P^q)
    ztrace_table, ztrace_setup = elapsed_table(() -> PointCounting.generate_zech_leader_table(q; backend=BACKEND))
    zech_table, zech_setup = elapsed_table(() -> PointCounting.generate_zech_table(q; backend=BACKEND))

    for (surface, f) in (("seeded-generic-cubic", generic), ("depressed-cubic", depressed))
        ztrace_count = PointCounting.ztrace_naive_point_count(f, K, ztrace_table; backend=BACKEND)
        zech_count = PointCounting.zech_naive_point_count(f, K, zech_table; backend=BACKEND)
        ztrace_count == zech_count || error("cubic methods disagree at q=$q, surface=$surface")
        measure(ztrace_count, q, surface, "ztrace", () -> PointCounting.ztrace_naive_point_count(f, K, ztrace_table; backend=BACKEND),
                ztrace_setup, table_bytes(ztrace_table))
        measure(zech_count, q, surface, "zech", () -> PointCounting.zech_naive_point_count(f, K, zech_table; backend=BACKEND),
                zech_setup, table_bytes(zech_table))
        if q == 8 && surface == "seeded-generic-cubic"
            measure_cubic_convenience_setup(f, K, q, surface, ztrace_count)
        end
    end
end

q = 8
K = GF(P^q)
deg4_table, deg4_setup = elapsed_table(() -> PointCounting.generate_deg4_table(q; backend=BACKEND))
gcd_table, gcd_setup = elapsed_table(() -> PointCounting.generate_zech_table(q; backend=BACKEND))
quartic_generic = seeded_surface(w, x, y, z, 0x7175617274 + q; include_w4=true)

for (surface, f) in (("seeded-generic-quartic", quartic_generic),
                     ("structured-quartic", quartic_structured))
    deg4_count = PointCounting.deg4table_naive_point_count(f, K, deg4_table; backend=BACKEND)
    gcd_count = PointCounting.zech_naive_point_count_deg4(f, K, gcd_table; backend=BACKEND)
    deg4_count == gcd_count || error("quartic methods disagree at q=$q, surface=$surface")
    measure(deg4_count, q, surface, "deg4-table", () -> PointCounting.deg4table_naive_point_count(f, K, deg4_table; backend=BACKEND),
            deg4_setup, table_bytes(deg4_table))
    measure(gcd_count, q, surface, "zech-frob-gcd", () -> PointCounting.zech_naive_point_count_deg4(f, K, gcd_table; backend=BACKEND),
            gcd_setup, table_bytes(gcd_table))
end
