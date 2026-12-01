# Matched-input Metal comparisons for the two cubic and two quartic methods.
# Tables are built once per field and timed separately. Each timed call includes
# the polynomial upload, counter/partial allocation, launch, synchronization and
# result transfer performed by the public counting method.

using PointCounting
using Oscar
using GaloisFields
using BenchmarkTools
using Random
using SHA
using Metal

const KA = PointCounting.KernelAbstractions
const BACKEND = Metal.MetalBackend()
KA.functional(BACKEND) || error("Metal backend is not functional")
const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))
const ACTIVE_PROJECT = realpath(Base.active_project())
const EXPECTED_TEST_PROJECT = realpath(joinpath(REPO_ROOT, "test", "Project.toml"))
ACTIVE_PROJECT == EXPECTED_TEST_PROJECT ||
    error("run benchmarks with --project=test; active project is $ACTIVE_PROJECT")
const ACTIVE_MANIFEST = joinpath(dirname(ACTIVE_PROJECT), "Manifest.toml")
isfile(ACTIVE_MANIFEST) || error("benchmark test environment is not instantiated")
const TEST_PROJECT_SHA256 = bytes2hex(SHA.sha256(read(ACTIVE_PROJECT)))
const TEST_MANIFEST_SHA256 = bytes2hex(SHA.sha256(read(ACTIVE_MANIFEST)))
const POINTCOUNTING_SOURCE = realpath(pathof(PointCounting))
const EXPECTED_POINTCOUNTING_SOURCE = realpath(joinpath(REPO_ROOT, "src", "PointCounting.jl"))
POINTCOUNTING_SOURCE == EXPECTED_POINTCOUNTING_SOURCE ||
    error("PointCounting loaded from unexpected source: $POINTCOUNTING_SOURCE")
const METAL_EXTENSION = Base.get_extension(PointCounting, :PointCountingMetalExt)
METAL_EXTENSION === nothing && error("PointCountingMetalExt was not activated")
const METAL_EXTENSION_SOURCE = realpath(pathof(METAL_EXTENSION))
const EXPECTED_METAL_EXTENSION_SOURCE = realpath(joinpath(REPO_ROOT, "ext", "PointCountingMetalExt.jl"))
METAL_EXTENSION_SOURCE == EXPECTED_METAL_EXTENSION_SOURCE ||
    error("PointCountingMetalExt loaded from unexpected source: $METAL_EXTENSION_SOURCE")
const DEVICE = string(Metal.device())
const JULIA_VERSION = string(VERSION)
const KA_VERSION = string(Base.pkgversion(KA))
const METAL_VERSION = string(Base.pkgversion(Metal))
const JULIA_IMAGE_POINTER = Base.JLOptions().image_file
const JULIA_IMAGE_FILE = JULIA_IMAGE_POINTER == C_NULL ? "none" :
                         unsafe_string(JULIA_IMAGE_POINTER)
const SOURCE_COMMIT = readchomp(`git -C $REPO_ROOT rev-parse HEAD`)
const BENCHMARK_CASES = Set(split(get(ENV, "POINTCOUNTING_BENCH_CASES", "all"), ','))
const SETUP_ONLY = get(ENV, "POINTCOUNTING_BENCH_SETUP_ONLY", "false") == "true"

function package_source_sha256()
    source_root = joinpath(REPO_ROOT, "src")
    paths = String[joinpath(REPO_ROOT, "Project.toml")]
    for source_directory in (source_root, joinpath(REPO_ROOT, "ext"))
        isdir(source_directory) || continue
        for (directory, _, filenames) in walkdir(source_directory)
            append!(paths, joinpath(directory, filename) for filename in filenames)
        end
    end
    sort!(paths)
    io = IOBuffer()
    for path in paths
        write(io, relpath(path, REPO_ROOT))
        write(io, UInt8(0))
        write(io, read(path))
        write(io, UInt8(0))
    end
    bytes2hex(SHA.sha256(take!(io)))
end

const PACKAGE_SOURCE_SHA256 = package_source_sha256()
const BENCHMARK_SCRIPT_SHA256 = bytes2hex(SHA.sha256(read(@__FILE__)))
const RESULT_PATH = get(ENV, "POINTCOUNTING_BENCH_RESULT_PATH",
                        joinpath(@__DIR__, "metal-matched-results.csv"))
const CONVENIENCE_RESULT_PATH = get(ENV, "POINTCOUNTING_BENCH_CONVENIENCE_RESULT_PATH",
                                   joinpath(@__DIR__, "convenience-setup-results.csv"))
const SAMPLES = parse(Int, get(ENV, "POINTCOUNTING_BENCH_SAMPLES", "3"))

bench_case_selected(q, surface, method) =
    "all" in BENCHMARK_CASES || "q$(q):$(surface):$(method)" in BENCHMARK_CASES

bench_degree_selected(q) =
    "all" in BENCHMARK_CASES || any(case -> startswith(case, "q$(q):"), BENCHMARK_CASES)

function csv_cell(value)
    s = string(value)
    occursin(r"[,\"\n]", s) ? "\"" * replace(s, "\"" => "\"\"") * "\"" : s
end

function timed_samples(countfn, q, surface, seed, method, count, setup_seconds, table_bytes)
    trial = run(@benchmarkable($countfn()) ; samples=SAMPLES, evals=1)
    times = trial.times
    sorted = sort(times)
    middle = length(sorted) ÷ 2
    median_ns = isodd(length(sorted)) ? sorted[middle + 1] : (sorted[middle] + sorted[middle + 1]) / 2
    row = [JULIA_VERSION, KA_VERSION, METAL_VERSION, DEVICE, SOURCE_COMMIT,
           PACKAGE_SOURCE_SHA256, BENCHMARK_SCRIPT_SHA256,
           BENCHMARK_SCRIPT_SHA256, TEST_PROJECT_SHA256, TEST_MANIFEST_SHA256,
           q, surface, seed, method, count,
           setup_seconds, table_bytes, join(times, ";"), minimum(times),
           median_ns, trial.memory, trial.allocs]
    open(RESULT_PATH, "a") do io
        println(io, join(csv_cell.(row), ","))
    end
    println("q=$q $surface seed=$seed $method count=$count " *
            "samples_ns=$(join(times, ';'))")
end

function measure(expected_count, q, surface, seed, method, countfn,
                 setup_seconds, table_bytes)
    KA.synchronize(BACKEND)
    timed_samples(countfn, q, surface, seed, method, expected_count,
                  setup_seconds, table_bytes)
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
            f, q; cubic=:ztrace,
            quartic=PointCounting.DEFAULT_CONVENIENCE_QUARTIC,
            backend=BACKEND))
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
    seed = string(0x706f696e74 + q)
    row = [JULIA_VERSION, KA_VERSION, METAL_VERSION, DEVICE, SOURCE_COMMIT,
           PACKAGE_SOURCE_SHA256, BENCHMARK_SCRIPT_SHA256,
           BENCHMARK_SCRIPT_SHA256, TEST_PROJECT_SHA256, TEST_MANIFEST_SHA256,
           q, surface, seed, "ztrace",
           string(PointCounting.DEFAULT_CONVENIENCE_QUARTIC), expected_count,
           "none", table_setup_seconds, stored_bytes,
           join(samples_seconds, ";"), minimum(samples_seconds), median_seconds,
           maximum(host_bytes)]
    open(CONVENIENCE_RESULT_PATH, "a") do io
        println(io, join(csv_cell.(row), ","))
    end
    println("q=$q $surface seed=$seed convenience count=$expected_count " *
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

if !SETUP_ONLY
    open(RESULT_PATH, "w") do io
        println(io, "julia,kernelabstractions,metal,device,source_commit,package_source_sha256,benchmark_script_sha256,table_setup_script_sha256,test_project_sha256,test_manifest_sha256,degree,surface,seed,method,count,table_setup_seconds,table_storage_bytes,samples_ns,min_ns,median_ns,host_memory_bytes,host_allocations")
    end
    open(CONVENIENCE_RESULT_PATH, "w") do io
        println(io, "julia,kernelabstractions,metal,device,source_commit,package_source_sha256,benchmark_script_sha256,table_setup_script_sha256,test_project_sha256,test_manifest_sha256,degree,surface,seed,cubic_method,quartic_selector,count,quartic_table,table_setup_seconds,table_storage_bytes,end_to_end_samples_seconds,min_seconds,median_seconds,host_memory_bytes")
    end
end

println("Metal matched-input benchmark")
println("Julia $JULIA_VERSION; KernelAbstractions $KA_VERSION; Metal.jl $METAL_VERSION")
println("Active project: $ACTIVE_PROJECT")
println("Test project SHA-256: $TEST_PROJECT_SHA256")
println("Test manifest: $ACTIVE_MANIFEST")
println("Test manifest SHA-256: $TEST_MANIFEST_SHA256")
println("PointCounting source: $POINTCOUNTING_SOURCE")
println("Metal extension source: $METAL_EXTENSION_SOURCE")
println("Julia image: $JULIA_IMAGE_FILE")
println("Device: $DEVICE")
println("Samples: $SAMPLES; each sample uses evals=1; result file: $RESULT_PATH")

if SETUP_ONLY
    q = 8
    for (method, setup) in (
        ("cubic-ztrace", () -> PointCounting.generate_zech_leader_table(q; backend=BACKEND)),
        ("cubic-zech", () -> PointCounting.generate_zech_table(q; backend=BACKEND)),
        ("quartic-deg4table", () -> PointCounting.generate_deg4_table(q; backend=BACKEND)),
        ("quartic-gcd", () -> PointCounting.generate_zech_table(q; backend=BACKEND)),
    )
        table, seconds = elapsed_table(setup)
        println("TABLE_SETUP_REFRESH q=$q method=$method seconds=$seconds " *
                "table_bytes=$(table_bytes(table)) source_commit=$SOURCE_COMMIT " *
                "package_source_sha256=$PACKAGE_SOURCE_SHA256 " *
                "benchmark_script_sha256=$BENCHMARK_SCRIPT_SHA256 " *
                "test_project_sha256=$TEST_PROJECT_SHA256 " *
                "test_manifest_sha256=$TEST_MANIFEST_SHA256")
        flush(stdout)
    end
    exit(0)
end

P = 3
R, (w, x, y, z) = polynomial_ring(GF(P), 4)
depressed = w^3*x + w*x^3 + w*y^2*z + x^4 + y^4 + z^4 + x*y*z^2
quartic_structured = w^4 + 2*x^4 + y^4 + z^4 + w*x*y*z + x^2*y^2

for q in (8, 10, 11)
    bench_degree_selected(q) || continue
    seed = 0x706f696e74 + q
    generic = seeded_surface(w, x, y, z, seed; include_w4=false)
    K = GF(P^q)
    ztrace_table, ztrace_setup = elapsed_table(() -> PointCounting.generate_zech_leader_table(q; backend=BACKEND))
    zech_table, zech_setup = elapsed_table(() -> PointCounting.generate_zech_table(q; backend=BACKEND))

    for (surface, f) in (("seeded-generic-cubic", generic), ("depressed-cubic", depressed))
        do_ztrace = bench_case_selected(q, surface, "ztrace")
        do_zech = bench_case_selected(q, surface, "zech")
        (do_ztrace || do_zech) || continue
        surface_seed = surface == "seeded-generic-cubic" ? string(seed) : "none"
        ztrace_count = PointCounting.ztrace_naive_point_count(f, K, ztrace_table; backend=BACKEND)
        zech_count = PointCounting.zech_naive_point_count(f, K, zech_table; backend=BACKEND)
        ztrace_count == zech_count || error("cubic methods disagree at q=$q, surface=$surface")
        if do_ztrace
            measure(ztrace_count, q, surface, surface_seed, "ztrace", () -> PointCounting.ztrace_naive_point_count(f, K, ztrace_table; backend=BACKEND),
                    ztrace_setup, table_bytes(ztrace_table))
        end
        if do_zech
            measure(zech_count, q, surface, surface_seed, "zech", () -> PointCounting.zech_naive_point_count(f, K, zech_table; backend=BACKEND),
                    zech_setup, table_bytes(zech_table))
        end
        if q == 8 && surface == "seeded-generic-cubic" &&
           ("all" in BENCHMARK_CASES ||
            "q8:seeded-generic-cubic:convenience" in BENCHMARK_CASES)
            measure_cubic_convenience_setup(f, K, q, surface, ztrace_count)
        end
    end
end

quartic_cases_selected = any(
    bench_case_selected(8, surface, method)
    for surface in ("seeded-generic-quartic", "structured-quartic")
    for method in ("deg4-table", "zech-frob-gcd"))

if quartic_cases_selected
    q = 8
    K = GF(P^q)
    deg4_table, deg4_setup = elapsed_table(() -> PointCounting.generate_deg4_table(q; backend=BACKEND))
    gcd_table, gcd_setup = elapsed_table(() -> PointCounting.generate_zech_table(q; backend=BACKEND))
    quartic_generic = seeded_surface(w, x, y, z, 0x7175617274 + q; include_w4=true)
    quartic_seed = string(0x7175617274 + q)

    for (surface, f) in (("seeded-generic-quartic", quartic_generic),
                         ("structured-quartic", quartic_structured))
        do_deg4 = bench_case_selected(q, surface, "deg4-table")
        do_gcd = bench_case_selected(q, surface, "zech-frob-gcd")
        (do_deg4 || do_gcd) || continue
        surface_seed = surface == "seeded-generic-quartic" ? quartic_seed : "none"
        deg4_count = PointCounting.deg4table_naive_point_count(f, K, deg4_table; backend=BACKEND)
        gcd_count = PointCounting.zech_naive_point_count_deg4(f, K, gcd_table; backend=BACKEND)
        deg4_count == gcd_count || error("quartic methods disagree at q=$q, surface=$surface")
        if do_deg4
            measure(deg4_count, q, surface, surface_seed, "deg4-table", () -> PointCounting.deg4table_naive_point_count(f, K, deg4_table; backend=BACKEND),
                    deg4_setup, table_bytes(deg4_table))
        end
        if do_gcd
            measure(gcd_count, q, surface, surface_seed, "zech-frob-gcd", () -> PointCounting.zech_naive_point_count_deg4(f, K, gcd_table; backend=BACKEND),
                    gcd_setup, table_bytes(gcd_table))
        end
    end
end
