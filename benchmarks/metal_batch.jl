# Synchronized prepared-table benchmarks. See benchmarks/README.md.
using PointCounting
using Oscar
using Random
using SHA
using Metal

const PC = PointCounting
const KA = PC.KernelAbstractions
const BACKEND = Metal.MetalBackend()
const ROOT = realpath(joinpath(@__DIR__, ".."))
const PROJECT = realpath(Base.active_project())
const MANIFEST = joinpath(dirname(PROJECT), "Manifest.toml")
const EXTENSION = Base.get_extension(PC, :PointCountingMetalExt)
sha_file(path) = bytes2hex(sha256(read(path)))

@assert KA.functional(BACKEND)
@assert PROJECT == realpath(joinpath(ROOT, "test", "Project.toml"))
@assert realpath(pathof(PC)) == realpath(joinpath(ROOT, "src", "PointCounting.jl"))
@assert realpath(pathof(EXTENSION)) == realpath(joinpath(ROOT, "ext", "PointCountingMetalExt.jl"))

function print_provenance()
    println("source_commit=", readchomp(`git -C $ROOT rev-parse HEAD`))
    dirty = readchomp(`git -C $ROOT status --porcelain -- Project.toml src ext test benchmarks/metal_batch.jl`)
    println("scoped_status=", isempty(dirty) ? "clean" : repr(dirty))
    println("script_sha256=", sha_file(@__FILE__))
    println("julia=", VERSION)
    println("julia_image=", unsafe_string(Base.JLOptions().image_file))
    for module_ in (KA, Metal, Oscar, PC.CUDA, PC.GaloisFields)
        println(nameof(module_), "=", Base.pkgversion(module_), " ", pathof(module_))
    end
    println("device=", String(Metal.device().name))
    println("cuda_functional=", PC.CUDA.functional())
    println("project=", PROJECT, " sha256=", sha_file(PROJECT))
    println("manifest=", MANIFEST, " sha256=", sha_file(MANIFEST))
    println("source=", pathof(PC), " extension=", pathof(EXTENSION))
end

# Match the inputs and TaskLocalRNG seeding of metal_matched.jl.
function seeded_surface(vars, seed; quartic)
    Random.seed!(seed)
    w, x, y, z = vars
    f = zero(w)
    for ew in 0:4, ex in 0:4, ey in 0:4, ez in 0:4
        ew + ex + ey + ez == 4 || continue
        !quartic && ew == 4 && continue
        c = rand(0:2)
        iszero(c) && continue
        f += c * w^ew * x^ex * y^ey * z^ez
    end
    if quartic
        for (j, v) in enumerate(vars)
            powers = [i == j ? 4 : 0 for i in 1:4]
            iszero(coeff(f, powers)) && (f += v^4)
        end
    end
    f
end

function timed_call(f)
    KA.synchronize(BACKEND)
    started = time_ns()
    result = f()
    KA.synchronize(BACKEND)
    result, (time_ns() - started) / 1e9
end

function timed_setup(q, cubic, quartic)
    println("SETUP_START,$q,$cubic,$quartic")
    flush(stdout)
    setup, seconds = timed_call(() -> prepare_point_count_batch(q; backend=BACKEND, cubic, quartic))
    println("SETUP,$q,$cubic,$quartic,$seconds")
    flush(stdout)
    setup
end

function matched_case(q, name, surfaces, setup, tables, cubic, quartic;
                      chunks=(32,), samples=3)
    field = GF(3^q)
    scalar() = [naive_point_count(f, field, tables; cubic, quartic) for f in surfaces]
    batched(chunk) = batch_point_count(surfaces, q, setup; chunk_size=chunk)
    expected = scalar()
    for chunk in chunks
        batched(chunk) == expected || error("warmup mismatch for $name at degree $q")
    end
    n = length(surfaces)
    println("CASE,$q,$name,$cubic,$quartic,$n,", join(expected, ';'))
    for sample in 1:samples
        if isodd(sample)
            record_sample(scalar, expected, q, name, cubic, quartic, n, "scalar", 0, sample)
        end
        for chunk in chunks
            record_sample(() -> batched(chunk), expected, q, name, cubic, quartic,
                          n, "batch", chunk, sample)
        end
        if iseven(sample)
            record_sample(scalar, expected, q, name, cubic, quartic, n, "scalar", 0, sample)
        end
    end
    flush(stdout)
    expected
end

function record_sample(f, expected, q, name, cubic, quartic, n, mode, chunk, sample)
    result, seconds = timed_call(f)
    result == expected || error("sample mismatch for $name at degree $q")
    println("COUNT,$q,$name,$cubic,$quartic,$n,$mode,$chunk,$sample,$seconds,$(seconds / n),$(n / seconds)")
end

alternating(a, b, n) = [isodd(i) ? a : b for i in 1:n]

function paired_cubic_case(q, name, surfaces, expected, methods)
    for (setup, _, _, _) in methods
        @assert batch_point_count(surfaces, q, setup) == expected
    end
    for sample in 1:7
        for (setup, _, cubic, quartic) in (isodd(sample) ? methods : reverse(methods))
            batched() = batch_point_count(surfaces, q, setup)
            record_sample(batched, expected, q, name, cubic, quartic,
                          length(surfaces), "batch", 32, sample)
        end
    end
    flush(stdout)
end

function benchmark_degree(q, vars)
    w, x, y, z = vars
    seed = 0x706f696e74 + q
    generic = seeded_surface(vars, seed; quartic=false)
    depressed = w^3*x + w*x^3 + w*y^2*z + x^4 + y^4 + z^4 + x*y*z^2
    include_quartic = q in (2, 8)
    trace = timed_setup(q, :ztrace, include_quartic ? :deg4table : :none)
    zech = timed_setup(q, :zech, include_quartic ? :gcd : :none)
    trace_data = only(trace.prepared)
    zech_data = only(zech.prepared)
    trace_tables = PointCountTable(q, trace_data.cubic.table,
                                   include_quartic ? trace_data.quartic.table : nothing, BACKEND)
    zech_tables = PointCountTable(q, zech_data.cubic.table,
                                  include_quartic ? zech_data.quartic.table : nothing, BACKEND)
    methods = ((trace, trace_tables, :ztrace, :deg4table),
               (zech, zech_tables, :zech, :gcd))

    if q != 2
        for (name, surface) in (("seeded-generic-cubic", generic), ("depressed-cubic", depressed))
            counts = [matched_case(q, name, [surface], setup, tables, c, r)
                      for (setup, tables, c, r) in methods]
            @assert counts[1] == counts[2]
        end
    end

    if q == 8 || q == 10
        for n in (q == 8 ? (4, 16, 32) : (4,))
            chunks = n == 32 ? (4, 16, 32) : (32,)
            counts = [matched_case(q, "cubic-mix", alternating(generic, depressed, n),
                                   setup, tables, c, r; chunks)
                      for (setup, tables, c, r) in methods]
            @assert counts[1] == counts[2]
        end
    end

    if q == 8
        auto_cubic = timed_setup(q, :auto, :none)
        field = GF(3^q)
        reference = [naive_point_count(f, field, trace_tables; cubic=:ztrace)
                     for f in (generic, depressed)]
        @assert batch_point_count([generic, depressed], q, auto_cubic) == reference
        expected = reference[1]
        convenience() = naive_point_count(generic, field; backend=BACKEND)
        convenience() == expected || error("convenience count mismatch at degree 8")
        for sample in 1:3
            record_sample(convenience, expected, q, "seeded-generic-cubic", :ztrace, :gcd,
                          1, "scalar_with_setup", 0, sample)
        end
        for n in (4, 16, 32)
            paired_cubic_case(q, "paired-cubic-mix", alternating(generic, depressed, n),
                              repeat(reference, n ÷ 2), methods)
        end
        paired_cubic_case(q, "paired-seeded-cubic", fill(generic, 32), fill(reference[1], 32), methods)
        paired_cubic_case(q, "paired-depressed-cubic", fill(depressed, 32), fill(reference[2], 32), methods)
    end

    if include_quartic
        quartic = seeded_surface(vars, 0x7175617274 + q; quartic=true)
        structured = w^4 + 2*x^4 + y^4 + z^4 + w*x*y*z + x^2*y^2
        if q == 8
            for (name, surface) in (("seeded-generic-quartic", quartic), ("structured-quartic", structured))
                counts = [matched_case(q, name, [surface], setup, tables, c, r)
                          for (setup, tables, c, r) in methods]
                @assert counts[1] == counts[2]
            end
            for n in (4, 16, 32)
                chunks = n == 32 ? (4, 16, 32) : (32,)
                counts = [matched_case(q, "quartic-mix", alternating(quartic, structured, n),
                                       setup, tables, c, r; chunks)
                          for (setup, tables, c, r) in methods]
                @assert counts[1] == counts[2]
            end
        end
        n = q == 2 ? 64 : 16
        cycle = (generic, quartic, depressed, structured)
        mixed = [cycle[mod1(i, length(cycle))] for i in 1:n]
        chunks = q == 2 ? (4, 16, 32, 64) : (32,)
        counts = [matched_case(q, "mixed-cubic-quartic", mixed, setup, tables, c, r; chunks)
                  for (setup, tables, c, r) in methods]
        @assert counts[1] == counts[2]
    end

    if q == 11
        # The first held-out input has zero x^4, so the dispatch swaps x into w.
        held_depressed = w^4 + 2*y^4 + z^4 + x^3*y + x*w*y*z + x*y*z^2 + w^2*y*z
        held_quadratic = seeded_surface(vars, seed + 0x100; quartic=false)
        @assert !PC._prepare_batch_surface(held_depressed).quadratic_in_w
        @assert PC._prepare_batch_surface(generic).quadratic_in_w
        @assert PC._prepare_batch_surface(held_quadratic).quadratic_in_w
        for (name, surfaces) in (("depressed-cubic-pair", [depressed, held_depressed]),
                                 ("quadratic-cubic-pair", [generic, held_quadratic]))
            counts = [matched_case(q, name, surfaces, setup, tables, c, r; samples=2)
                      for (setup, tables, c, r) in methods]
            @assert counts[1] == counts[2]
        end
    end
end

print_provenance()
println("SETUP_COLUMNS,degree,cubic,quartic,seconds")
println("COUNT_COLUMNS,degree,workload,cubic,quartic,surfaces,mode,chunk_size,sample,seconds,seconds_per_surface,surfaces_per_second")
degrees = isempty(ARGS) ? [2, 8, 10, 11] : parse.(Int, ARGS)
all(q -> q in (2, 8, 10, 11), degrees) || error("choose benchmark degrees from 2, 8, 10, 11")
_, vars = polynomial_ring(GF(3), 4)
for q in degrees
    benchmark_degree(q, vars)
end
