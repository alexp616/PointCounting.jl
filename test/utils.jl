using TOML

const POINT_COUNT_FIXTURE_PATH = joinpath(@__DIR__, "fixtures", "point_counts.toml")

function load_point_count_fixtures(path=POINT_COUNT_FIXTURE_PATH)
    data = TOML.parsefile(path)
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

function begin_test_phase(label)
    println("TEST_PHASE_START=$label")
    flush(stdout)
    time_ns()
end

function end_test_phase(label, started)
    seconds = (time_ns() - started) / 1e9
    println("TEST_PHASE_SECONDS=$label,$(round(seconds; digits=3))")
    flush(stdout)
    seconds
end

function point_counting_backend_inventory()
    KA = PointCounting.KernelAbstractions
    backends = Any[]

    cuda_status = try
        if CUDA.functional()
            cuda_backend = CUDA.CUDABackend()
            push!(backends, (label="CUDA", backend=cuda_backend,
                             device=string(CUDA.device())))
            "functional; device=$(CUDA.device())"
        else
            "unavailable; CUDA.functional() returned false on this host"
        end
    catch err
        "unavailable; $(sprint(showerror, err))"
    end

    metal_extension = Base.get_extension(PointCounting, :PointCountingMetalExt)
    metal_module = metal_extension === nothing ? nothing :
                   getfield(metal_extension, :Metal)
    metal_backend = PointCounting._metal_backend()
    metal_status = if metal_backend !== nothing && KA.functional(metal_backend)
        device = string(getfield(metal_module, :device)())
        push!(backends, (label="Metal", backend=metal_backend, device=device))
        "functional; device=$device"
    elseif metal_module === nothing
        "unavailable; optional Metal extension was not activated"
    else
        "unavailable; Metal backend is not functional on this host"
    end

    if Sys.isapple() && Sys.ARCH == :aarch64 &&
       !any(info -> info.label == "Metal", backends)
        error("Metal is required on this Apple Silicon validation host: $metal_status")
    end

    (backends=backends, cuda_status=cuda_status, metal_status=metal_status)
end
