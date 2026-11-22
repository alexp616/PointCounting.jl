# Backend selection and exact host-side reduction shared by the portable kernels.
const KA_COUNT_WORKGROUP_SIZE = 128
const KA_COUNT_MAX_WORKGROUPS = 65_535
const MAX_EXACT_POINT_COUNT_DEGREE = 13

function _validate_point_count_degree(q::Int)
    1 <= q <= MAX_EXACT_POINT_COUNT_DEGREE ||
        throw(ArgumentError("extension degree $q is outside the exact Int64 counting range 1:$MAX_EXACT_POINT_COUNT_DEGREE"))
    nothing
end

function _load_metal_module()
    isdefined(@__MODULE__, :Metal) && return getfield(@__MODULE__, :Metal)
    Base.find_package("Metal") === nothing && return nothing
    try
        Base.eval(@__MODULE__, :(import Metal))
        getfield(@__MODULE__, :Metal)
    catch
        nothing
    end
end

function _metal_backend()
    metal = _load_metal_module()
    metal === nothing && return nothing
    try
        getfield(metal, :MetalBackend)()
    catch
        nothing
    end
end

function _is_metal_backend(backend)
    metal = _load_metal_module()
    metal === nothing && return false
    backend_type = getfield(metal, :MetalBackend)
    backend isa backend_type
end

function _default_backend()
    CUDA.functional() && return CUDA.CUDABackend()
    metal_backend = _metal_backend()
    metal_backend !== nothing && KernelAbstractions.functional(metal_backend) && return metal_backend
    KernelAbstractions.CPU()
end

_is_cuda_backend(backend) = backend isa CUDA.CUDABackend

_backend_copy(backend, xs::AbstractArray) = KernelAbstractions.adapt(backend, Array(xs))

function _launch_ka_count(kernel, backend, total_items::Integer, args...)
    total_items <= 0 && return Int64(0)
    groups = Int(min(cld(total_items, KA_COUNT_WORKGROUP_SIZE), KA_COUNT_MAX_WORKGROUPS))
    ndrange = groups * KA_COUNT_WORKGROUP_SIZE
    partials = KernelAbstractions.zeros(backend, Int64, (groups,))
    kernel(backend, KA_COUNT_WORKGROUP_SIZE)(partials, args...; ndrange=ndrange)
    KernelAbstractions.synchronize(backend)

    total = Int64(0)
    for partial in Array(partials)
        total = Base.checked_add(total, Int64(partial))
    end
    total
end

function _launch_ka_y_coefficients(kernel, n_coefficients::Int,
                                   backend, f_coeffs, f_exps,
                                   n_terms::Int32, zech_table, leaders,
                                   half_order::Int32, order::Int32,
                                   n_leaders::Int64)
    coefficients = KernelAbstractions.zeros(
        backend, Int32, (Int(n_leaders), n_coefficients))
    n_leaders <= 0 && return coefficients

    groups = Int(min(cld(n_leaders, KA_COUNT_WORKGROUP_SIZE),
                     KA_COUNT_MAX_WORKGROUPS))
    ndrange = groups * KA_COUNT_WORKGROUP_SIZE
    kernel(backend, KA_COUNT_WORKGROUP_SIZE)(
        coefficients, f_coeffs, f_exps, n_terms, zech_table, leaders,
        half_order, order, n_leaders; ndrange=ndrange)
    KernelAbstractions.synchronize(backend)
    coefficients
end

_prepare_zech_cubic_y_coefficients(backend, f_coeffs, f_exps, n_terms,
                                   zech_table, leaders, half_order, order,
                                   n_leaders) =
    _launch_ka_y_coefficients(ka_zech_cubic_y_coefficients_kernel!, 14,
                              backend, f_coeffs, f_exps, n_terms, zech_table,
                              leaders, half_order, order, n_leaders)

_prepare_zech_quartic_y_coefficients(backend, f_coeffs, f_exps, n_terms,
                                     zech_table, leaders, half_order, order,
                                     n_leaders) =
    _launch_ka_y_coefficients(ka_zech_quartic_y_coefficients_kernel!, 15,
                              backend, f_coeffs, f_exps, n_terms, zech_table,
                              leaders, half_order, order, n_leaders)

_checked_count_add(a::Integer, b::Integer) = Base.checked_add(Int64(a), Int64(b))
