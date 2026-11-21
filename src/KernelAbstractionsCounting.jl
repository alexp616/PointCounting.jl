# Backend selection and exact host-side reduction shared by the portable kernels.
const KA_COUNT_WORKGROUP_SIZE = 128
const KA_COUNT_MAX_WORKGROUPS = 65_535
const MAX_EXACT_POINT_COUNT_DEGREE = 13

function _validate_point_count_degree(q::Int)
    1 <= q <= MAX_EXACT_POINT_COUNT_DEGREE ||
        throw(ArgumentError("extension degree $q is outside the exact Int64 counting range 1:$MAX_EXACT_POINT_COUNT_DEGREE"))
    nothing
end

function _default_backend()
    CUDA.functional() && return CUDA.CUDABackend()
    metal_backend = Metal.MetalBackend()
    KernelAbstractions.functional(metal_backend) && return metal_backend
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

_checked_count_add(a::Integer, b::Integer) = Base.checked_add(Int64(a), Int64(b))
