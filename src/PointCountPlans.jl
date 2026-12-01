abstract type _PointCountPlan{Family} end

struct _PlanDegree{G,T,S,B}
    geometry::G
    tables::T
    scalar::Val{S}
    bulk::B
end

"""
    CubicPointCountPlan

Reusable point-counting data for surfaces of degree at most three in the
first variable `w`. Construct with [`prepare_cubic_plan`](@ref).
"""
struct CubicPointCountPlan{B<:KernelAbstractions.Backend} <: _PointCountPlan{:cubic}
    backend::B
    degrees::UnitRange{Int}
    prepared::Vector{_PlanDegree}
end

"""
    QuarticPointCountPlan

Reusable point-counting data for surfaces with a nonzero `w^4` term, where
`w` is the first variable. Construct with [`prepare_quartic_plan`](@ref).
"""
struct QuarticPointCountPlan{B<:KernelAbstractions.Backend} <: _PointCountPlan{:quartic}
    backend::B
    degrees::UnitRange{Int}
    prepared::Vector{_PlanDegree}
end

const _PlanDegrees = Union{Integer,AbstractRange{<:Integer}}

"""
    prepare_cubic_plan(degrees; scalar=:auto, bulk=:auto, backend)

Prepare one extension degree or a nonempty consecutive integer range. Set
`scalar` and `bulk` independently to `:ztrace` (through degree 13) or
`:zech` (through degree 11). `:auto` selects `:ztrace` for every degree.
The default backend follows [`naive_point_count`](@ref). Prepared batch
calls require a functional Metal or CUDA backend.
"""
function prepare_cubic_plan(degrees::_PlanDegrees; scalar::Symbol=:auto,
                            bulk::Symbol=:auto, backend=_default_backend())
    requested, prepared = _prepare_plan_degrees(Val(:cubic), degrees, scalar, bulk, backend)
    CubicPointCountPlan(backend, requested, prepared)
end

"""
    prepare_quartic_plan(degrees; scalar=:auto, bulk=:auto, backend)

Prepare one extension degree or a nonempty consecutive integer range. Set
`scalar` and `bulk` independently to `:gcd` (through degree 11) or
`:deg4table` (through degree 9). With `:auto`, scalar calls use `:gcd`.
Prepared bulk calls use `:deg4table` on Metal through degree 9 and `:gcd`
otherwise. The `:deg4table` choice builds a quadratic-size lookup table.
The default backend follows [`naive_point_count`](@ref). Prepared batch
calls require a functional Metal or CUDA backend.
"""
function prepare_quartic_plan(degrees::_PlanDegrees; scalar::Symbol=:auto,
                              bulk::Symbol=:auto, backend=_default_backend())
    requested, prepared = _prepare_plan_degrees(Val(:quartic), degrees, scalar, bulk, backend)
    QuarticPointCountPlan(backend, requested, prepared)
end

function _plan_degrees(n::Integer)
    q = _validate_batch_degree(n)
    q:q
end

_plan_degrees(degrees::AbstractRange{<:Integer}) = _validate_batch_degrees(degrees)

function _prepare_plan_degrees(family, degrees, scalar, bulk, backend)
    requested = _plan_degrees(degrees)
    backend isa KernelAbstractions.Backend && KernelAbstractions.functional(backend) ||
        throw(ArgumentError("point-count plans require a functional backend"))
    methods = [(_plan_method(family, q, scalar), _plan_bulk_method(family, q, bulk, backend))
               for q in requested]
    prepared = _PlanDegree[_prepare_plan_degree(family, q, s, b, backend)
                           for (q, (s, b)) in zip(requested, methods)]
    requested, prepared
end

_plan_bulk_method(family, q, method, backend) = _plan_method(family, q, method)

function _plan_bulk_method(family::Val{:quartic}, q, method, backend)
    if method === :auto && q <= DEG4_TABLE_MAX_Q && _is_metal_backend(backend)
        return :deg4table
    end
    _plan_method(family, q, method)
end

function _plan_method(::Val{:cubic}, q, method)
    method in (:auto, :ztrace) && return :ztrace
    method == :zech || throw(ArgumentError("cubic methods must be :auto, :ztrace, or :zech"))
    q <= MAX_Q || throw(ArgumentError("cubic method :zech supports extension degrees through $MAX_Q"))
    :zech
end

function _plan_method(::Val{:quartic}, q, method)
    method == :auto && (method = :gcd)
    if method == :gcd
        q <= MAX_Q || throw(ArgumentError("quartic method :gcd supports extension degrees through $MAX_Q"))
    elseif method == :deg4table
        q <= DEG4_TABLE_MAX_Q ||
            throw(ArgumentError("quartic method :deg4table supports extension degrees through $DEG4_TABLE_MAX_Q"))
    else
        throw(ArgumentError("quartic methods must be :auto, :gcd, or :deg4table"))
    end
    method
end

function _prepare_plan_degree(::Val{:cubic}, q, scalar, bulk, backend)
    wants_leader = :ztrace in (scalar, bulk)
    wants_zech = :zech in (scalar, bulk)
    leader, zech = _prepare_zech_tables(q, backend; wants_leader, wants_zech)
    scalar_table = scalar == :ztrace ? leader : zech
    bulk_table = bulk == :ztrace ? leader : zech
    tables = PointCountTable(q, scalar_table, nothing, backend)
    _PlanDegree(_batch_geometry(q, bulk_table, backend), tables, Val(scalar),
                _BatchMethod(Val(bulk), bulk_table))
end

function _prepare_plan_degree(::Val{:quartic}, q, scalar, bulk, backend)
    wants_leader = :deg4table in (scalar, bulk)
    wants_zech = scalar == :gcd
    leader, zech = _prepare_zech_tables(q, backend; wants_leader, wants_zech)
    deg4 = wants_leader ? _generate_deg4_table(leader, backend) : nothing
    scalar_table = scalar == :deg4table ? deg4 : zech
    # The bulk GCD method uses the field and leaders but has no case lookups.
    method = bulk == :deg4table ? _BatchMethod(Val(:table), deg4) :
             _BatchMethod(Val(:gcd), wants_zech ? zech : leader)
    tables = PointCountTable(q, nothing, scalar_table, backend)
    _PlanDegree(_batch_geometry(q, method.table, backend), tables, Val(scalar), method)
end

function _pack_family_surface(f, ::Val{Family}) where Family
    packed, has_w4 = _pack_projective_surface(f)
    if Family === :cubic
        has_w4 && throw(ArgumentError("a cubic plan requires a zero w^4 coefficient in the supplied coordinates"))
    else
        has_w4 || throw(ArgumentError("a quartic plan requires a nonzero w^4 coefficient in the supplied coordinates"))
    end
    packed
end

"""
    PackedPointCountSurfaces
    PackedPointCountSurfaces(surfaces, plan)

A batch packed and validated by [`pack_point_count_surfaces`](@ref).
The packed data can be used across degrees and plans of the same family.
Treat its internal storage as read-only.
"""
struct PackedPointCountSurfaces{Family}
    packed::Vector{_PackedSurface}

    function PackedPointCountSurfaces(surfaces::Union{AbstractVector,Tuple},
                                      plan::_PointCountPlan{Family}) where Family
        packed = Vector{_PackedSurface}(undef, length(surfaces))
        for (i, polynomial) in enumerate(surfaces)
            packed[i] = _pack_family_surface(polynomial, Val(Family))
        end
        new{Family}(packed)
    end
end

"""
    pack_point_count_surfaces(surfaces, plan)

Validate and pack a vector or tuple for repeated calls to [`batch_point_count`](@ref)
or [`batch_point_counts`](@ref).
Each surface must be homogeneous of total degree at most four in four variables,
with coefficients in or lifting to F₃. The first variable is `w`. The zero
polynomial is allowed with a cubic plan.
"""
pack_point_count_surfaces(surfaces, plan::_PointCountPlan) = PackedPointCountSurfaces(surfaces, plan)

_packed_surfaces(surfaces::Union{AbstractVector,Tuple}, plan) =
    pack_point_count_surfaces(surfaces, plan).packed

function _packed_surfaces(surfaces::PackedPointCountSurfaces{Input},
                          plan::_PointCountPlan{Family}) where {Input,Family}
    Input === Family || throw(ArgumentError("packed surfaces are for a $Input plan, got a $Family plan"))
    surfaces.packed
end

function _plan_degree(n::Integer, plan::_PointCountPlan, backend)
    q = _validate_batch_degree(n)
    q in plan.degrees || throw(ArgumentError("degree $q is outside prepared degrees $(plan.degrees)"))
    _require_plan_backend(plan, backend)
    plan.prepared[q - first(plan.degrees) + 1]
end

function _require_plan_backend(plan, backend)
    backend == plan.backend || throw(ArgumentError("requested backend does not match the point-count plan"))
    if _is_cuda_backend(backend)
        CUDA.device(first(plan.prepared).geometry.powers) == CUDA.device() ||
            throw(ArgumentError("active CUDA device does not match the point-count plan"))
    end
end

"""
    naive_point_count(f, n::Integer, plan; backend=plan.backend)
    naive_point_count(f, K::FqField, plan; backend=plan.backend)

Count a surface with the prepared scalar method over F_(3^n). An explicit
characteristic-three field `K` selects its extension degree. The surface must
satisfy the plan's family contract in its supplied coordinates.
"""
function naive_point_count(f::MPolyRingElem, n::Integer, plan::_PointCountPlan{Family};
                           backend=plan.backend) where Family
    data = _plan_degree(n, plan, backend)
    packed = _pack_family_surface(f, Val(Family))
    _count_plan_scalar(packed, data, Val(Family), backend)
end

naive_point_count(f::MPolyRingElem, K::FqField, plan::_PointCountPlan; kwargs...) =
    naive_point_count(f, _counting_field_degree(K), plan; kwargs...)

_scalar_counter(::Val{:ztrace}) = _ztrace_scalar_count
_scalar_counter(::Val{:zech}) = _zech_scalar_count
_scalar_counter(::Val{:gcd}) = _gcd_scalar_count
_scalar_counter(::Val{:deg4table}) = _deg4table_scalar_count

function _count_plan_scalar(packed, data::_PlanDegree, ::Val{Family}, backend) where Family
    t = Family === :cubic ? data.tables.cubic : data.tables.quartic
    _require_table_backend(backend, t)
    geometry = data.geometry
    _scalar_counter(data.scalar)(packed.coeffs, packed.exps, packed.n_terms,
                                  geometry.field, geometry.q, geometry.qn, t, backend)
end

"""
    batch_point_count(surfaces, n::Integer, plan; backend=plan.backend, chunk_size=32)
    batch_point_count(surfaces, K::FqField, plan; backend=plan.backend, chunk_size=32)

Count the surfaces over F_(3^n) using the prepared bulk method. Return a
`Vector{Int64}` in input order, preserving repeated surfaces. Provide a vector
or tuple of polynomials in the plan's family or reuse [`PackedPointCountSurfaces`](@ref).
`chunk_size` bounds the number of surfaces per launch, subject to the scratch
memory budget and launch limits. Prepared batch calls require a functional
Metal or CUDA backend.
"""
function batch_point_count(surfaces::Union{AbstractVector,Tuple,PackedPointCountSurfaces},
                           n::Integer, plan::_PointCountPlan; backend=plan.backend,
                           chunk_size::Integer=DEFAULT_BATCH_CHUNK_SIZE)
    data = _plan_degree(n, plan, backend)
    _validate_plan_batch_options(backend, chunk_size)
    packed = _packed_surfaces(surfaces, plan)
    result = Vector{Int64}(undef, length(packed))
    _count_plan_batch!(result, packed, data, backend, chunk_size)
    result
end

batch_point_count(surfaces::Union{AbstractVector,Tuple,PackedPointCountSurfaces},
                  K::FqField, plan::_PointCountPlan; kwargs...) =
    batch_point_count(surfaces, _counting_field_degree(K), plan; kwargs...)

"""
    batch_point_counts(surfaces, degrees::AbstractRange, plan; backend=plan.backend, chunk_size=32)
    batch_point_counts(surfaces, n::Integer, plan; backend=plan.backend, chunk_size=32)

Count a block of surfaces at every degree in a nonempty consecutive range.
An integer `n` requests degrees `1:n`. The plan must cover the full range.
Return a `Matrix{Int64}` with one row per input surface and one column per
degree. An empty block has zero rows. Raw inputs are validated and packed
once per call. Reuse the plan for each block, or pass a
[`PackedPointCountSurfaces`](@ref) to reuse the packing across calls.
"""
function batch_point_counts(surfaces::Union{AbstractVector,Tuple,PackedPointCountSurfaces},
                            degrees::AbstractRange{<:Integer}, plan::_PointCountPlan;
                            backend=plan.backend, chunk_size::Integer=DEFAULT_BATCH_CHUNK_SIZE)
    requested = _validate_batch_degrees(degrees)
    first(requested) in plan.degrees && last(requested) in plan.degrees ||
        throw(ArgumentError("requested degrees $requested are outside prepared degrees $(plan.degrees)"))
    _require_plan_backend(plan, backend)
    _validate_plan_batch_options(backend, chunk_size)

    packed = _packed_surfaces(surfaces, plan)
    result = Matrix{Int64}(undef, length(packed), length(requested))
    for (column, q) in enumerate(requested)
        data = plan.prepared[q - first(plan.degrees) + 1]
        _count_plan_batch!(view(result, :, column), packed, data, backend, chunk_size)
    end
    result
end

batch_point_counts(surfaces::Union{AbstractVector,Tuple,PackedPointCountSurfaces},
                   n::Integer, plan::_PointCountPlan; kwargs...) =
    batch_point_counts(surfaces, 1:_validate_batch_degree(n), plan; kwargs...)

function _validate_plan_batch_options(backend, chunk_size)
    (_is_metal_backend(backend) || _is_cuda_backend(backend)) &&
        KernelAbstractions.functional(backend) ||
        throw(ArgumentError("prepared batch point counting requires a functional Metal or CUDA backend"))
    chunk_size > 0 || throw(ArgumentError("chunk_size must be positive"))
end

function _count_plan_batch!(dest, packed, data::_PlanDegree, backend, chunk_size)
    _count_batch_chunks!(dest, packed, eachindex(packed), data.bulk, data.geometry, backend, chunk_size)
end
