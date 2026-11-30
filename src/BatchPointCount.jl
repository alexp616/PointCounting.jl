struct _BatchLayout
    leaders::Int64
    chunks::Int64
    items::Int64
    leader_groups::Int
    count_groups::Int
    max_surfaces::Int
end

struct _BatchMethod{M,T}
    selector::Val{M}
    table::T
end

struct _BatchGeometry{FT,P}
    field::Type{FT}
    q::Int
    qn::Int64
    layout::_BatchLayout
    powers::P
end

struct _BatchDegree{G,C,Q}
    geometry::G
    cubic::C
    quartic::Q
end

"""
    PointCountBatch

Prepared Metal fields, tables, and launch sizes. Construct with
[`prepare_point_count_batch`](@ref) and reuse across calls.
"""
struct PointCountBatch{B<:KernelAbstractions.Backend}
    backend::B
    degrees::UnitRange{Int}
    prepared::Vector{_BatchDegree}
end

const DEFAULT_BATCH_CHUNK_SIZE = 32
const BATCH_SCRATCH_BYTES = 64 * 1024^2

"""
    prepare_point_count_batch(n::Integer; backend, cubic=:auto, quartic=:auto)
    prepare_point_count_batch(degrees::AbstractRange; backend, cubic=:auto, quartic=:auto)

Prepare Metal data for exactly degree `n` or for a nonempty consecutive
integer range. The default backend is the Metal backend when Metal is loaded.
Select `:ztrace`, `:zech`, or `:none` for cubic surfaces and `:deg4table`,
`:gcd`, or `:none` for quartic surfaces, or use `:auto` to choose by degree
and shape. Use `quartic=:none` for a cubic-only setup.
"""
function prepare_point_count_batch(n::Integer; kwargs...)
    _validate_batch_degree(n)
    prepare_point_count_batch(Int(n):Int(n); kwargs...)
end

function prepare_point_count_batch(degrees::AbstractRange{<:Integer};
                                   backend=_metal_backend(),
                                   cubic::Symbol=:auto, quartic::Symbol=:auto)
    requested = _validate_batch_degrees(degrees)
    _is_metal_backend(backend) && KernelAbstractions.functional(backend) ||
        throw(ArgumentError("batch point counting requires a functional Metal backend"))
    cubic in (:auto, :ztrace, :zech, :none) ||
        throw(ArgumentError("cubic must be :auto, :ztrace, :zech, or :none"))
    quartic in (:auto, :deg4table, :gcd, :none) ||
        throw(ArgumentError("quartic must be :auto, :deg4table, :gcd, or :none"))

    methods = [_batch_methods(q, cubic, quartic) for q in requested]
    prepared = _BatchDegree[_prepare_batch_degree(q, c, r, backend)
                            for (q, (c, r)) in zip(requested, methods)]
    PointCountBatch(backend, requested, prepared)
end

function _validate_batch_degree(q::Integer)
    1 <= q <= MAX_EXACT_POINT_COUNT_DEGREE ||
        throw(ArgumentError("extension degree $q is outside the exact Int64 counting range 1:$MAX_EXACT_POINT_COUNT_DEGREE"))
    Int(q)
end

function _validate_batch_degrees(degrees::AbstractRange{<:Integer})
    !isempty(degrees) && step(degrees) == 1 ||
        throw(ArgumentError("batch degrees must be a nonempty consecutive increasing integer range"))
    lo = _validate_batch_degree(first(degrees))
    hi = _validate_batch_degree(last(degrees))
    lo:hi
end

function _batch_methods(q, cubic, quartic)
    if cubic == :auto
        cubic = q == 11 ? :split : :ztrace
    end
    if quartic == :auto
        quartic = q <= DEG4_TABLE_MAX_Q ? :deg4table : q <= MAX_Q ? :gcd : :none
    end
    cubic == :zech && q > MAX_Q &&
        throw(ArgumentError("cubic=:zech supports extension degrees through $MAX_Q"))
    quartic == :gcd && q > MAX_Q &&
        throw(ArgumentError("quartic=:gcd supports extension degrees through $MAX_Q"))
    quartic == :deg4table && q > DEG4_TABLE_MAX_Q &&
        throw(ArgumentError("quartic=:deg4table supports extension degrees through $DEG4_TABLE_MAX_Q"))
    cubic == :none && quartic == :none &&
        throw(ArgumentError("no batch counting method selected for extension degree $q"))
    cubic, quartic
end

function _prepare_batch_degree(q, cubic, quartic, backend)
    wants_zech = cubic == :zech || cubic == :split
    wants_leader = cubic in (:ztrace, :split) || quartic == :deg4table ||
                   (quartic == :gcd && !wants_zech)
    leader, zech = _prepare_zech_tables(q, backend; wants_leader, wants_zech)

    cubic_method = if cubic == :split
        (_BatchMethod(Val(:ztrace), leader), _BatchMethod(Val(:zech), zech))
    elseif cubic == :ztrace
        _BatchMethod(Val(:ztrace), leader)
    elseif cubic == :zech
        _BatchMethod(Val(:zech), zech)
    else
        nothing
    end
    quartic_method = if quartic == :deg4table
        _BatchMethod(Val(:table), _generate_deg4_table(leader, backend))
    elseif quartic == :gcd
        _BatchMethod(Val(:gcd), wants_zech ? zech : leader)
    else
        nothing
    end

    _BatchDegree(_batch_geometry(q, wants_leader ? leader : zech, backend), cubic_method, quartic_method)
end

function _prepare_zech_tables(q, backend; wants_leader, wants_zech)
    leader = wants_leader ? generate_zech_leader_table(q; backend) : nothing
    zech = wants_zech ? _generate_zech_table(q, backend, leader) : nothing
    leader, zech
end

function _batch_geometry(q, table, backend)
    leader = _batch_leader(table)
    ft = leader.field_table
    # The affine chart first applies y^e to the packed coefficients, then
    # applies x^e to the resulting polynomials. Both factors use this same
    # table. Only powers 2 through 4 need storage, including at zero.
    powers = Matrix{Int32}(undef, ft.q, 3)
    for k in ZECH_ZERO:(ft.order - Int32(1))
        _, _, k2, k3, k4 = _zech_monomial_powers(k, ft.order)
        row = k + Int32(2)
        @inbounds powers[row, 1] = k2
        @inbounds powers[row, 2] = k3
        @inbounds powers[row, 3] = k4
    end
    _BatchGeometry(GF3Elem{q, get_minpoly(q)}, q, ft.q, _batch_layout(leader.n_leaders, ft.q),
                   _backend_copy(backend, powers))
end

function _batch_layout(leaders, qn)
    chunks = cld(qn, Int64(ZECH_CHUNK))
    items = Base.checked_mul(leaders, chunks)
    leader_groups = Int(min(cld(leaders, KA_COUNT_WORKGROUP_SIZE), KA_COUNT_MAX_WORKGROUPS))
    count_groups = Int(min(cld(items, KA_COUNT_WORKGROUP_SIZE), KA_COUNT_MAX_WORKGROUPS))
    # A homogeneous quartic has at most 35 terms. Include both packed inputs,
    # the term count, y coefficients, partials, and the final count.
    bytes_per_surface = sizeof(Int32) * (2 * 35 + 1 + 15 * leaders) +
                        sizeof(Int64) * (leader_groups + count_groups + 1)
    max_surfaces = max(1, BATCH_SCRATCH_BYTES ÷ bytes_per_surface)
    _BatchLayout(leaders, chunks, items, leader_groups, count_groups, max_surfaces)
end

struct _PackedSurface
    coeffs::Vector{UInt32}
    exps::Vector{UInt32}
    n_terms::Int32
end

function _pack_projective_surface(f::MPolyRingElem)
    nvars(parent(f)) == 4 ||
        throw(ArgumentError("batch point counting requires four projective variables"))
    characteristic(base_ring(f)) == 3 ||
        throw(ArgumentError("surface coefficients must have characteristic 3"))

    coeffs = UInt32[]
    exps = UInt32[]
    degree = -1
    has_w4 = false
    for (c, e) in zip(coefficients(f), exponents(f))
        coefficient = _lift_surface_coefficient(c)
        iszero(coefficient) && continue
        term_degree = sum(e)
        term_degree <= 4 && (degree == -1 || term_degree == degree) ||
            throw(ArgumentError("surfaces must be homogeneous polynomials of degree at most four"))
        degree = term_degree
        has_w4 |= e[1] == 4
        push!(coeffs, coefficient)
        push!(exps, _pack_exponents(e))
    end
    _PackedSurface(coeffs, exps, Int32(length(coeffs))), has_w4
end

_pack_projective_surface(f) = throw(ArgumentError("expected a multivariate polynomial, got $(typeof(f))"))

function _lift_surface_coefficient(c)
    try
        UInt32(mod(lift(ZZ, c), 3))
    catch err
        if (err isa ErrorException && err.msg == "cannot lift") ||
           (err isa MethodError && err.f === lift)
            throw(ArgumentError("surface coefficients must lift to the prime field F3"))
        end
        rethrow()
    end
end

# The mixed API still looks for a coordinate permutation. Swapping two
# exponent bytes preserves the lifted coefficients and avoids packing twice.
function _prepare_batch_surface(f)
    packed, has_w4 = _pack_projective_surface(f)
    coordinate = has_w4 ? _cubic_coordinate(f) : 1
    if coordinate > 1
        shift = 8 * (coordinate - 1)
        mask = UInt32(0xff) | (UInt32(0xff) << shift)
        for i in eachindex(packed.exps)
            e = packed.exps[i]
            first_exponent = e & 0xff
            other_exponent = (e >> shift) & 0xff
            packed.exps[i] = (e & ~mask) | (first_exponent << shift) | other_exponent
        end
    end
    quadratic_in_w = any(e -> (e & 0xff) == 0x02, packed.exps)
    (; packed, cubic=!iszero(coordinate), quadratic_in_w)
end

"""
    batch_point_count(surfaces, n::Integer, setup::PointCountBatch; backend, chunk_size=32)
    batch_point_count(surfaces, K::FqField, setup::PointCountBatch; backend, chunk_size=32)

Count each surface over `F_(3^n)` and return a `Vector{Int64}` in input
order. An explicit characteristic-three field `K` selects its extension degree.
Use a vector or tuple of homogeneous polynomials in four variables with
coefficients that lift to F3. Tables come from `setup`, which supplies the
default backend. `chunk_size` bounds the number of surfaces in a launch and
may be reduced further to fit the scratch memory budget.
"""
function batch_point_count(surfaces::Union{AbstractVector,Tuple}, n::Integer,
                           setup::PointCountBatch; kwargs...)
    q = _validate_batch_degree(n)
    vec(batch_point_counts(surfaces, q:q, setup; kwargs...))
end

function batch_point_count(surfaces::Union{AbstractVector,Tuple}, K::FqField,
                           setup::PointCountBatch; kwargs...)
    batch_point_count(surfaces, _counting_field_degree(K), setup; kwargs...)
end

function _counting_field_degree(K::FqField)
    characteristic(K) == 3 || throw(ArgumentError("the counting field must have characteristic 3"))
    degree(K)
end

"""
    batch_point_counts(surfaces, degrees::AbstractRange, setup::PointCountBatch; backend, chunk_size=32)
    batch_point_counts(surfaces, n::Integer, setup::PointCountBatch; backend, chunk_size=32)

Count each surface independently at each requested degree. The result is a
`Matrix{Int64}` with one row per input surface and one column per degree in
range order. An integer `n` requests `1:n`. An empty input returns zero rows
with the requested number of columns.
"""
function batch_point_counts(surfaces::Union{AbstractVector,Tuple}, n::Integer,
                            setup::PointCountBatch; kwargs...)
    batch_point_counts(surfaces, 1:_validate_batch_degree(n), setup; kwargs...)
end

function batch_point_counts(surfaces::Union{AbstractVector,Tuple}, degrees::AbstractRange{<:Integer},
                            setup::PointCountBatch; backend=setup.backend,
                            chunk_size::Integer=DEFAULT_BATCH_CHUNK_SIZE)
    requested = _validate_batch_degrees(degrees)
    first(requested) in setup.degrees && last(requested) in setup.degrees ||
        throw(ArgumentError("requested degrees $requested are outside prepared degrees $(setup.degrees)"))
    backend == setup.backend || throw(ArgumentError("requested backend does not match the batch setup"))
    chunk_size > 0 || throw(ArgumentError("chunk_size must be positive"))

    isempty(surfaces) && return Matrix{Int64}(undef, 0, length(requested))
    packed = Vector{_PackedSurface}(undef, length(surfaces))
    quadratic_in_w = falses(length(surfaces))
    cubic = Int[]
    quartic = Int[]
    for (i, polynomial) in enumerate(surfaces)
        f = _prepare_batch_surface(polynomial)
        packed[i] = f.packed
        quadratic_in_w[i] = f.quadratic_in_w
        push!(f.cubic ? cubic : quartic, i)
    end

    first_index = first(requested) - first(setup.degrees) + 1
    prepared = @view setup.prepared[first_index:(first_index + length(requested) - 1)]
    for data in prepared
        !isempty(cubic) && data.cubic === nothing &&
            throw(ArgumentError("cubic surfaces are unsupported by this setup at extension degree $(data.geometry.q)"))
        !isempty(quartic) && data.quartic === nothing &&
            throw(ArgumentError("quartic surfaces are unsupported by this setup at extension degree $(data.geometry.q)"))
    end
    result = Matrix{Int64}(undef, length(surfaces), length(requested))
    for (column, data) in enumerate(prepared)
        _count_batch_degree!(view(result, :, column), packed, cubic, quartic,
                             quadratic_in_w, data, backend, chunk_size)
    end
    result
end

function _count_batch_degree!(dest, packed, cubic, quartic, quadratic_in_w, data, backend, chunk_size)
    geometry = data.geometry
    if data.cubic isa Tuple
        trace, zech = data.cubic
        depressed = filter(i -> !quadratic_in_w[i], cubic)
        other = filter(i -> quadratic_in_w[i], cubic)
        _count_batch_chunks!(dest, packed, depressed, trace, geometry, backend, chunk_size)
        _count_batch_chunks!(dest, packed, other, zech, geometry, backend, chunk_size)
    elseif !isempty(cubic)
        _count_batch_chunks!(dest, packed, cubic, data.cubic, geometry, backend, chunk_size)
    end
    if !isempty(quartic)
        _count_batch_chunks!(dest, packed, quartic, data.quartic, geometry, backend, chunk_size)
    end
    nothing
end

_batch_leader(t::Deg4CachedTable) = t.leader
_batch_leader(t) = t

_batch_method_data(::Val{:zech}, t, q, qn) =
    (t.case1_log, t.case3b_log, nothing, (Int64(2) * Int64(3)^(q - 1)) % (qn - 1))
_batch_method_data(::Val{:ztrace}, t, q, qn) = (nothing, nothing, t.trace_bits, Int64(0))
_batch_method_data(::Val{:gcd}, t, q, qn) = (nothing, nothing, Int64(0))
_batch_method_data(::Val{:table}, t, q, qn) = (t.table2d, t.cbrt_log, t.dim)

function _count_batch_chunks!(dest, packed, indices, method::_BatchMethod,
                              data::_BatchGeometry, backend, chunk_size)
    isempty(indices) && return
    leader = _batch_leader(method.table)
    method_data = _batch_method_data(method.selector, method.table, data.q, data.qn)
    # The surface dimension also has a 65,535-group limit on CUDA.
    limit = Int(min(chunk_size, data.layout.max_surfaces, KA_COUNT_MAX_WORKGROUPS))
    for positions in Iterators.partition(indices, limit)
        _count_batch_chunk!(dest, packed, positions, method, method_data, leader, data, backend)
    end
end

function _count_batch_chunk!(dest, packed, positions, method, method_data, leader, data, backend)
    n_surfaces = length(positions)
    max_terms = max(1, maximum(i -> packed[i].n_terms, positions))
    coeffs = zeros(UInt32, max_terms, n_surfaces)
    exps = zeros(UInt32, max_terms, n_surfaces)
    term_counts = Vector{Int32}(undef, n_surfaces)
    for (column, i) in enumerate(positions)
        f = packed[i]
        term_counts[column] = f.n_terms
        offset = (column - 1) * max_terms + 1
        copyto!(coeffs, offset, f.coeffs, 1, f.n_terms)
        copyto!(exps, offset, f.exps, 1, f.n_terms)
        dest[i] = if method.selector isa Val{:zech}
            _zech_cubic_boundary_count(f.coeffs, f.exps, f.n_terms, data.field, data.q, data.qn, method.table)
        else
            _zech_boundary_count(f.coeffs, f.exps, f.n_terms, data.field, data.q, data.qn)
        end
    end

    counts = _launch_batch_chunk(backend, method.selector, method_data, leader, data,
                                 _on_backend(backend, coeffs), _on_backend(backend, exps),
                                 _on_backend(backend, term_counts), n_surfaces)
    for (column, i) in enumerate(positions)
        dest[i] = _checked_count_add(dest[i], counts[column])
    end
    nothing
end

function _launch_batch_chunk(backend, method, method_data, leader, data,
                             coeffs, exps, term_counts, n_surfaces)
    layout = data.layout
    ft = leader.field_table
    cubic = _is_batch_cubic(method)
    workgroup = (KA_COUNT_WORKGROUP_SIZE, 1)
    leader_range = (layout.leader_groups * KA_COUNT_WORKGROUP_SIZE, n_surfaces)
    count_range = (layout.count_groups * KA_COUNT_WORKGROUP_SIZE, n_surfaces)
    y_coefficients = KernelAbstractions.allocate(
        backend, Int32, (layout.leaders, cubic ? 14 : 15, n_surfaces))
    partials_2d = KernelAbstractions.allocate(backend, Int64, (layout.leader_groups, n_surfaces))
    partials_3d = KernelAbstractions.allocate(backend, Int64, (layout.count_groups, n_surfaces))
    counts = KernelAbstractions.allocate(backend, Int64, (n_surfaces,))

    ka_batch_count_2d!(backend, workgroup)(
        partials_2d, coeffs, exps, term_counts, method, method_data, data.powers,
        ft.zech_table, leader.leaders, leader.leader_sizes,
        ft.half_order, ft.order, data.q, data.qn, layout.leaders; ndrange=leader_range)
    ka_batch_y_coefficients!(backend, workgroup)(
        y_coefficients, coeffs, exps, term_counts, Val(cubic), data.powers, ft.zech_table,
        leader.leaders, ft.half_order, ft.order, layout.leaders; ndrange=leader_range)
    ka_batch_count_3d!(backend, workgroup)(
        partials_3d, y_coefficients, method, method_data, data.powers, ft.zech_table,
        leader.leaders, leader.leader_sizes, leader.leader_steps, leader.leader_reps,
        ft.half_order, ft.order, data.q, data.qn, layout.chunks, layout.items; ndrange=count_range)
    ka_batch_reduce!(backend, workgroup)(
        counts, partials_2d, partials_3d; ndrange=(KA_COUNT_WORKGROUP_SIZE, n_surfaces))
    KernelAbstractions.synchronize(backend)
    Array(counts)
end
