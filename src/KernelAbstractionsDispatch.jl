_backend_of(t) = KernelAbstractions.get_backend(getproperty(t, :case1_table))
_backend_of(t::ZechFieldTable) = KernelAbstractions.get_backend(t.zech_table)
_backend_of(t::ZechLeaderTable) = KernelAbstractions.get_backend(t.leaders)
_backend_of(t::ZechCachedTable) = KernelAbstractions.get_backend(t.leaders)
_backend_of(t::Deg4CachedTable) = _backend_of(t.leader)

function _require_table_backend(backend, t)
    table_backend = _backend_of(t)
    table_backend == backend ||
        throw(ArgumentError("table backend $(typeof(table_backend)) does not match requested backend $(typeof(backend)); rebuild the table with this backend"))
    nothing
end

function _on_backend(backend, xs::AbstractArray)
    KernelAbstractions.get_backend(xs) == backend && return xs
    KernelAbstractions.adapt(backend, Array(xs))
end

function _poly_to_backend(f::MPolyRingElem, backend)
    coeffs, exps, n_terms = poly_to_host(f)
    (_on_backend(backend, coeffs), _on_backend(backend, exps), n_terms)
end

function _checked_count_sum(parts...)
    total = Int64(0)
    for part in parts
        total = Base.checked_add(total, Int64(part))
    end
    total
end

function _has_w4_term(f::MPolyRingElem)
    for (c, e) in zip(coefficients(f), exponents(f))
        e[1] == 4 && !iszero(lift(ZZ, c)) && return true
    end
    false
end

# ------------------------------------------------------------
# Generic exact-evaluation reference implementation.
# CUDA continues to use the original CUDA kernels unchanged.
# ------------------------------------------------------------
function gpu_naive_point_count(f::MPolyRingElem, K::FqField;
                              backend=_default_backend(), table=nothing)
    _gpu_naive_point_count(f, K, nothing; backend=backend, table=table)
end

function _gpu_naive_point_count(f::MPolyRingElem, K::FqField,
                               has_w4::Union{Nothing, Bool}; backend, table)
    q = Int(degree(K))
    _validate_point_count_degree(q)
    _is_cuda_backend(backend) && return _gpu_naive_point_count_cuda(f, K)
    if _is_metal_backend(backend)
        # The pure power determines the branch for quartics over a prime field.
        # Keep the scan for direct calls and inputs where mixed w^4 terms or
        # coefficient lifting can affect the existing dispatch.
        if has_w4 === nothing || !(base_ring(f) isa FqField && isone(absolute_degree(base_ring(f)))) ||
           total_degree(f) > 4
            has_w4 = _has_w4_term(f)
        end
        if has_w4
            t = table === nothing ? generate_zech_table(q; backend=backend) : table
            if t isa Deg4CachedTable
                return deg4table_naive_point_count(f, K, t; backend=backend)
            elseif t isa ZechCachedTable
                return zech_naive_point_count_deg4(f, K, t; backend=backend)
            end
            throw(ArgumentError("Metal generic quartic fallback needs a Deg4CachedTable or ZechCachedTable"))
        end
        t = table === nothing ? generate_zech_leader_table(q; backend=backend) : table
        if t isa ZechLeaderTable
            return ztrace_naive_point_count(f, K, t; backend=backend)
        elseif t isa ZechCachedTable
            return zech_naive_point_count(f, K, t; backend=backend)
        end
        throw(ArgumentError("Metal generic cubic fallback needs a ZechLeaderTable or ZechCachedTable"))
    end
    characteristic(K) == 3 || throw(ArgumentError("Only characteristic 3 is currently supported"))

    n = Int(degree(K))
    FT = GF3Elem{n, get_minpoly(n)}
    FTV = Val(FT)
    host_coeffs, host_exps, n_terms = poly_to_host(f)
    f_coeffs = _on_backend(backend, host_coeffs)
    f_exps = _on_backend(backend, host_exps)
    qn = Int64(3)^n

    val_0d = _eval_poly_cpu(host_coeffs, host_exps, n_terms,
                            one(FT), zero(FT), zero(FT), zero(FT))
    count_0d = iszero(val_0d) ? Int64(1) : Int64(0)
    count_1d = _launch_ka_count(ka_npc_kernel_1d, backend, qn,
                                f_coeffs, f_exps, n_terms, qn, FTV)
    count_2d = _launch_ka_count(ka_npc_kernel_2d, backend, qn^2,
                                f_coeffs, f_exps, n_terms, qn^2, FTV)
    count_3d = _launch_ka_count(ka_npc_kernel_3d, backend, qn^2,
                                f_coeffs, f_exps, n_terms, qn^2, Int32(n), FTV)
    Int(_checked_count_sum(count_0d, count_1d, count_2d, count_3d))
end

gpu_naive_point_count(f::MPolyRingElem; backend=_default_backend()) =
    gpu_naive_point_count(f, base_ring(f); backend=backend)

# ------------------------------------------------------------
# Cached cubic method, retained as a portable baseline for tests.
# ------------------------------------------------------------
function cached_naive_point_count(f::MPolyRingElem, K::FqField, t::ZeroTable;
                                  backend=_backend_of(t), fallback_table=nothing)
    _validate_point_count_degree(Int(degree(K)))
    _require_table_backend(backend, t)
    fallback_table === nothing || _is_metal_backend(backend) ||
        throw(ArgumentError("fallback_table is only supported by Metal's cached fallback"))
    _is_cuda_backend(backend) && return _cached_naive_point_count_cuda(f, K, t)
    if _is_metal_backend(backend)
        # Metal's exact fallback uses Zech tables; ZeroTable is not compatible
        # with those kernels. Let callers retain and reuse that fallback table.
        return gpu_naive_point_count(f, K; backend=backend, table=fallback_table)
    end
    characteristic(K) == 3 || throw(ArgumentError("Only characteristic 3 is currently supported"))
    q = Int(degree(K))
    qn = Int64(3)^q
    length(t.case1_table) == qn || throw(ArgumentError("Invalid case1 table size for q=$q"))
    length(t.case3b_table) == qn - 1 || throw(ArgumentError("Invalid case3b table size for q=$q"))

    for (c, e) in zip(coefficients(f), exponents(f))
        e[1] == 4 && !iszero(lift(ZZ, c)) &&
            throw(DomainError(f, "w^4 term is nonzero!"))
    end

    FT = GF3Elem{q, get_minpoly(q)}
    FTV = Val(FT)
    host_coeffs, host_exps, n_terms = poly_to_host(f)
    f_coeffs = _on_backend(backend, host_coeffs)
    f_exps = _on_backend(backend, host_exps)
    case1 = _on_backend(backend, t.case1_table)
    case3b = _on_backend(backend, t.case3b_table)
    euler_exp = (qn - 1) ÷ 2
    frob_iters = Int32(q - 1)

    val_0d = _eval_poly_cpu(host_coeffs, host_exps, n_terms,
                            one(FT), zero(FT), zero(FT), zero(FT))
    count_0d = iszero(val_0d) ? Int64(1) : Int64(0)
    g0, g1, g2, g3 = _build_g_1d_cached(host_coeffs, host_exps, n_terms, FT)
    count_1d = if !iszero(g3)
        inv_g3 = inv(g3)
        _count_roots_1d_cpu(g2 * inv_g3, g1 * inv_g3, g0 * inv_g3,
                            euler_exp, frob_iters, qn, FT)
    elseif !iszero(g2)
        inv_g2 = inv(g2)
        disc = (g1 * inv_g2)^2 - g0 * inv_g2
        iszero(disc) ? 1 : isone(_pow_positive(disc, euler_exp)) ? 2 : 0
    elseif !iszero(g1)
        1
    elseif !iszero(g0)
        0
    else
        Int(qn)
    end

    count_2d = _launch_ka_count(ka_cached_npc_kernel_2d, backend, qn,
                                f_coeffs, f_exps, n_terms, case1, case3b,
                                euler_exp, frob_iters, qn, qn, FTV)
    count_3d = _launch_ka_count(ka_cached_npc_kernel_3d, backend, qn^2,
                                f_coeffs, f_exps, n_terms, case1, case3b,
                                euler_exp, frob_iters, qn, qn^2, FTV)
    Int(_checked_count_sum(count_0d, count_1d, count_2d, count_3d))
end

function cached_naive_point_count(f::MPolyRingElem, K::FqField;
                                  backend=_default_backend(), fallback_table=nothing)
    _validate_point_count_degree(Int(degree(K)))
    if _is_metal_backend(backend)
        return gpu_naive_point_count(f, K; backend=backend, table=fallback_table)
    end
    t = generate_table(Int(degree(K)); backend=backend)
    cached_naive_point_count(f, K, t; backend=backend, fallback_table=fallback_table)
end

cached_naive_point_count(f::MPolyRingElem; backend=_default_backend(), fallback_table=nothing) =
    cached_naive_point_count(f, base_ring(f); backend=backend,
                             fallback_table=fallback_table)

function cached_naive_point_count(f::MPolyRingElem, K::FqField, ts::ZeroTables;
                                  backend=nothing, fallback_table=nothing)
    q = Int(degree(K))
    (q < 1 || q > MAX_Q || ts.tables[q] === nothing) &&
        throw(ArgumentError("No table available for q=$q"))
    backend === nothing && (backend = _backend_of(ts.tables[q]))
    cached_naive_point_count(f, K, ts.tables[q]; backend=backend,
                             fallback_table=fallback_table)
end

# ------------------------------------------------------------
# Zech cubic, trace cubic and both degree-four algorithms.
# ------------------------------------------------------------
# The first two projective strata are small host calculations in both paths.
function _zech_cubic_boundary_count(host_coeffs, host_exps, n_terms, ::Type{FT},
                                    q, qn, t::ZechCachedTable) where FT
    val_0d = _eval_poly_cpu(host_coeffs, host_exps, n_terms,
                            one(FT), zero(FT), zero(FT), zero(FT))
    count_0d = iszero(val_0d) ? Int64(1) : Int64(0)
    euler_exp = (qn - 1) ÷ 2
    g0, g1, g2, g3 = _build_g_1d_cached(host_coeffs, host_exps, n_terms, FT)
    count_1d = if !iszero(g3)
        inv_g3 = inv(g3)
        _count_roots_1d_table(g2 * inv_g3, g1 * inv_g3, g0 * inv_g3,
                              euler_exp, Int32(q - 1), t.case1_cpu, t.case3b_cpu)
    elseif !iszero(g2)
        inv_g2 = inv(g2)
        disc = (g1 * inv_g2)^2 - g0 * inv_g2
        iszero(disc) ? 1 : isone(_pow_positive(disc, euler_exp)) ? 2 : 0
    elseif !iszero(g1)
        1
    elseif !iszero(g0)
        0
    else
        Int(qn)
    end
    _checked_count_add(count_0d, count_1d)
end

function _zech_boundary_count(host_coeffs, host_exps, n_terms, ::Type{FT}, q, qn) where FT
    val_0d = _eval_poly_cpu(host_coeffs, host_exps, n_terms,
                            one(FT), zero(FT), zero(FT), zero(FT))
    count_0d = iszero(val_0d) ? Int64(1) : Int64(0)
    g0, g1, g2, g3, g4 = _build_g_1d_deg4(host_coeffs, host_exps, n_terms, FT)
    g1d = poly_from_coeffs((g0, g1, g2, g3, g4))
    count_1d = poly_iszero(g1d) ? qn : Int64(count_roots(poly_make_monic(g1d), q))
    _checked_count_add(count_0d, count_1d)
end

function zech_naive_point_count(f::MPolyRingElem, K::FqField, t::ZechCachedTable;
                                backend=_backend_of(t))
    _validate_point_count_degree(Int(degree(K)))
    _require_table_backend(backend, t)
    _is_cuda_backend(backend) && return _zech_naive_point_count_cuda(f, K, t)
    characteristic(K) == 3 || throw(ArgumentError("Only characteristic 3 is currently supported"))
    q = Int(degree(K))
    qn = Int64(3)^q
    Int(t.field_table.q) == qn || throw(ArgumentError("ZechFieldTable q=$(t.field_table.q) does not match field size $qn"))

    _has_w4_term(f) && return zech_naive_point_count_deg4(f, K, t; backend=backend)

    FT = GF3Elem{q, get_minpoly(q)}
    _zech_scalar_count(poly_to_host(f)..., FT, q, qn, t, backend)
end

function _zech_scalar_count(host_coeffs, host_exps, n_terms, ::Type{FT}, q, qn,
                            t::ZechCachedTable, backend) where FT
    _is_cuda_backend(backend) &&
        return _zech_naive_point_count_cuda(host_coeffs, host_exps, n_terms, FT, q, qn, t)
    ft = t.field_table
    f_coeffs = _on_backend(backend, host_coeffs)
    f_exps = _on_backend(backend, host_exps)
    zech = _on_backend(backend, ft.zech_table)
    case1 = _on_backend(backend, t.case1_log)
    case3b = _on_backend(backend, t.case3b_log)
    leaders = _on_backend(backend, t.leaders)
    sizes = _on_backend(backend, t.leader_sizes)
    steps = _on_backend(backend, t.leader_steps)
    reps = _on_backend(backend, t.leader_reps)

    case3b_exp = (Int64(2) * Int64(3)^(q - 1)) % (qn - 1)
    boundary_count = _zech_cubic_boundary_count(host_coeffs, host_exps, n_terms, FT, q, qn, t)

    count_2d = _launch_ka_count(ka_zech_npc_kernel_2d, backend, t.n_leaders,
                                f_coeffs, f_exps, n_terms, zech, case1, case3b,
                                leaders, sizes, case3b_exp,
                                ft.half_order, ft.order, qn, t.n_leaders)
    chunks = cld(qn, Int64(ZECH_CHUNK))
    total_items = Base.checked_mul(t.n_leaders, chunks)
    cubic_y_coefficients = _prepare_zech_cubic_y_coefficients(
        backend, f_coeffs, f_exps, n_terms, zech, leaders, ft.half_order,
        ft.order, t.n_leaders)
    count_3d = _launch_ka_count(ka_zech_npc_kernel_3d, backend, total_items,
                                cubic_y_coefficients, zech, case1, case3b,
                                leaders, sizes, steps, reps, case3b_exp,
                                ft.half_order, ft.order, qn, chunks, total_items)
    Int(_checked_count_sum(boundary_count, count_2d, count_3d))
end

function ztrace_naive_point_count(f::MPolyRingElem, K::FqField, t::ZechLeaderTable;
                                  backend=_backend_of(t))
    _validate_point_count_degree(Int(degree(K)))
    _require_table_backend(backend, t)
    _is_cuda_backend(backend) && return _ztrace_naive_point_count_cuda(f, K, t)
    characteristic(K) == 3 || throw(ArgumentError("Only characteristic 3 is currently supported"))
    q = Int(degree(K))
    qn = Int64(3)^q
    ft = t.field_table
    Int(ft.q) == qn || throw(ArgumentError("ZechFieldTable q=$(ft.q) does not match field size $qn"))
    for (c, e) in zip(coefficients(f), exponents(f))
        e[1] == 4 && !iszero(lift(ZZ, c)) &&
            throw(DomainError(f, "ztrace_naive_point_count handles only g of degree ≤ 3 (w^4 coefficient must be 0); use deg4table_naive_point_count"))
    end

    FT = GF3Elem{q, get_minpoly(q)}
    _ztrace_scalar_count(poly_to_host(f)..., FT, q, qn, t, backend)
end

function _ztrace_scalar_count(host_coeffs, host_exps, n_terms, ::Type{FT}, q, qn,
                              t::ZechLeaderTable, backend) where FT
    _is_cuda_backend(backend) &&
        return _ztrace_naive_point_count_cuda(host_coeffs, host_exps, n_terms, FT, q, qn, t)
    ft = t.field_table
    f_coeffs = _on_backend(backend, host_coeffs)
    f_exps = _on_backend(backend, host_exps)
    zech = _on_backend(backend, ft.zech_table)
    trace_bits = _on_backend(backend, t.trace_bits)
    leaders = _on_backend(backend, t.leaders)
    sizes = _on_backend(backend, t.leader_sizes)
    steps = _on_backend(backend, t.leader_steps)
    reps = _on_backend(backend, t.leader_reps)

    boundary_count = _zech_boundary_count(host_coeffs, host_exps, n_terms, FT, q, qn)

    count_2d = _launch_ka_count(ka_ztrace_npc_kernel_2d, backend, t.n_leaders,
                                f_coeffs, f_exps, n_terms, zech, trace_bits,
                                leaders, sizes, ft.half_order, ft.order, qn, t.n_leaders)
    chunks = cld(qn, Int64(ZECH_CHUNK))
    total_items = Base.checked_mul(t.n_leaders, chunks)
    cubic_y_coefficients = _prepare_zech_cubic_y_coefficients(
        backend, f_coeffs, f_exps, n_terms, zech, leaders, ft.half_order,
        ft.order, t.n_leaders)
    count_3d = _launch_ka_count(ka_ztrace_npc_kernel_3d, backend, total_items,
                                cubic_y_coefficients, zech, trace_bits,
                                leaders, sizes, steps, reps, ft.half_order, ft.order,
                                qn, chunks, total_items)
    Int(_checked_count_sum(boundary_count, count_2d, count_3d))
end

function zech_naive_point_count_deg4(f::MPolyRingElem, K::FqField, t::ZechCachedTable;
                                     backend=_backend_of(t))
    _validate_point_count_degree(Int(degree(K)))
    _require_table_backend(backend, t)
    _is_cuda_backend(backend) && return _zech_naive_point_count_deg4_cuda(f, K, t)
    characteristic(K) == 3 || throw(ArgumentError("Only characteristic 3 is currently supported"))
    q = Int(degree(K))
    qn = Int64(3)^q
    ft = t.field_table
    Int(ft.q) == qn || throw(ArgumentError("ZechFieldTable q=$(ft.q) does not match field size $qn"))

    FT = GF3Elem{q, get_minpoly(q)}
    _gcd_scalar_count(poly_to_host(f)..., FT, q, qn, t, backend)
end

function _gcd_scalar_count(host_coeffs, host_exps, n_terms, ::Type{FT}, q, qn,
                           t::ZechCachedTable, backend) where FT
    _is_cuda_backend(backend) &&
        return _zech_naive_point_count_deg4_cuda(host_coeffs, host_exps, n_terms, FT, q, qn, t)
    ft = t.field_table
    f_coeffs = _on_backend(backend, host_coeffs)
    f_exps = _on_backend(backend, host_exps)
    zech = _on_backend(backend, ft.zech_table)
    leaders = _on_backend(backend, t.leaders)
    sizes = _on_backend(backend, t.leader_sizes)
    steps = _on_backend(backend, t.leader_steps)
    reps = _on_backend(backend, t.leader_reps)

    boundary_count = _zech_boundary_count(host_coeffs, host_exps, n_terms, FT, q, qn)

    count_2d = _launch_ka_count(ka_zech_npc_kernel_2d_deg4, backend, t.n_leaders,
                                f_coeffs, f_exps, n_terms, zech, leaders, sizes,
                                ft.half_order, ft.order, q, qn, t.n_leaders)
    chunks = cld(qn, Int64(ZECH_CHUNK))
    total_items = Base.checked_mul(t.n_leaders, chunks)
    quartic_y_coefficients = _prepare_zech_quartic_y_coefficients(
        backend, f_coeffs, f_exps, n_terms, zech, leaders, ft.half_order,
        ft.order, t.n_leaders)
    count_3d = _launch_ka_count(ka_zech_npc_kernel_3d_deg4, backend, total_items,
                                quartic_y_coefficients, zech, leaders, sizes,
                                steps, reps, ft.half_order, ft.order, q, qn, chunks, total_items)
    Int(_checked_count_sum(boundary_count, count_2d, count_3d))
end

function deg4table_naive_point_count(f::MPolyRingElem, K::FqField, dt::Deg4CachedTable;
                                     backend=_backend_of(dt))
    _validate_point_count_degree(Int(degree(K)))
    _require_table_backend(backend, dt)
    _is_cuda_backend(backend) && return _deg4table_naive_point_count_cuda(f, K, dt)
    characteristic(K) == 3 || throw(ArgumentError("Only characteristic 3 is currently supported"))
    q = Int(degree(K))
    q <= DEG4_TABLE_MAX_Q || throw(ArgumentError("deg4table is capped at q ≤ $DEG4_TABLE_MAX_Q"))
    dt.q == q || throw(ArgumentError("Deg4CachedTable q=$(dt.q) does not match field degree $q"))
    _has_w4_term(f) || throw(DomainError(f, "deg4table_naive_point_count requires a nonzero w^4 coefficient; use ztrace_naive_point_count for the cubic case"))

    qn = Int64(3)^q
    FT = GF3Elem{q, get_minpoly(q)}
    _deg4table_scalar_count(poly_to_host(f)..., FT, q, qn, dt, backend)
end

function _deg4table_scalar_count(host_coeffs, host_exps, n_terms, ::Type{FT}, q, qn,
                                 dt::Deg4CachedTable, backend) where FT
    _is_cuda_backend(backend) &&
        return _deg4table_naive_point_count_cuda(host_coeffs, host_exps, n_terms, FT, q, qn, dt)
    leader = dt.leader
    ft = leader.field_table
    f_coeffs = _on_backend(backend, host_coeffs)
    f_exps = _on_backend(backend, host_exps)
    zech = _on_backend(backend, ft.zech_table)
    table2d = _on_backend(backend, dt.table2d)
    cbrt_log = _on_backend(backend, dt.cbrt_log)
    leaders = _on_backend(backend, leader.leaders)
    sizes = _on_backend(backend, leader.leader_sizes)
    steps = _on_backend(backend, leader.leader_steps)
    reps = _on_backend(backend, leader.leader_reps)

    boundary_count = _zech_boundary_count(host_coeffs, host_exps, n_terms, FT, q, qn)

    count_2d = _launch_ka_count(ka_deg4table_npc_kernel_2d, backend, leader.n_leaders,
                                f_coeffs, f_exps, n_terms, zech, table2d, cbrt_log,
                                dt.dim, leaders, sizes, ft.half_order, ft.order,
                                q, qn, leader.n_leaders)
    chunks = cld(qn, Int64(ZECH_CHUNK))
    total_items = Base.checked_mul(leader.n_leaders, chunks)
    quartic_y_coefficients = _prepare_zech_quartic_y_coefficients(
        backend, f_coeffs, f_exps, n_terms, zech, leaders, ft.half_order,
        ft.order, leader.n_leaders)
    count_3d = _launch_ka_count(ka_deg4table_npc_kernel_3d, backend, total_items,
                                quartic_y_coefficients, zech, table2d, cbrt_log,
                                dt.dim, leaders, sizes, steps, reps, ft.half_order,
                                ft.order, q, qn, chunks, total_items)
    Int(_checked_count_sum(boundary_count, count_2d, count_3d))
end

# Convenience overloads preserve the existing call forms and allow explicit backend choice.
function zech_naive_point_count(f::MPolyRingElem, K::FqField; backend=_default_backend())
    _validate_point_count_degree(Int(degree(K)))
    t = generate_zech_table(Int(degree(K)); backend=backend)
    zech_naive_point_count(f, K, t; backend=backend)
end
zech_naive_point_count(f::MPolyRingElem; backend=_default_backend()) =
    zech_naive_point_count(f, base_ring(f); backend=backend)

function ztrace_naive_point_count(f::MPolyRingElem, K::FqField; backend=_default_backend())
    _validate_point_count_degree(Int(degree(K)))
    t = generate_zech_leader_table(Int(degree(K)); backend=backend)
    ztrace_naive_point_count(f, K, t; backend=backend)
end
ztrace_naive_point_count(f::MPolyRingElem; backend=_default_backend()) =
    ztrace_naive_point_count(f, base_ring(f); backend=backend)

function zech_naive_point_count_deg4(f::MPolyRingElem, K::FqField; backend=_default_backend())
    _validate_point_count_degree(Int(degree(K)))
    t = generate_zech_table(Int(degree(K)); backend=backend)
    zech_naive_point_count_deg4(f, K, t; backend=backend)
end
zech_naive_point_count_deg4(f::MPolyRingElem; backend=_default_backend()) =
    zech_naive_point_count_deg4(f, base_ring(f); backend=backend)

function deg4table_naive_point_count(f::MPolyRingElem, K::FqField; backend=_default_backend())
    _validate_point_count_degree(Int(degree(K)))
    t = generate_deg4_table(Int(degree(K)); backend=backend)
    deg4table_naive_point_count(f, K, t; backend=backend)
end
deg4table_naive_point_count(f::MPolyRingElem; backend=_default_backend()) =
    deg4table_naive_point_count(f, base_ring(f); backend=backend)
