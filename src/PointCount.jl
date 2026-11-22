# ============================================================
# Unified point-count entry point.
#
# `naive_point_count` auto-selects between the fast cubic path
# (w⁴ = 0, `ztrace_naive_point_count`) and the quartic path
# (w⁴ ≠ 0, `deg4table_naive_point_count`). Because a homogeneous
# quartic's only pure-power terms are w⁴, x⁴, y⁴, z⁴, and point
# counts in ℙ³ are invariant under permuting coordinates, if w⁴ ≠ 0
# but some other pure 4th-power coefficient is 0 we SWAP that
# variable into the w slot and use the (much faster) cubic path.
# Only when all four 4th-powers are nonzero do we fall back to the
# quartic path.
#
# Both method tables are carried in one `PointCountTable`; either
# slot may be `nothing` when the chosen method needs no table
# (the `:generic` escape hatch = `gpu_naive_point_count`). Metal's
# exact generic fallback tables are retained here for reuse.
# ============================================================

struct PointCountTable{C<:Union{Nothing, ZechLeaderTable, ZechCachedTable},
                       Q<:Union{Nothing, Deg4CachedTable, ZechCachedTable},
                       B<:KernelAbstractions.Backend}
    q::Int
    cubic::C
    quartic::Q
    backend::B
end

# Preserve the original three-argument construction form for callers that
# assemble a table from the public table builders.
function PointCountTable(q::Int, cubic, quartic)
    table = quartic === nothing ? cubic : quartic
    backend = table === nothing ? _default_backend() : _backend_of(table)
    PointCountTable(q, cubic, quartic, backend)
end

# ------------------------------------------------------------
# Build the tables for the chosen cubic / quartic methods.
#   cubic   ∈ {:ztrace (default), :zech, :generic}
#   quartic ∈ {:deg4table (default), :gcd, :generic}
# The default pair shares a single ZechLeaderTable: the
# Deg4CachedTable already embeds one in `.leader`, so we reuse it
# for the cubic slot instead of building it twice.
# ------------------------------------------------------------
function _generate_metal_generic_tables(q::Int, cubic::Symbol, quartic::Symbol, backend)
    cubic in (:ztrace, :zech, :generic) ||
        throw(ArgumentError("generate_tables: unknown cubic method :$cubic " *
                            "(expected :ztrace, :zech or :generic)"))
    quartic in (:deg4table, :gcd, :generic) ||
        throw(ArgumentError("generate_tables: unknown quartic method :$quartic " *
                            "(expected :deg4table, :gcd or :generic)"))

    cubic_table = nothing
    quartic_table = nothing

    if cubic == :generic && quartic == :generic
        if q <= MAX_Q
            cubic_table = generate_zech_table(q; backend=backend)
            quartic_table = cubic_table
        else
            cubic_table = generate_zech_leader_table(q; backend=backend)
        end
    elseif cubic == :generic && quartic == :deg4table
        if q <= DEG4_TABLE_MAX_Q
            quartic_table = generate_deg4_table(q; backend=backend)
            cubic_table = quartic_table.leader
        else
            cubic_table = generate_zech_leader_table(q; backend=backend)
        end
    elseif cubic == :generic && quartic == :gcd
        quartic_table = generate_zech_table(q; backend=backend)
        cubic_table = quartic_table
    elseif cubic == :ztrace && quartic == :generic
        if q <= DEG4_TABLE_MAX_Q
            quartic_table = generate_deg4_table(q; backend=backend)
            cubic_table = quartic_table.leader
        else
            cubic_table = generate_zech_leader_table(q; backend=backend)
            q <= MAX_Q && (quartic_table = generate_zech_table(q; backend=backend))
        end
    elseif cubic == :zech && quartic == :generic
        cubic_table = generate_zech_table(q; backend=backend)
        quartic_table = cubic_table
    end

    PointCountTable(q, cubic_table, quartic_table, backend)
end

function generate_tables(q::Int; cubic::Symbol = :ztrace, quartic::Symbol = :deg4table,
                         backend=_default_backend())
    _validate_point_count_degree(q)
    if _is_metal_backend(backend) && (cubic == :generic || quartic == :generic)
        return _generate_metal_generic_tables(q, cubic, quartic, backend)
    end

    if cubic == :zech && quartic == :gcd
        zt = generate_zech_table(q; backend=backend)
        return PointCountTable(q, zt, zt, backend)
    end

    if cubic == :ztrace && quartic == :deg4table
        if 1 <= q <= DEG4_TABLE_MAX_Q
            qt = generate_deg4_table(q; backend=backend)
            return PointCountTable(q, qt.leader, qt, backend)   # shares one ZechLeaderTable
        else
            # q outside the deg4-table budget: build only the cubic table and
            # leave the quartic slot empty. A cubic (or swap-to-cubic) surface
            # still counts fine; an irreducibly quartic surface at this q errors
            # at call time in `_quartic_dispatch` (the q > DEG4_TABLE_MAX_Q cap).
            return PointCountTable(q, generate_zech_leader_table(q; backend=backend), nothing, backend)
        end
    end

    if quartic == :deg4table && q > DEG4_TABLE_MAX_Q
        ct = if cubic == :ztrace
            generate_zech_leader_table(q; backend=backend)
        elseif cubic == :zech
            generate_zech_table(q; backend=backend)
        elseif cubic == :generic
            nothing
        else
            throw(ArgumentError("generate_tables: unknown cubic method :$cubic " *
                                "(expected :ztrace, :zech or :generic)"))
        end
        return PointCountTable(q, ct, nothing, backend)
    end

    ct = if cubic == :ztrace
        generate_zech_leader_table(q; backend=backend)
    elseif cubic == :zech
        generate_zech_table(q; backend=backend)
    elseif cubic == :generic
        nothing
    else
        throw(ArgumentError("generate_tables: unknown cubic method :$cubic " *
                            "(expected :ztrace, :zech or :generic)"))
    end

    qt = if quartic == :deg4table
        generate_deg4_table(q; backend=backend)
    elseif quartic == :gcd
        generate_zech_table(q; backend=backend)
    elseif quartic == :generic
        nothing
    else
        throw(ArgumentError("generate_tables: unknown quartic method :$quartic " *
                            "(expected :deg4table, :gcd or :generic)"))
    end

    PointCountTable(q, ct, qt, backend)
end

# ------------------------------------------------------------
# Swap variable 1 (w) with variable j, relabeling f. The ℙ³
# coordinate permutation preserves the projective point count, and
# the swapped poly's w⁴ coefficient equals f's original var-j⁴
# coefficient.
# ------------------------------------------------------------
function _swap_var1(f::MPolyRingElem, j::Int)
    R = parent(f)
    imgs = collect(gens(R))
    imgs[1], imgs[j] = imgs[j], imgs[1]
    hom(R, R, imgs)(f)
end

function can_use_cubic(f::MPolyRingElem)
    return iszero(coeff(f, [4, 0, 0, 0])) ||
           iszero(coeff(f, [0, 4, 0, 0])) ||
           iszero(coeff(f, [0, 0, 4, 0])) ||
           iszero(coeff(f, [0, 0, 0, 4]))
end

# ------------------------------------------------------------
# Main dispatcher. Picks cubic vs quartic by the pure 4th-power
# coefficients, swapping a coordinate into w when that reaches the
# cubic path.
# ------------------------------------------------------------
function naive_point_count(f::MPolyRingElem, K::FqField, t::PointCountTable;
                           cubic::Symbol = :ztrace, quartic::Symbol = :deg4table,
                           backend=t.backend)
    q = Int(degree(K))
    _validate_point_count_degree(q)
    if t.q != q
        throw(ArgumentError("PointCountTable q=$(t.q) does not match field degree $q"))
    end

    cube_count(g) = _cubic_dispatch(g, K, t, cubic; backend=backend)

    cw = coeff(f, [4, 0, 0, 0])
    if iszero(cw)
        return cube_count(f)
    elseif iszero(coeff(f, [0, 4, 0, 0]))
        return cube_count(_swap_var1(f, 2))
    elseif iszero(coeff(f, [0, 0, 4, 0]))
        return cube_count(_swap_var1(f, 3))
    elseif iszero(coeff(f, [0, 0, 0, 4]))
        return cube_count(_swap_var1(f, 4))
    else
        return _quartic_dispatch(f, K, t, quartic, q; backend=backend)
    end
end

function _cubic_dispatch(g::MPolyRingElem, K::FqField, t::PointCountTable, cubic::Symbol; backend=t.backend)
    if cubic == :ztrace
        t.cubic === nothing &&
            throw(ArgumentError("cubic=:ztrace needs a ZechLeaderTable; PointCountTable.cubic is empty " *
                                "(build with generate_tables(q; cubic=:ztrace))"))
        return ztrace_naive_point_count(g, K, t.cubic; backend=backend)
    elseif cubic == :zech
        t.cubic isa ZechCachedTable ||
            throw(ArgumentError("cubic=:zech needs a ZechCachedTable; build with generate_tables(q; cubic=:zech)"))
        return zech_naive_point_count(g, K, t.cubic; backend=backend)
    elseif cubic == :generic
        return gpu_naive_point_count(g, K; backend=backend, table=t.cubic)
    else
        throw(ArgumentError("naive_point_count: unknown cubic method :$cubic " *
                            "(expected :ztrace, :zech or :generic)"))
    end
end

function _quartic_dispatch(f::MPolyRingElem, K::FqField, t::PointCountTable,
                           quartic::Symbol, q::Int; backend=t.backend)
    if quartic == :deg4table
        if q > DEG4_TABLE_MAX_Q
            throw(ArgumentError("quartic=:deg4table is capped at q ≤ $DEG4_TABLE_MAX_Q " *
                                "(table is O((3^q)²)); this surface is irreducibly quartic at q=$q. " *
                                "Use quartic=:gcd or quartic=:generic."))
        end
        t.quartic isa Deg4CachedTable ||
            throw(ArgumentError("quartic=:deg4table needs a Deg4CachedTable; PointCountTable.quartic " *
                                "is $(t.quartic === nothing ? "empty" : "the wrong type") " *
                                "(build with generate_tables(q; quartic=:deg4table))"))
        return deg4table_naive_point_count(f, K, t.quartic; backend=backend)
    elseif quartic == :gcd
        t.quartic isa ZechCachedTable ||
            throw(ArgumentError("quartic=:gcd needs a ZechCachedTable; PointCountTable.quartic " *
                                "is $(t.quartic === nothing ? "empty" : "the wrong type") " *
                                "(build with generate_tables(q; quartic=:gcd))"))
        return zech_naive_point_count_deg4(f, K, t.quartic; backend=backend)
    elseif quartic == :generic
        return gpu_naive_point_count(f, K; backend=backend, table=t.quartic)
    else
        throw(ArgumentError("naive_point_count: unknown quartic method :$quartic " *
                            "(expected :deg4table, :gcd or :generic)"))
    end
end

# Convenience overloads: build the tables on the fly (mirrors the
# existing per-method (f, K) / (f) overloads).
const DEFAULT_CONVENIENCE_QUARTIC = :gcd

function _validate_point_count_methods(cubic::Symbol, quartic::Symbol)
    cubic in (:ztrace, :zech, :generic) ||
        throw(ArgumentError("generate_tables: unknown cubic method :$cubic " *
                            "(expected :ztrace, :zech or :generic)"))
    quartic in (:deg4table, :gcd, :generic) ||
        throw(ArgumentError("generate_tables: unknown quartic method :$quartic " *
                            "(expected :deg4table, :gcd or :generic)"))
    nothing
end

function _generate_dispatch_tables(f::MPolyRingElem, q::Int;
                                   cubic::Symbol, quartic::Symbol, backend)
    _validate_point_count_degree(q)
    _validate_point_count_methods(cubic, quartic)

    if can_use_cubic(f)
        cubic_table = if cubic == :ztrace
            generate_zech_leader_table(q; backend=backend)
        elseif cubic == :zech
            generate_zech_table(q; backend=backend)
        elseif _is_metal_backend(backend)
            # Metal's generic polynomial evaluator uses an exact Zech fallback.
            # Match the configured selector where possible while never building
            # an unrelated quartic table for a cubic input.
            quartic == :deg4table || q > MAX_Q ?
                generate_zech_leader_table(q; backend=backend) :
                generate_zech_table(q; backend=backend)
        else
            nothing
        end
        return PointCountTable(q, cubic_table, nothing, backend)
    end

    quartic_table = if quartic == :deg4table
        q <= DEG4_TABLE_MAX_Q ? generate_deg4_table(q; backend=backend) : nothing
    elseif quartic == :gcd
        generate_zech_table(q; backend=backend)
    elseif _is_metal_backend(backend)
        # Preserve the Metal generic fallback selected by generate_tables:
        # ztrace uses the table method where supported, while the other
        # selectors use the Zech Frobenius/GCD table.
        if cubic == :ztrace && q <= DEG4_TABLE_MAX_Q
            generate_deg4_table(q; backend=backend)
        elseif q <= MAX_Q
            generate_zech_table(q; backend=backend)
        else
            nothing
        end
    else
        nothing
    end
    PointCountTable(q, nothing, quartic_table, backend)
end

function naive_point_count(f::MPolyRingElem, K::FqField;
                           cubic::Symbol = :ztrace,
                           quartic::Symbol = DEFAULT_CONVENIENCE_QUARTIC,
                           backend=_default_backend())
    t = _generate_dispatch_tables(f, Int(degree(K));
                                  cubic=cubic, quartic=quartic, backend=backend)
    naive_point_count(f, K, t; cubic = cubic, quartic = quartic, backend=backend)
end

naive_point_count(f::MPolyRingElem; kw...) = naive_point_count(f, base_ring(f); kw...)
