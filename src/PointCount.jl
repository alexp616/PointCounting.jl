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

"""
    PointCountTable
    PointCountTable(n::Int, cubic, quartic[, backend])

Scalar counting tables for the extension degree `n`. Construct them with
[`generate_tables`](@ref), or supply the method-specific tables explicitly.
The cubic slot accepts a Zech leader or cached Zech table. The quartic slot
accepts a degree-four lookup or cached Zech table. Either slot may be `nothing`
when unused by the selected method. The three-argument constructor infers the
backend from the quartic table, then the cubic table, then the default backend.
Both tables must match the counting degree and backend.
"""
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

# Metal implements generic counts with the exact Zech methods. Resolve the
# table selectors against the originally requested pair.
_metal_generic_cubic_method(q::Int, quartic::Symbol) =
    quartic == :deg4table || q > MAX_Q ? :ztrace : :zech

function _metal_generic_quartic_method(q::Int, cubic::Symbol)
    cubic == :ztrace && q <= DEG4_TABLE_MAX_Q && return :deg4table
    q <= MAX_Q ? :gcd : :generic
end

"""
    generate_tables(n::Int; cubic=:ztrace, quartic=:deg4table, backend)

Build a [`PointCountTable`](@ref) for scalar counts over `F_(3^n)`.
Pass matching method selectors to [`naive_point_count`](@ref) when overriding
the defaults. `cubic` accepts `:ztrace`, `:zech`, or `:generic`. `quartic`
accepts `:deg4table`, `:gcd`, or `:generic`. Above degree 9 the `:deg4table`
choice leaves the quartic slot empty. Zech case tables support degrees 1–11.
On Metal, `:generic` prepares the data for the exact Zech-based fallback.
"""
function generate_tables(q::Int; cubic::Symbol = :ztrace, quartic::Symbol = :deg4table,
                         backend=_default_backend())
    _validate_point_count_degree(q)
    if _is_metal_backend(backend) && (cubic == :generic || quartic == :generic)
        _validate_point_count_methods(cubic, quartic)
        resolved_quartic = quartic == :generic ? _metal_generic_quartic_method(q, cubic) : quartic
        if cubic == :generic
            # An explicitly requested GCD table is required in the eager build.
            cubic = quartic == :gcd ? :zech : _metal_generic_cubic_method(q, quartic)
        end
        quartic = resolved_quartic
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

# Zero means all four pure powers are present and the quartic method is needed.
function _cubic_coordinate(f::MPolyRingElem)
    iszero(coeff(f, [4, 0, 0, 0])) && return 1
    iszero(coeff(f, [0, 4, 0, 0])) && return 2
    iszero(coeff(f, [0, 0, 4, 0])) && return 3
    iszero(coeff(f, [0, 0, 0, 4])) && return 4
    return 0
end

can_use_cubic(f::MPolyRingElem) = !iszero(_cubic_coordinate(f))

# ------------------------------------------------------------
# Main dispatcher. Picks cubic vs quartic by the pure 4th-power
# coefficients, swapping a coordinate into w when that reaches the
# cubic path.
# ------------------------------------------------------------
"""
    naive_point_count(f, K::FqField, t::PointCountTable;
                      cubic=:ztrace, quartic=:deg4table, backend=t.backend)

Count projective zeros of `f` over the characteristic-three field `K` using
reusable scalar tables for `degree(K)`. A coordinate without a pure fourth
power is moved into the first slot for cubic counting when one is available.
Otherwise `quartic` selects the method. The tables must support the chosen
method and backend.
"""
function naive_point_count(f::MPolyRingElem, K::FqField, t::PointCountTable;
                           cubic::Symbol = :ztrace, quartic::Symbol = :deg4table,
                           backend=t.backend)
    q = Int(degree(K))
    _validate_point_count_degree(q)
    if t.q != q
        throw(ArgumentError("PointCountTable q=$(t.q) does not match field degree $q"))
    end

    _count_selected(f, K, t, _cubic_coordinate(f), cubic, quartic; backend=backend)
end

function _count_selected(f, K, t, coordinate::Int, cubic::Symbol, quartic::Symbol; backend)
    if iszero(coordinate)
        return _quartic_dispatch(f, K, t, quartic, t.q; backend=backend)
    end
    g = coordinate == 1 ? f : _swap_var1(f, coordinate)
    return _cubic_dispatch(g, K, t, cubic; backend=backend)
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
        return _gpu_naive_point_count(g, K, false; backend=backend, table=t.cubic)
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
        return _gpu_naive_point_count(f, K, true; backend=backend, table=t.quartic)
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

function _prepare_point_count(f::MPolyRingElem, q::Int;
                             cubic::Symbol, quartic::Symbol, backend)
    _validate_point_count_degree(q)
    _validate_point_count_methods(cubic, quartic)

    coordinate = _cubic_coordinate(f)
    if !iszero(coordinate)
        method = cubic == :generic && _is_metal_backend(backend) ?
                 _metal_generic_cubic_method(q, quartic) : cubic
        cubic_table = if method == :ztrace
            generate_zech_leader_table(q; backend=backend)
        elseif method == :zech
            generate_zech_table(q; backend=backend)
        else
            nothing
        end
        return coordinate, PointCountTable(q, cubic_table, nothing, backend)
    end

    method = quartic == :generic && _is_metal_backend(backend) ?
             _metal_generic_quartic_method(q, cubic) : quartic
    quartic_table = if method == :deg4table
        q <= DEG4_TABLE_MAX_Q ? generate_deg4_table(q; backend=backend) : nothing
    elseif method == :gcd
        generate_zech_table(q; backend=backend)
    else
        nothing
    end
    return coordinate, PointCountTable(q, nothing, quartic_table, backend)
end

# The benchmark measures table setup on its own.
_generate_dispatch_tables(f::MPolyRingElem, q::Int; cubic::Symbol, quartic::Symbol, backend) =
    last(_prepare_point_count(f, q; cubic=cubic, quartic=quartic, backend=backend))

"""
    naive_point_count(f, K::FqField; cubic=:ztrace, quartic=:gcd, backend)
    naive_point_count(f; cubic=:ztrace, quartic=:gcd, backend)

Count projective zeros of a homogeneous polynomial `f` in four variables
with coefficients that lift to the prime field of characteristic three.
The counting field defaults to `base_ring(f)`. This overload builds data for
the selected method on demand and uses the default backend when omitted.
"""
function naive_point_count(f::MPolyRingElem, K::FqField;
                           cubic::Symbol = :ztrace,
                           quartic::Symbol = DEFAULT_CONVENIENCE_QUARTIC,
                           backend=_default_backend())
    coordinate, t = _prepare_point_count(f, Int(degree(K));
                                        cubic=cubic, quartic=quartic, backend=backend)
    _count_selected(f, K, t, coordinate, cubic, quartic; backend=backend)
end

naive_point_count(f::MPolyRingElem; kw...) = naive_point_count(f, base_ring(f); kw...)
