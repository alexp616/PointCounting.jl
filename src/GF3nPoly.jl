# ============================================================
# GF3nPoly{N, MP} — univariate polynomial over F_{3^N}
#
# Stores up to 7 coefficients (indices 1..7 = degrees 0..6).
# `deg` is the actual degree (-1 for the zero polynomial).
# ============================================================

const POLY_SLOTS = 7

struct GF3nPoly{N, MP}
    c::NTuple{POLY_SLOTS, GF3Elem{N, MP}}
    # Int64 (not Int32) so the struct is 8-byte aligned: LLVM merges
    # local-memory spill stores of this struct into 8-byte writes, which
    # trap on misaligned addresses if the alloca is only 4-byte aligned.
    deg::Int64
end

@inline _zero_elem(::Type{GF3Elem{N, MP}}) where {N, MP} = zero(GF3Elem{N, MP})

# ============================================================
# Degree helper — uses only compile-time indices; GPU-safe.
# ============================================================

@inline function _find_degree(c::NTuple{POLY_SLOTS, GF3Elem{N, MP}}) where {N, MP}
    iszero(c[7]) || return Int32(6)
    iszero(c[6]) || return Int32(5)
    iszero(c[5]) || return Int32(4)
    iszero(c[4]) || return Int32(3)
    iszero(c[3]) || return Int32(2)
    iszero(c[2]) || return Int32(1)
    iszero(c[1]) || return Int32(0)
    return Int32(-1)
end

# ============================================================
# Constructors
# ============================================================

function poly_zero(::Type{GF3Elem{N, MP}}) where {N, MP}
    z = _zero_elem(GF3Elem{N, MP})
    GF3nPoly{N, MP}(ntuple(_ -> z, Val(POLY_SLOTS)), Int32(-1))
end

# Construct from a length-D coefficient tuple (lower index = lower degree)
function poly_from_coeffs(cs::NTuple{D, GF3Elem{N, MP}}) where {D, N, MP}
    z = _zero_elem(GF3Elem{N, MP})
    padded = ntuple(i -> i <= D ? cs[i] : z, Val(POLY_SLOTS))
    GF3nPoly{N, MP}(padded, _find_degree(padded))
end

# Polynomial w (degree 1)
function poly_w(::Type{GF3Elem{N, MP}}) where {N, MP}
    z = _zero_elem(GF3Elem{N, MP})
    o = one(GF3Elem{N, MP})
    c = ntuple(i -> i == 2 ? o : z, Val(POLY_SLOTS))
    GF3nPoly{N, MP}(c, Int32(1))
end

@inline poly_iszero(p::GF3nPoly) = p.deg < 0

# ============================================================
# Addition / subtraction — compile-time indices, GPU-safe
# ============================================================

function poly_add(p::GF3nPoly{N, MP}, q::GF3nPoly{N, MP}) where {N, MP}
    c = ntuple(i -> p.c[i] + q.c[i], Val(POLY_SLOTS))
    GF3nPoly{N, MP}(c, _find_degree(c))
end

function poly_sub(p::GF3nPoly{N, MP}, q::GF3nPoly{N, MP}) where {N, MP}
    c = ntuple(i -> p.c[i] - q.c[i], Val(POLY_SLOTS))
    GF3nPoly{N, MP}(c, _find_degree(c))
end

# ============================================================
# Multiplication — @generated fully unrolls all indices
# (result degree ≤ 6, must fit in POLY_SLOTS = 7)
# ============================================================

@generated function poly_mul(p::GF3nPoly{N, MP}, q::GF3nPoly{N, MP}) where {N, MP}
    stmts = Expr[]

    # Initialise accumulator variables acc1 … acc7
    for k in 1:POLY_SLOTS
        push!(stmts, :($(Symbol(:acc, k)) = _zero_elem(GF3Elem{$N, $MP})))
    end

    # Accumulate: accᵢ += p.c[j] * q.c[k]  where  j + k - 1 == i
    for j in 1:POLY_SLOTS, k in 1:POLY_SLOTS
        i = j + k - 1
        i > POLY_SLOTS && continue
        ai = Symbol(:acc, i)
        push!(stmts, :($ai = $ai + p.c[$j] * q.c[$k]))
    end

    result = [Symbol(:acc, k) for k in 1:POLY_SLOTS]
    push!(stmts, :(c = ($(result...),)))
    push!(stmts, :(return GF3nPoly{$N, $MP}(c, _find_degree(c))))
    Expr(:block, stmts...)
end

# ============================================================
# Reduction: p mod g  (g must be monic and nonzero)
#
# Written with explicit named variables (c1..c7, g1..g5) to
# avoid any runtime NTuple indexing — required for GPU kernels.
# ============================================================

function poly_reduce(p::GF3nPoly{N, MP}, g::GF3nPoly{N, MP}) where {N, MP}
    poly_iszero(g) && return p
    dg = g.deg
    dg <= 0 && return poly_zero(GF3Elem{N, MP})

    z = _zero_elem(GF3Elem{N, MP})

    # Unpack with static indices
    c1 = p.c[1]; c2 = p.c[2]; c3 = p.c[3]; c4 = p.c[4]
    c5 = p.c[5]; c6 = p.c[6]; c7 = p.c[7]
    g1 = g.c[1]; g2 = g.c[2]; g3 = g.c[3]; g4 = g.c[4]
    # g.c[dg+1] == one (monic); not needed explicitly

    # Eliminate degree 6 (shift = 6 - dg)
    if p.deg >= 6
        lc = c7
        if !iszero(lc)
            if dg == 1
                c6 = c6 - lc * g1
            elseif dg == 2
                c5 = c5 - lc * g1; c6 = c6 - lc * g2
            elseif dg == 3
                c4 = c4 - lc * g1; c5 = c5 - lc * g2; c6 = c6 - lc * g3
            else  # dg == 4
                c3 = c3 - lc * g1; c4 = c4 - lc * g2
                c5 = c5 - lc * g3; c6 = c6 - lc * g4
            end
        end
        c7 = z
    end

    # Eliminate degree 5 (shift = 5 - dg)
    if p.deg >= 5
        lc = c6
        if !iszero(lc)
            if dg == 1
                c5 = c5 - lc * g1
            elseif dg == 2
                c4 = c4 - lc * g1; c5 = c5 - lc * g2
            elseif dg == 3
                c3 = c3 - lc * g1; c4 = c4 - lc * g2; c5 = c5 - lc * g3
            else  # dg == 4
                c2 = c2 - lc * g1; c3 = c3 - lc * g2
                c4 = c4 - lc * g3; c5 = c5 - lc * g4
            end
        end
        c6 = z
    end

    # Eliminate degree 4 (shift = 4 - dg)
    if p.deg >= 4 && 4 >= dg
        lc = c5
        if !iszero(lc)
            if dg == 1
                c4 = c4 - lc * g1
            elseif dg == 2
                c3 = c3 - lc * g1; c4 = c4 - lc * g2
            elseif dg == 3
                c2 = c2 - lc * g1; c3 = c3 - lc * g2; c4 = c4 - lc * g3
            else  # dg == 4
                c1 = c1 - lc * g1; c2 = c2 - lc * g2
                c3 = c3 - lc * g3; c4 = c4 - lc * g4
            end
        end
        c5 = z
    end

    # Eliminate degree 3 (only if dg <= 3)
    if p.deg >= 3 && 3 >= dg
        lc = c4
        if !iszero(lc)
            if dg == 1
                c3 = c3 - lc * g1
            elseif dg == 2
                c2 = c2 - lc * g1; c3 = c3 - lc * g2
            else  # dg == 3
                c1 = c1 - lc * g1; c2 = c2 - lc * g2; c3 = c3 - lc * g3
            end
        end
        c4 = z
    end

    # Eliminate degree 2 (only if dg <= 2)
    if p.deg >= 2 && 2 >= dg
        lc = c3
        if !iszero(lc)
            if dg == 1
                c2 = c2 - lc * g1
            else  # dg == 2
                c1 = c1 - lc * g1; c2 = c2 - lc * g2
            end
        end
        c3 = z
    end

    # Eliminate degree 1 (only if dg == 1)
    if p.deg >= 1 && 1 >= dg
        lc = c2
        if !iszero(lc)
            c1 = c1 - lc * g1
        end
        c2 = z
    end

    c = (c1, c2, c3, c4, c5, c6, c7)
    GF3nPoly{N, MP}(c, _find_degree(c))
end

# ============================================================
# Multiply then immediately reduce (the common case)
# ============================================================

@inline poly_mulmod(p::GF3nPoly, q::GF3nPoly, g::GF3nPoly) =
    poly_reduce(poly_mul(p, q), g)

# ============================================================
# Make monic — compile-time indices; GPU-safe
# ============================================================

# Return the leading coefficient without runtime NTuple indexing.
@inline function _leading_coeff(p::GF3nPoly{N, MP}) where {N, MP}
    d = p.deg
    d == 0 && return p.c[1]
    d == 1 && return p.c[2]
    d == 2 && return p.c[3]
    d == 3 && return p.c[4]
    d == 4 && return p.c[5]
    d == 5 && return p.c[6]
    return p.c[7]
end

function poly_make_monic(p::GF3nPoly{N, MP}) where {N, MP}
    poly_iszero(p) && return p
    lc_inv = inv(_leading_coeff(p))
    c = ntuple(i -> lc_inv * p.c[i], Val(POLY_SLOTS))
    GF3nPoly{N, MP}(c, p.deg)
end

# ============================================================
# Euclidean GCD — returns the degree of gcd(a, b)
# ============================================================

function poly_gcd_deg(a::GF3nPoly{N, MP}, b::GF3nPoly{N, MP}) where {N, MP}
    if a.deg < b.deg
        a, b = b, a
    end
    while !poly_iszero(b)
        b = poly_make_monic(b)
        a = poly_reduce(a, b)
        a, b = b, a
    end
    return Int32(a.deg)
end

# ============================================================
# Frobenius: compute w^{3^n} mod g  by iterating P ↦ P³ mod g
# ============================================================

function frobenius_mod_g(g::GF3nPoly{N, MP}, n::Int) where {N, MP}
    P = poly_w(GF3Elem{N, MP})
    for _ in 1:n
        P2 = poly_mulmod(P, P, g)
        P  = poly_mulmod(P2, P, g)
    end
    return P
end

# ============================================================
# Count roots of g(w) in F_{3^n}
# ============================================================

function count_roots(g::GF3nPoly{N, MP}, n::Int) where {N, MP}
    poly_iszero(g) && return Int32(Int64(3)^n)
    g.deg == 0     && return Int32(0)

    R = frobenius_mod_g(g, n)
    h = poly_sub(R, poly_w(GF3Elem{N, MP}))
    return poly_gcd_deg(h, g)
end
