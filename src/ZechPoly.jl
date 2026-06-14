# ============================================================
# Zech-log univariate polynomials over F_{3^n}
#
# A GPU-safe port of GF3nPoly: coefficients are stored as Zech
# logs (Int32, ZECH_ZERO = -1 for a zero coefficient) instead of
# GF3Elem.  Field operations are threaded through as arguments
# (zech_table / half_order / order) since the addition table cannot
# live in a global on the device.
#
# Used by the degree-4 (nonzero-w^4) point-counting path, where the
# case-analysis tables of zeros.md do not apply and root counting
# falls back to Frobenius + GCD.
# ============================================================

# 7 coefficient slots: g(w) has degree ≤ 4, products before
# reduction reach degree ≤ 6 (same bound as GF3nPoly).
struct ZPoly
    c::NTuple{POLY_SLOTS, Int32}   # Zech logs, ZECH_ZERO for a zero coeff
    deg::Int64                     # Int64 for 8-byte alignment (see GF3nPoly note)
end

# ============================================================
# Degree helper — compile-time indices only, GPU-safe
# ============================================================

@inline function _zfind_degree(c::NTuple{POLY_SLOTS, Int32})
    c[7] != ZECH_ZERO && return Int64(6)
    c[6] != ZECH_ZERO && return Int64(5)
    c[5] != ZECH_ZERO && return Int64(4)
    c[4] != ZECH_ZERO && return Int64(3)
    c[3] != ZECH_ZERO && return Int64(2)
    c[2] != ZECH_ZERO && return Int64(1)
    c[1] != ZECH_ZERO && return Int64(0)
    return Int64(-1)
end

# ============================================================
# Constructors
# ============================================================

@inline function zpoly_from5(c0::Int32, c1::Int32, c2::Int32, c3::Int32, c4::Int32)
    c = (c0, c1, c2, c3, c4, ZECH_ZERO, ZECH_ZERO)
    ZPoly(c, _zfind_degree(c))
end

@inline function zpoly_w()
    # w  ↔  coefficient of degree 1 is one (log 0)
    c = (ZECH_ZERO, Int32(0), ZECH_ZERO, ZECH_ZERO, ZECH_ZERO, ZECH_ZERO, ZECH_ZERO)
    ZPoly(c, Int64(1))
end

@inline zpoly_iszero(p::ZPoly) = p.deg < 0

# ============================================================
# Subtraction — compile-time indices, GPU-safe
# ============================================================

@inline function zpoly_sub(p::ZPoly, q::ZPoly, zt, half_order::Int32, order::Int32)
    c = ntuple(i -> zech_sub(p.c[i], q.c[i], zt, half_order, order), Val(POLY_SLOTS))
    ZPoly(c, _zfind_degree(c))
end

# ============================================================
# Multiplication — @generated, fully unrolled (result degree ≤ 6)
# ============================================================

@generated function zpoly_mul(p::ZPoly, q::ZPoly, zt, order::Int32)
    stmts = Expr[]
    for k in 1:POLY_SLOTS
        push!(stmts, :($(Symbol(:acc, k)) = ZECH_ZERO))
    end
    for j in 1:POLY_SLOTS, k in 1:POLY_SLOTS
        i = j + k - 1
        i > POLY_SLOTS && continue
        ai = Symbol(:acc, i)
        push!(stmts, :($ai = zech_add($ai, zech_mul(p.c[$j], q.c[$k], order), zt, order)))
    end
    result = [Symbol(:acc, k) for k in 1:POLY_SLOTS]
    push!(stmts, :(c = ($(result...),)))
    push!(stmts, :(return ZPoly(c, _zfind_degree(c))))
    Expr(:block, stmts...)
end

# ============================================================
# Reduction: p mod g  (g monic, nonzero) — explicit named vars,
# a direct translation of GF3nPoly.poly_reduce.
# ============================================================

function zpoly_reduce(p::ZPoly, g::ZPoly, zt, half_order::Int32, order::Int32)
    zpoly_iszero(g) && return p
    dg = g.deg
    if dg <= 0
        return ZPoly(ntuple(_ -> ZECH_ZERO, Val(POLY_SLOTS)), Int64(-1))
    end

    z = ZECH_ZERO

    c1 = p.c[1]; c2 = p.c[2]; c3 = p.c[3]; c4 = p.c[4]
    c5 = p.c[5]; c6 = p.c[6]; c7 = p.c[7]
    g1 = g.c[1]; g2 = g.c[2]; g3 = g.c[3]; g4 = g.c[4]

    # cX -= lc * gY  in Zech logs
    sm(a, b, lc) = zech_sub(a, zech_mul(b, lc, order), zt, half_order, order)

    # Eliminate degree 6
    if p.deg >= 6
        lc = c7
        if lc != z
            if dg == 1
                c6 = sm(c6, g1, lc)
            elseif dg == 2
                c5 = sm(c5, g1, lc); c6 = sm(c6, g2, lc)
            elseif dg == 3
                c4 = sm(c4, g1, lc); c5 = sm(c5, g2, lc); c6 = sm(c6, g3, lc)
            else
                c3 = sm(c3, g1, lc); c4 = sm(c4, g2, lc); c5 = sm(c5, g3, lc); c6 = sm(c6, g4, lc)
            end
        end
        c7 = z
    end

    # Eliminate degree 5
    if p.deg >= 5
        lc = c6
        if lc != z
            if dg == 1
                c5 = sm(c5, g1, lc)
            elseif dg == 2
                c4 = sm(c4, g1, lc); c5 = sm(c5, g2, lc)
            elseif dg == 3
                c3 = sm(c3, g1, lc); c4 = sm(c4, g2, lc); c5 = sm(c5, g3, lc)
            else
                c2 = sm(c2, g1, lc); c3 = sm(c3, g2, lc); c4 = sm(c4, g3, lc); c5 = sm(c5, g4, lc)
            end
        end
        c6 = z
    end

    # Eliminate degree 4
    if p.deg >= 4 && 4 >= dg
        lc = c5
        if lc != z
            if dg == 1
                c4 = sm(c4, g1, lc)
            elseif dg == 2
                c3 = sm(c3, g1, lc); c4 = sm(c4, g2, lc)
            elseif dg == 3
                c2 = sm(c2, g1, lc); c3 = sm(c3, g2, lc); c4 = sm(c4, g3, lc)
            else
                c1 = sm(c1, g1, lc); c2 = sm(c2, g2, lc); c3 = sm(c3, g3, lc); c4 = sm(c4, g4, lc)
            end
        end
        c5 = z
    end

    # Eliminate degree 3 (only if dg <= 3)
    if p.deg >= 3 && 3 >= dg
        lc = c4
        if lc != z
            if dg == 1
                c3 = sm(c3, g1, lc)
            elseif dg == 2
                c2 = sm(c2, g1, lc); c3 = sm(c3, g2, lc)
            else
                c1 = sm(c1, g1, lc); c2 = sm(c2, g2, lc); c3 = sm(c3, g3, lc)
            end
        end
        c4 = z
    end

    # Eliminate degree 2 (only if dg <= 2)
    if p.deg >= 2 && 2 >= dg
        lc = c3
        if lc != z
            if dg == 1
                c2 = sm(c2, g1, lc)
            else
                c1 = sm(c1, g1, lc); c2 = sm(c2, g2, lc)
            end
        end
        c3 = z
    end

    # Eliminate degree 1 (only if dg == 1)
    if p.deg >= 1 && 1 >= dg
        lc = c2
        if lc != z
            c1 = sm(c1, g1, lc)
        end
        c2 = z
    end

    c = (c1, c2, c3, c4, c5, c6, c7)
    ZPoly(c, _zfind_degree(c))
end

@inline zpoly_mulmod(p::ZPoly, q::ZPoly, g::ZPoly, zt, half_order::Int32, order::Int32) =
    zpoly_reduce(zpoly_mul(p, q, zt, order), g, zt, half_order, order)

# ============================================================
# Make monic — compile-time indices, GPU-safe
# ============================================================

@inline function _zleading_coeff(p::ZPoly)
    d = p.deg
    d == 0 && return p.c[1]
    d == 1 && return p.c[2]
    d == 2 && return p.c[3]
    d == 3 && return p.c[4]
    d == 4 && return p.c[5]
    d == 5 && return p.c[6]
    return p.c[7]
end

function zpoly_make_monic(p::ZPoly, order::Int32)
    zpoly_iszero(p) && return p
    lc_inv = zech_inv(_zleading_coeff(p), order)
    c = ntuple(i -> zech_mul(lc_inv, p.c[i], order), Val(POLY_SLOTS))
    ZPoly(c, p.deg)
end

# ============================================================
# Euclidean GCD — returns deg(gcd(a, b))
# ============================================================

function zpoly_gcd_deg(a::ZPoly, b::ZPoly, zt, half_order::Int32, order::Int32)
    if a.deg < b.deg
        a, b = b, a
    end
    while !zpoly_iszero(b)
        b = zpoly_make_monic(b, order)
        a = zpoly_reduce(a, b, zt, half_order, order)
        a, b = b, a
    end
    return a.deg
end

# ============================================================
# Frobenius: w^{3^q} mod g  via q iterations of P ↦ P³ mod g
# ============================================================

@inline function zfrobenius_mod_g(g::ZPoly, q::Int, zt, half_order::Int32, order::Int32)
    P = zpoly_w()
    for _ in 1:q
        P2 = zpoly_mulmod(P, P, g, zt, half_order, order)
        P  = zpoly_mulmod(P2, P, g, zt, half_order, order)
    end
    return P
end

# ============================================================
# Count roots of a monic g (degree given by g.deg) in F_{3^q}
# ============================================================

@inline function zcount_roots(g::ZPoly, q::Int, q_pow::Int64,
                              zt, half_order::Int32, order::Int32)
    zpoly_iszero(g) && return Int32(q_pow)   # zero poly: every element is a root
    g.deg == 0      && return Int32(0)       # nonzero constant: no roots

    R = zfrobenius_mod_g(g, q, zt, half_order, order)
    h = zpoly_sub(R, zpoly_w(), zt, half_order, order)
    return Int32(zpoly_gcd_deg(h, g, zt, half_order, order))
end
