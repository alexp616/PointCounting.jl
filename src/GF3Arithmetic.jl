# ============================================================
# F_3 scalar operations — work on UInt8 ∈ {0, 1, 2}
# ============================================================

@inline add3(a::UInt8, b::UInt8) = (s = a + b; s >= 0x3 ? s - 0x3 : s)
@inline sub3(a::UInt8, b::UInt8) = a >= b ? a - b : a - b + 0x3
@inline mul3(a::UInt8, b::UInt8) = (a * b) % UInt8(3)
@inline neg3(a::UInt8) = a == 0x0 ? 0x0 : 0x3 - a

# ============================================================
# GF3Elem{N, MP} — element of F_{3^N}
#
# Represents a₀ + a₁α + … + a_{N-1}αᴺ⁻¹  where each aᵢ ∈ {0,1,2}.
# MP::NTuple{N,UInt8} holds the non-leading coefficients of the
# Conway defining polynomial:  αᴺ + MP[N]αᴺ⁻¹ + … + MP[1] = 0
# (1-indexed Julia order: MP[i] is the coefficient of α^{i-1})
# ============================================================

struct GF3Elem{N, MP}
    c::NTuple{N, UInt8}
end

# Convenience constructors
@inline GF3Elem{N, MP}(v::Integer) where {N, MP} =
    GF3Elem{N, MP}(ntuple(i -> i == 1 ? UInt8(v % 3) : UInt8(0), Val(N)))

@inline Base.zero(::Type{GF3Elem{N, MP}}) where {N, MP} =
    GF3Elem{N, MP}(ntuple(_ -> UInt8(0), Val(N)))

@inline Base.one(::Type{GF3Elem{N, MP}}) where {N, MP} =
    GF3Elem{N, MP}(ntuple(i -> i == 1 ? UInt8(1) : UInt8(0), Val(N)))

@inline Base.iszero(a::GF3Elem) = all(==(0x0), a.c)
@inline Base.isone(a::T) where T <: GF3Elem = a == one(T)

# Equality
@inline Base.:(==)(a::GF3Elem{N,MP}, b::GF3Elem{N,MP}) where {N,MP} = a.c == b.c

# ============================================================
# Addition and subtraction — component-wise mod 3
# ============================================================

@generated function Base.:+(a::GF3Elem{N, MP}, b::GF3Elem{N, MP}) where {N, MP}
    terms = [:(add3(a.c[$i], b.c[$i])) for i in 1:N]
    :(GF3Elem{$N, $MP}(($(terms...),)))
end

@generated function Base.:-(a::GF3Elem{N, MP}, b::GF3Elem{N, MP}) where {N, MP}
    terms = [:(sub3(a.c[$i], b.c[$i])) for i in 1:N]
    :(GF3Elem{$N, $MP}(($(terms...),)))
end

@generated function Base.:-(a::GF3Elem{N, MP}) where {N, MP}
    terms = [:(neg3(a.c[$i])) for i in 1:N]
    :(GF3Elem{$N, $MP}(($(terms...),)))
end

# ============================================================
# Multiplication — polynomial convolution + reduction mod MP
#
# Generated once per (N, MP) specialization; all loops unrolled.
# ============================================================

@generated function Base.:*(a::GF3Elem{N, MP}, b::GF3Elem{N, MP}) where {N, MP}
    # Declare convolution variables p_0 … p_{2N-2}
    stmts = Expr[]
    for k in 0:2N-2
        push!(stmts, :($(Symbol(:p_, k)) = UInt8(0)))
    end

    # Accumulate products
    for i in 0:N-1, j in 0:N-1
        pk = Symbol(:p_, i + j)
        push!(stmts, :($pk = add3($pk, mul3(a.c[$(i+1)], b.c[$(j+1)]))))
    end

    # Reduce: for k = 2N-2 down to N, eliminate x^k using α^N = -MP[1] - MP[2]α - …
    for k in 2N-2:-1:N
        pk = Symbol(:p_, k)
        for j in 0:N-1
            mp_val = MP[j+1]   # compile-time constant
            pj = Symbol(:p_, k - N + j)
            push!(stmts, :($pj = sub3($pj, mul3($pk, $(mp_val)))))
        end
        push!(stmts, :($pk = UInt8(0)))
    end

    result_syms = [Symbol(:p_, k) for k in 0:N-1]
    push!(stmts, :(return GF3Elem{$N, $MP}(($(result_syms...),))))
    Expr(:block, stmts...)
end

# Scalar multiplication by an F_3 element
@generated function scale(s::UInt8, a::GF3Elem{N, MP}) where {N, MP}
    terms = [:(mul3(s, a.c[$i])) for i in 1:N]
    :(GF3Elem{$N, $MP}(($(terms...),)))
end

# ============================================================
# Inversion via Fermat's little theorem:  a⁻¹ = a^{3^N - 2}
# Uses only field multiplication — GPU-compatible.
# ============================================================

function Base.inv(a::GF3Elem{N, MP}) where {N, MP}
    # q = 3^N; a^{q-1} = 1 for nonzero a, so a^{q-2} = a^{-1}
    k = Int64(3)^N - Int64(2)
    _pow_positive(a, k)
end

# Square-and-multiply with a positive exponent (no closures, GPU-safe)
function _pow_positive(a::T, k::Int64) where T <: GF3Elem
    b = one(T)
    while k > 0
        if (k & Int64(1)) != Int64(0)
            b = b * a
        end
        a = a * a
        k = k >> 1
    end
    b
end

# Fast exponentiation (non-negative only; negative exponents not needed on GPU)
function Base.:^(a::T, k::Integer) where T <: GF3Elem
    k == 0  && return one(T)
    k == 1  && return a
    k < 0   && error("negative exponent in GF3Elem ^ not supported on GPU")
    _pow_positive(a, Int64(k))
end

# ============================================================
# Element → integer index (base-3 digits, 0-based)
# @generated so all NTuple indexing is at compile-time (GPU-safe)
# ============================================================

@generated function gf3elem_to_index(a::GF3Elem{N, MP}) where {N, MP}
    stmts = Expr[]
    push!(stmts, :(idx = Int64(0)))
    for k in N:-1:1
        push!(stmts, :(idx = idx * Int64(3) + Int64(a.c[$k])))
    end
    push!(stmts, :(return idx))
    Expr(:block, stmts...)
end

# ============================================================
# CPU helper: get the Conway minpoly for F_{3^n}
# Returns NTuple{n, UInt8} of non-leading coefficients.
# ============================================================

function get_minpoly(n::Int)
    n == 1 && return (UInt8(2),)   # Conway poly for F_3 is x+2; non-leading coeff = 2
    coeffs = GaloisFields.conwaypolynomial(3, n)   # [c_0, c_1, …, c_{n-1}, 1]
    NTuple{n, UInt8}(UInt8.(mod.(coeffs[1:n], 3)))
end
