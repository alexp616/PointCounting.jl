# ============================================================
# Zech logarithm arithmetic for F_{3^n}
#
# Elements represented as discrete-log indices (Int32):
#   a = α^i  →  stored as i
#   zero     →  ZECH_ZERO = -1
#
# Multiplication = log addition, inversion = log subtraction,
# addition = Zech table lookup.
# ============================================================

const ZECH_ZERO = Int32(-1)

# Log indices are nonnegative and below `order`. Keep the common Int32
# addition path, widening only if an Int32 sum wrapped at large supported
# field orders.
@inline function _zech_wrap_sum(a::Int32, b::Int32, order::Int32)
    s = a + b
    if s >= Int32(0)
        return s >= order ? s - order : s
    end
    s64 = Int64(a) + Int64(b)
    Int32(s64 >= order ? s64 - order : s64)
end

# ============================================================
# Data structure: precomputed tables for a specific F_{3^n}
# ============================================================

# The Zech table is the only field table the kernels touch; it is stored
# as UInt16 when the entries fit (q ≤ 10) so it stays resident in L1.
# "α^k + 1 = 0" is stored as the sentinel value `order` (not ZECH_ZERO),
# which is representable in both element types.
# log/exp tables are only needed host-side (building log-indexed case
# tables), so they stay on the CPU.
struct ZechFieldTable{T<:Union{UInt16, Int32}, V<:AbstractVector{T}}
    log_table::Vector{Int32}       # size q: log_table[idx+1] = log_α(element at index idx)
    exp_table::Vector{Int32}       # size q-1: exp_table[i+1] = index of α^i
    zech_table::V                  # size q-1: zech_table[i+1] = log(α^i + 1), or `order`
    order::Int32                    # q - 1
    half_order::Int32               # (q - 1) / 2
    q::Int64                        # 3^n
end

# ============================================================
# CPU table computation
# ============================================================

function compute_zech_field_table(n::Int; backend=_default_backend())
    mp = get_minpoly(n)
    FT = GF3Elem{n, mp}
    q = Int64(3)^n
    order = Int32(q - 1)
    half_order = order ÷ Int32(2)

    # Generator: Conway root α for n>1, element 2 for n=1
    if n == 1
        gen = GF3Elem{1, mp}((UInt8(2),))
    else
        gen = GF3Elem{n, mp}(ntuple(i -> i == 2 ? UInt8(1) : UInt8(0), Val(n)))
    end

    # Build exp_table: exp_table[i+1] = gf3elem_to_index(α^i) for i=0..q-2
    exp_cpu = Vector{Int32}(undef, q - 1)
    powers = Vector{typeof(gen)}(undef, q - 1)  # cache for zech computation
    current = one(FT)
    for i in 0:q-2
        powers[i+1] = current
        exp_cpu[i+1] = Int32(gf3elem_to_index(current))
        current = current * gen
    end

    # Build log_table: inverse of exp_table. log_table[idx+1] = i where α^i has index idx
    # log_table[1] = ZECH_ZERO (zero element at index 0)
    log_cpu = Vector{Int32}(undef, q)
    log_cpu[1] = ZECH_ZERO  # log(0) = sentinel
    for i in 0:q-2
        log_cpu[exp_cpu[i+1] + 1] = Int32(i)
    end

    # Build zech_table: zech_table[i+1] = log(α^i + 1) for i=0..q-2
    # (sentinel `order` marks α^i + 1 = 0)
    ZT = order <= Int32(typemax(UInt16)) ? UInt16 : Int32
    zech_cpu = Vector{ZT}(undef, q - 1)
    one_elem = one(FT)
    for i in 0:q-2
        sum_elem = powers[i+1] + one_elem
        if iszero(sum_elem)
            zech_cpu[i+1] = ZT(order)
        else
            idx = gf3elem_to_index(sum_elem)
            zech_cpu[i+1] = ZT(log_cpu[idx + 1])
        end
    end

    ZechFieldTable(
        log_cpu,
        exp_cpu,
        _backend_copy(backend, zech_cpu),
        order,
        half_order,
        q
    )
end

# ============================================================
# GPU-safe inline arithmetic
# ============================================================

@inline function zech_mul(a::Int32, b::Int32, order::Int32)
    (a == ZECH_ZERO || b == ZECH_ZERO) && return ZECH_ZERO
    _zech_wrap_sum(a, b, order)
end

@inline function _zech_monomial_powers(k::Int32, order::Int32)
    k2 = zech_mul(k, k, order)
    (Int32(0), k, k2, zech_mul(k2, k, order), zech_mul(k2, k2, order))
end

@inline _zech_monomial_powers(::Nothing, k::Int32, order::Int32) =
    _zech_monomial_powers(k, order)

@inline function _zech_monomial_powers(table, k::Int32, order::Int32)
    row = k + Int32(2)  # log -1 is the zero element
    @inbounds (Int32(0), k, table[row, 1], table[row, 2], table[row, 3])
end

@inline _zech_monomial_power(powers, exponent::UInt32) =
    @inbounds powers[min(exponent, UInt32(4)) + UInt32(1)]

@inline function zech_inv(a::Int32, order::Int32)
    # a == ZECH_ZERO should not happen (inv of zero is undefined)
    return order - a
end

@inline function zech_neg(a::Int32, half_order::Int32, order::Int32)
    a == ZECH_ZERO && return ZECH_ZERO
    _zech_wrap_sum(a, half_order, order)
end

@inline function zech_add(a::Int32, b::Int32, zech_table, order::Int32)
    a == ZECH_ZERO && return b
    b == ZECH_ZERO && return a
    # α^a + α^b = α^b · (α^{a-b} + 1) = α^{b + Z(a-b)}
    d = a - b
    if d < Int32(0)
        d += order
    end
    z = Int32(@inbounds zech_table[d + 1])
    z == order && return ZECH_ZERO   # sentinel: α^{a-b} + 1 = 0
    _zech_wrap_sum(b, z, order)
end

@inline function zech_sub(a::Int32, b::Int32, zech_table, half_order::Int32, order::Int32)
    neg_b = zech_neg(b, half_order, order)
    return zech_add(a, neg_b, zech_table, order)
end

@inline function zech_pow(a::Int32, k::Int64, order::Int32)
    a == ZECH_ZERO && return ZECH_ZERO
    # log(a^k) = k * log(a) mod order
    r = (Int64(a) * k) % Int64(order)
    return Int32(r)
end

@inline zech_iszero(a::Int32) = a == ZECH_ZERO
@inline zech_isone(a::Int32) = a == Int32(0)
