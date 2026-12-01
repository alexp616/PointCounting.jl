# ============================================================
# Degree-4 (nonzero-w^4) point counting via a 2-D lookup table.
#
# In characteristic 3 a quartic can be DEPRESSED (the w³ term is
# removable since 4 ≡ 1): g monic = w⁴+a w³+b w²+c w+d  →  by
# w = y - a  →  y⁴ + p y² + q_lin y + r with
#     p = b,  q_lin = -a³ + a·b + c,  r = a²·b - a·c + d.
# Cube roots are unique in char 3, so when q_lin ≠ 0 we scale
# y = μ u with μ = q_lin^{1/3} to force the linear coeff to 1:
#     u⁴ + p' u² + u + r',   p' = p·μ⁻², r' = r·μ⁻⁴.
# (p', r') is a COMPLETE scaling invariant (verified, updated_zeros.md
# Part II), so the root count is a 2-D table lookup indexed by it.
# The rare q_lin = 0 sub-case falls back to Frobenius + GCD.
#
# Replaces the per-thread Frobenius+GCD of GPUCountingZechDeg4.jl for
# moderate q (the 2-D table is O((3^q)²) memory).  Reuses the Zech
# leaders + per-leader hoisting + warp reduction from that file.
# ============================================================

const DEG4_TABLE_MAX_Q = 9      # (3^9)² UInt8 ≈ 387 MB on the GPU

struct Deg4CachedTable{LT<:ZechLeaderTable, T<:AbstractVector{UInt8}, C<:AbstractVector{Int32}}
    leader::LT
    table2d::T # log-indexed: slot 0 = zero element, slot k+1 = α^k,
                                # entry[pslot*dim + rslot + 1] = #roots(u⁴+p'u²+u+r')
    cbrt_log::C # cbrt_log[k+1] = (k·3⁻¹) mod order = log of (α^k)^{1/3};
                                # replaces a per-thread 64-bit modulo with an O(1) lookup
    dim::Int64                  # = 3^q (number of slots per axis)
    inv3::Int64                 # 3⁻¹ mod (3^q − 1), for the cube root μ = q_lin^{1/3}
    q::Int
end

# ------------------------------------------------------------
# CPU build of the log-indexed 2-D table (O(3^{2n}); one-time).
# Scatter over (u, p'): the r' making u a root of u⁴+p'u²+u+r'
# is r' = -(u⁴ + p'·u² + u); increment table[slot(p'), slot(r')].
# ------------------------------------------------------------
function compute_deg4_table_log(q::Int, ft::ZechFieldTable)
    _compute_deg4_table_log(q, ft, GF3Elem{q, get_minpoly(q)})
end

function _compute_deg4_table_log(q::Int, ft::ZechFieldTable, ::Type{FT}) where FT
    order = Int64(3)^q - 1
    dim   = order + 1                       # = 3^q slots per axis

    # element by index, and its log-slot
    elts = Vector{FT}(undef, dim)
    slot = Vector{Int64}(undef, dim)        # slot[idx+1] = log-slot of element idx
    lt = ft.log_table
    for idx in 0:order
        elts[idx + 1] = index_to_gf3elem(Int64(idx), FT)
        lg = lt[idx + 1]
        slot[idx + 1] = lg == ZECH_ZERO ? Int64(0) : Int64(lg) + 1
    end

    table = zeros(UInt8, dim * dim)
    for ui in 0:order
        u  = elts[ui + 1]
        u2 = u * u
        u4 = u2 * u2
        for pj in 0:order
            pp = elts[pj + 1]
            rp = -(u4 + pp * u2 + u)
            ri = gf3elem_to_index(rp)
            @inbounds table[slot[pj + 1] * dim + slot[ri + 1] + 1] += UInt8(1)
        end
    end
    table
end

function generate_deg4_table(q::Int; backend=_default_backend())
    if q < 1 || q > DEG4_TABLE_MAX_Q
        throw(ArgumentError("generate_deg4_table: q=$q outside [1, $DEG4_TABLE_MAX_Q]"))
    end
    _generate_deg4_table(generate_zech_leader_table(q; backend=backend), backend)
end

function _generate_deg4_table(leader::ZechLeaderTable, backend)
    q = leader.q
    order  = Int64(3)^q - 1
    table  = compute_deg4_table_log(q, leader.field_table)
    inv3   = Int64(invmod(3, order == 0 ? 1 : order))   # order=0 only at q=1 → trivial
    dim    = order + 1
    # cube-root log table: μ = q_lin^{1/3} has log (q_lin·3⁻¹) mod order.
    cbrt   = Int32[Int32((k * inv3) % (order == 0 ? 1 : order)) for k in 0:order-1]
    Deg4CachedTable(leader, _backend_copy(backend, table), _backend_copy(backend, cbrt), dim, inv3, q)
end

# ------------------------------------------------------------
# Per-thread root count of the quartic g0+g1 w+…+g4 w⁴ (g4 ≠ 0)
# via depress → scale-by-q_lin^{1/3} → table lookup.
# ------------------------------------------------------------
@inline function _count_roots_deg4_table(g0::Int32, g1::Int32, g2::Int32, g3::Int32, g4::Int32,
                                         table2d, cbrt_log, dim::Int64,
                                         zech_table, half_order::Int32, order::Int32,
                                         q::Int, q_pow::Int64)
    inv4 = zech_inv(g4, order)
    a = zech_mul(g3, inv4, order)
    b = zech_mul(g2, inv4, order)
    c = zech_mul(g1, inv4, order)
    d = zech_mul(g0, inv4, order)

    # depress: p = b, q_lin = -a³ + a·b + c, r = a²·b - a·c + d
    a2 = zech_mul(a, a, order)
    a3 = zech_mul(a2, a, order)
    p = b
    q_lin = zech_add(zech_add(zech_neg(a3, half_order, order),
                              zech_mul(a, b, order), zech_table, order),
                     c, zech_table, order)
    r = zech_add(zech_sub(zech_mul(a2, b, order),
                          zech_mul(a, c, order), zech_table, half_order, order),
                 d, zech_table, order)

    if zech_iszero(q_lin)
        # depressed linear coeff vanishes — can't scale; fall back.
        return _count_roots_deg4_zech(g0, g1, g2, g3, g4,
                                      zech_table, half_order, order, q, q_pow)
    end

    # μ = q_lin^{1/3}: unique cube root, log = q_lin·3⁻¹ mod order (table lookup)
    mu  = @inbounds cbrt_log[q_lin + 1]
    im  = zech_inv(mu, order)
    im2 = zech_mul(im, im, order)
    im4 = zech_mul(im2, im2, order)
    pp  = zech_mul(p, im2, order)        # p' = p·μ⁻²
    rr  = zech_mul(r, im4, order)        # r' = r·μ⁻⁴

    pslot = zech_iszero(pp) ? Int64(0) : Int64(pp) + 1
    rslot = zech_iszero(rr) ? Int64(0) : Int64(rr) + 1
    return Int32(@inbounds table2d[pslot * dim + rslot + 1])
end

# ============================================================
# 3D kernel — same per-leader hoisting / Horner build of g0..g4
# as zech_npc_kernel_3d_deg4, but the root call is the table path.
# ============================================================
function deg4table_npc_kernel_3d(counter,
                                 y_coefficients,
                                 zech_table,
                                 table2d, cbrt_log, dim::Int64,
                                 leaders, leader_sizes, leader_steps, leader_reps,
                                 half_order::Int32, order::Int32,
                                 q::Int, q_pow::Int64,
                                 chunks_per_leader::Int64,
                                 total_items::Int64)
    tid    = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = Int64(gridDim().x) * blockDim().x

    acc = Int64(0)

    item = Int64(tid)
    while item <= total_items
        acc += _zech_quartic_chunk_count(Val(:table), item, y_coefficients,
                                          zech_table, table2d, cbrt_log, dim,
                                          leaders, leader_sizes, leader_steps, leader_reps,
                                          half_order, order, q, q_pow, chunks_per_leader)
        item += stride
    end

    acc += CUDA.shfl_down_sync(0xffffffff, acc, 16)
    acc += CUDA.shfl_down_sync(0xffffffff, acc, 8)
    acc += CUDA.shfl_down_sync(0xffffffff, acc, 4)
    acc += CUDA.shfl_down_sync(0xffffffff, acc, 2)
    acc += CUDA.shfl_down_sync(0xffffffff, acc, 1)
    if (threadIdx().x - 1) % 32 == 0
        CUDA.@atomic counter[] += acc
    end
    return nothing
end

# ============================================================
# 2D kernel: one thread per x-coset leader, y=1 z=0
# ============================================================
function deg4table_npc_kernel_2d(counter,
                                 f_coeffs, f_exps, n_terms::Int32,
                                 zech_table,
                                 table2d, cbrt_log, dim::Int64,
                                 leaders, leader_sizes,
                                 half_order::Int32, order::Int32,
                                 q::Int, q_pow::Int64,
                                 n_leaders::Int64)
    tid    = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = Int64(gridDim().x) * blockDim().x

    acc = Int64(0)

    i = Int64(tid)
    while i <= n_leaders
        acc += _zech_quartic_leader_count(Val(:table), i, f_coeffs, f_exps, n_terms,
                                            zech_table, table2d, cbrt_log, dim,
                                            leaders, leader_sizes, half_order, order,
                                            q, q_pow)
        i += stride
    end

    acc += CUDA.shfl_down_sync(0xffffffff, acc, 16)
    acc += CUDA.shfl_down_sync(0xffffffff, acc, 8)
    acc += CUDA.shfl_down_sync(0xffffffff, acc, 4)
    acc += CUDA.shfl_down_sync(0xffffffff, acc, 2)
    acc += CUDA.shfl_down_sync(0xffffffff, acc, 1)
    if (threadIdx().x - 1) % 32 == 0
        CUDA.@atomic counter[] += acc
    end
    return nothing
end

# ============================================================
# Host function: deg4table_naive_point_count (quartic only)
# ============================================================
function _deg4table_naive_point_count_cuda(f::MPolyRingElem, K::FqField, dt::Deg4CachedTable)
    p = Int(characteristic(K))
    @assert p == 3 "Only characteristic 3 is currently supported"

    q  = Int(degree(K))
    qn = Int64(3)^q

    if dt.q != q
        throw(ArgumentError("Deg4CachedTable q=$(dt.q) does not match field degree $q"))
    end
    # This method requires a nonzero w^4 coefficient.
    es = exponents(f)
    cs = coefficients(f)
    has_w4 = false
    for (c, e) in zip(cs, es)
        if e[1] == 4 && !iszero(lift(ZZ, c))
            has_w4 = true
            break
        end
    end
    if !has_w4
        throw(DomainError(f, "deg4table_naive_point_count requires a nonzero w^4 coefficient; " *
                             "use ztrace_naive_point_count for the cubic case"))
    end

    FT = GF3Elem{q, get_minpoly(q)}
    _deg4table_naive_point_count_cuda(poly_to_host(f)..., FT, q, qn, dt)
end

function _deg4table_naive_point_count_cuda(f_coeffs_cpu, f_exps_cpu, n_terms,
                                           ::Type{FT}, q, qn, dt::Deg4CachedTable) where FT
    ft = dt.leader.field_table
    f_coeffs, f_exps = CuArray(f_coeffs_cpu), CuArray(f_exps_cpu)
    q_pow = qn

    counter = CUDA.zeros(Int64, 1)
    threads = 256
    max_blocks = Int32(65535)

    # ---- 0D: f(1,0,0,0) on CPU ----
    val_0d = _eval_poly_cpu(f_coeffs_cpu, f_exps_cpu, n_terms,
                             one(FT), zero(FT), zero(FT), zero(FT))
    count_0d = iszero(val_0d) ? 1 : 0

    # ---- 1D: g(w) = f(w,1,0,0) on CPU via GF3Elem count_roots (single poly) ----
    g0, g1, g2, g3, g4 = _build_g_1d_deg4(f_coeffs_cpu, f_exps_cpu, n_terms, FT)
    g1d = poly_from_coeffs((g0, g1, g2, g3, g4))
    count_1d = poly_iszero(g1d) ? Int(qn) : Int(count_roots(poly_make_monic(g1d), q))

    # ---- 2D ----
    blocks_2d = Int32(min(cld(dt.leader.n_leaders, threads), max_blocks))
    @cuda threads=threads blocks=blocks_2d deg4table_npc_kernel_2d(
        counter, f_coeffs, f_exps, n_terms,
        ft.zech_table,
        dt.table2d, dt.cbrt_log, dt.dim,
        dt.leader.leaders, dt.leader.leader_sizes,
        ft.half_order, ft.order,
        q, q_pow, dt.leader.n_leaders)

    # ---- 3D ----
    chunks_per_leader = cld(qn, Int64(ZECH_CHUNK))
    total_items = dt.leader.n_leaders * chunks_per_leader
    blocks_3d = Int32(min(cld(total_items, threads), max_blocks))
    quartic_y_coefficients = _prepare_zech_quartic_y_coefficients(
        KernelAbstractions.get_backend(f_coeffs), f_coeffs, f_exps, n_terms,
        ft.zech_table, dt.leader.leaders, ft.half_order, ft.order,
        dt.leader.n_leaders)
    @cuda threads=threads blocks=blocks_3d deg4table_npc_kernel_3d(
        counter, quartic_y_coefficients,
        ft.zech_table,
        dt.table2d, dt.cbrt_log, dt.dim,
        dt.leader.leaders, dt.leader.leader_sizes, dt.leader.leader_steps, dt.leader.leader_reps,
        ft.half_order, ft.order,
        q, q_pow, chunks_per_leader, total_items)

    CUDA.synchronize()

    return Int(Base.checked_add(Base.checked_add(Int64(Array(counter)[1]), Int64(count_0d)), Int64(count_1d)))
end

# Overload: (f, K) — build the table on the fly
function _deg4table_naive_point_count_cuda_default(f::MPolyRingElem, K::FqField)
    dt = generate_deg4_table(Int(degree(K)))
    deg4table_naive_point_count(f, K, dt)
end

_deg4table_naive_point_count_cuda_default_ring(f::MPolyRingElem) = _deg4table_naive_point_count_cuda_default(f, base_ring(f))
