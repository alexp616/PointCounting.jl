# ============================================================
# Degree-4 (nonzero-w^4) Zech-log point counting.
#
# When the w^4 coefficient of f is nonzero, g(w) = f(w,x0,y0,1)
# has degree exactly 4 for every (x0,y0) (the w^4 coefficient is
# the constant f-coefficient of the w^4 monomial, independent of
# x0,y0).  The case-analysis lookup tables of zeros.md only cover
# cubics, so root counting falls back to Frobenius + GCD — but it
# still inherits the Zech-era outer-loop optimizations:
#   * Frobenius-orbit counting over cyclotomic coset leaders,
#   * per-leader hoisting of the y-dependent coefficients,
#   * one atomic per warp (register accumulation + shuffle reduce).
# All field arithmetic is in Zech logs.
# ============================================================

# ============================================================
# 3D kernel: one work item per (y-coset leader, chunk of x's)
# ============================================================

function zech_npc_kernel_3d_deg4(counter,
                                  y_coefficients,
                                  zech_table,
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
        acc += _zech_quartic_chunk_count(Val(:gcd), item, y_coefficients,
                                          zech_table, nothing, nothing, Int64(0),
                                          leaders, leader_sizes, leader_steps, leader_reps,
                                          half_order, order, q, q_pow, chunks_per_leader)
        item += stride
    end

    # ---- Warp-level reduction: one atomic per warp ----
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

# Make g monic by its (nonzero) degree-4 coefficient, then count roots.
@inline function _count_roots_deg4_zech(g0::Int32, g1::Int32, g2::Int32, g3::Int32, g4::Int32,
                                        zech_table, half_order::Int32, order::Int32,
                                        q::Int, q_pow::Int64)
    inv4 = zech_inv(g4, order)
    m0c = zech_mul(g0, inv4, order)
    m1c = zech_mul(g1, inv4, order)
    m2c = zech_mul(g2, inv4, order)
    m3c = zech_mul(g3, inv4, order)
    g = zpoly_from5(m0c, m1c, m2c, m3c, Int32(0))   # leading w^4 coeff = 1
    return zcount_roots(g, q, q_pow, zech_table, half_order, order)
end

# ============================================================
# 2D kernel: one thread per x-coset leader, y=1 z=0
# ============================================================

function _build_g_2d_zech_deg4(f_coeffs, f_exps, n_terms::Int32,
                                x0::Int32, zech_table,
                                half_order::Int32, order::Int32)
    g0 = ZECH_ZERO; g1 = ZECH_ZERO; g2 = ZECH_ZERO; g3 = ZECH_ZERO; g4 = ZECH_ZERO

    x0_2 = zech_mul(x0, x0, order)
    x0_3 = zech_mul(x0_2, x0, order)
    x0_4 = zech_mul(x0_2, x0_2, order)

    for i in 1:n_terms
        cv = @inbounds f_coeffs[i]
        ev = @inbounds f_exps[i]

        ew = (ev)       & 0xff
        ex = (ev >> 8)  & 0xff
        ez = (ev >> 24) & 0xff

        ez > 0 && continue   # z = 0

        contrib = if ex == 0x00; Int32(0)
                  elseif ex == 0x01; x0
                  elseif ex == 0x02; x0_2
                  elseif ex == 0x03; x0_3
                  else               x0_4
                  end
        if cv == UInt32(2)
            contrib = zech_neg(contrib, half_order, order)
        end

        if     ew == 0x00; g0 = zech_add(g0, contrib, zech_table, order)
        elseif ew == 0x01; g1 = zech_add(g1, contrib, zech_table, order)
        elseif ew == 0x02; g2 = zech_add(g2, contrib, zech_table, order)
        elseif ew == 0x03; g3 = zech_add(g3, contrib, zech_table, order)
        else               g4 = zech_add(g4, contrib, zech_table, order)
        end
    end

    (g0, g1, g2, g3, g4)
end

function zech_npc_kernel_2d_deg4(counter,
                                  f_coeffs, f_exps, n_terms::Int32,
                                  zech_table,
                                  leaders, leader_sizes,
                                  half_order::Int32, order::Int32,
                                  q::Int, q_pow::Int64,
                                  n_leaders::Int64)
    tid    = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = Int64(gridDim().x) * blockDim().x

    acc = Int64(0)

    i = Int64(tid)
    while i <= n_leaders
        acc += _zech_quartic_leader_count(Val(:gcd), i, f_coeffs, f_exps, n_terms,
                                            zech_table, nothing, nothing, Int64(0),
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
# 1D stratum (CPU): g(w) = f(w,1,0,0), degree ≤ 4.
# Reuse the GF3Elem Frobenius+GCD counter — one polynomial only.
# ============================================================

function _build_g_1d_deg4(f_coeffs, f_exps, n_terms::Int32,
                           ::Type{GF3Elem{N, MP}}) where {N, MP}
    F = GF3Elem{N, MP}
    z = zero(F)
    g0, g1, g2, g3, g4 = z, z, z, z, z
    for i in 1:n_terms
        cv = f_coeffs[i]
        ev = f_exps[i]
        ew = (ev)       & 0xff
        ey = (ev >> 16) & 0xff
        ez = (ev >> 24) & 0xff
        (ey > 0 || ez > 0) && continue   # y = 0, z = 0; x = 1
        cf = F(Int(cv))
        if     ew == 0;  g0 = g0 + cf
        elseif ew == 1;  g1 = g1 + cf
        elseif ew == 2;  g2 = g2 + cf
        elseif ew == 3;  g3 = g3 + cf
        else             g4 = g4 + cf
        end
    end
    (g0, g1, g2, g3, g4)
end

# ============================================================
# Host function: degree-4 path
# ============================================================

function _zech_naive_point_count_deg4_cuda(f::MPolyRingElem, K::FqField, t::ZechCachedTable)
    q  = Int(degree(K))
    qn = Int64(3)^q

    ft = t.field_table
    if Int(ft.q) != qn
        throw(ArgumentError("ZechFieldTable q=$(ft.q) does not match field size $qn"))
    end

    FT = GF3Elem{q, get_minpoly(q)}
    _zech_naive_point_count_deg4_cuda(poly_to_host(f)..., FT, q, qn, t)
end

function _zech_naive_point_count_deg4_cuda(f_coeffs_cpu, f_exps_cpu, n_terms,
                                           ::Type{FT}, q, qn, t::ZechCachedTable) where FT
    ft = t.field_table
    f_coeffs, f_exps = CuArray(f_coeffs_cpu), CuArray(f_exps_cpu)
    q_pow = qn

    counter = CUDA.zeros(Int64, 1)
    threads = 256
    max_blocks = Int32(65535)

    # ---- 0D: f(1,0,0,0) on CPU ----
    val_0d = _eval_poly_cpu(f_coeffs_cpu, f_exps_cpu, n_terms,
                             one(FT), zero(FT), zero(FT), zero(FT))
    count_0d = iszero(val_0d) ? 1 : 0

    # ---- 1D: g(w) = f(w,1,0,0) on CPU via GF3Elem count_roots ----
    g0, g1, g2, g3, g4 = _build_g_1d_deg4(f_coeffs_cpu, f_exps_cpu, n_terms, FT)
    g1d = poly_from_coeffs((g0, g1, g2, g3, g4))
    count_1d = if poly_iszero(g1d)
        Int(qn)
    else
        Int(count_roots(poly_make_monic(g1d), q))
    end

    # ---- 2D: one thread per x-coset leader ----
    blocks_2d = Int32(min(cld(t.n_leaders, threads), max_blocks))
    @cuda threads=threads blocks=blocks_2d zech_npc_kernel_2d_deg4(
        counter, f_coeffs, f_exps, n_terms,
        ft.zech_table,
        t.leaders, t.leader_sizes,
        ft.half_order, ft.order,
        q, q_pow, t.n_leaders)

    # ---- 3D: one work item per (y-coset leader, chunk of x's) ----
    chunks_per_leader = cld(qn, Int64(ZECH_CHUNK))
    total_items = t.n_leaders * chunks_per_leader
    blocks_3d = Int32(min(cld(total_items, threads), max_blocks))
    quartic_y_coefficients = _prepare_zech_quartic_y_coefficients(
        KernelAbstractions.get_backend(f_coeffs), f_coeffs, f_exps, n_terms,
        ft.zech_table, t.leaders, ft.half_order, ft.order, t.n_leaders)
    @cuda threads=threads blocks=blocks_3d zech_npc_kernel_3d_deg4(
        counter, quartic_y_coefficients,
        ft.zech_table,
        t.leaders, t.leader_sizes, t.leader_steps, t.leader_reps,
        ft.half_order, ft.order,
        q, q_pow, chunks_per_leader, total_items)

    CUDA.synchronize()

    total = Base.checked_add(Base.checked_add(Int64(Array(counter)[1]), Int64(count_0d)), Int64(count_1d))
    return total
end
