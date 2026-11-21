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
                                  f_coeffs, f_exps, n_terms::Int32,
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
        lidx  = (item - 1) ÷ chunks_per_leader
        cidx  = (item - 1) % chunks_per_leader
        x_lin = cidx * ZECH_CHUNK

        ky     = @inbounds leaders[lidx + 1]
        s      = @inbounds leader_sizes[lidx + 1]
        t_step = @inbounds leader_steps[lidx + 1]
        reps   = @inbounds leader_reps[lidx + 1]

        # ---- Hoisted y-dependent work: h_{ew,ex} = Σ_ey c·y0^ey ----
        y0_2 = zech_mul(ky, ky, order)
        y0_3 = zech_mul(y0_2, ky, order)
        y0_4 = zech_mul(y0_2, y0_2, order)

        h0_0 = ZECH_ZERO; h0_1 = ZECH_ZERO; h0_2 = ZECH_ZERO; h0_3 = ZECH_ZERO; h0_4 = ZECH_ZERO
        h1_0 = ZECH_ZERO; h1_1 = ZECH_ZERO; h1_2 = ZECH_ZERO; h1_3 = ZECH_ZERO
        h2_0 = ZECH_ZERO; h2_1 = ZECH_ZERO; h2_2 = ZECH_ZERO
        h3_0 = ZECH_ZERO; h3_1 = ZECH_ZERO
        h4_0 = ZECH_ZERO

        for i in 1:n_terms
            cv = @inbounds f_coeffs[i]
            ev = @inbounds f_exps[i]

            ew = (ev)       & 0xff
            ex = (ev >> 8)  & 0xff
            ey = (ev >> 16) & 0xff

            y_pow = if ey == 0x00; Int32(0)
                    elseif ey == 0x01; ky
                    elseif ey == 0x02; y0_2
                    elseif ey == 0x03; y0_3
                    else               y0_4
                    end

            contrib = cv == UInt32(2) ? zech_neg(y_pow, half_order, order) : y_pow

            if ew == 0x00
                if     ex == 0x00; h0_0 = zech_add(h0_0, contrib, zech_table, order)
                elseif ex == 0x01; h0_1 = zech_add(h0_1, contrib, zech_table, order)
                elseif ex == 0x02; h0_2 = zech_add(h0_2, contrib, zech_table, order)
                elseif ex == 0x03; h0_3 = zech_add(h0_3, contrib, zech_table, order)
                else               h0_4 = zech_add(h0_4, contrib, zech_table, order)
                end
            elseif ew == 0x01
                if     ex == 0x00; h1_0 = zech_add(h1_0, contrib, zech_table, order)
                elseif ex == 0x01; h1_1 = zech_add(h1_1, contrib, zech_table, order)
                elseif ex == 0x02; h1_2 = zech_add(h1_2, contrib, zech_table, order)
                else               h1_3 = zech_add(h1_3, contrib, zech_table, order)
                end
            elseif ew == 0x02
                if     ex == 0x00; h2_0 = zech_add(h2_0, contrib, zech_table, order)
                elseif ex == 0x01; h2_1 = zech_add(h2_1, contrib, zech_table, order)
                else               h2_2 = zech_add(h2_2, contrib, zech_table, order)
                end
            elseif ew == 0x03
                if     ex == 0x00; h3_0 = zech_add(h3_0, contrib, zech_table, order)
                else               h3_1 = zech_add(h3_1, contrib, zech_table, order)
                end
            else  # ew == 0x04  ⟹  ex = 0
                h4_0 = zech_add(h4_0, contrib, zech_table, order)
            end
        end

        # ---- Loop over the x chunk ----
        x_end = min(x_lin + ZECH_CHUNK, q_pow)
        while x_lin < x_end
            kx = x_lin == 0 ? ZECH_ZERO : Int32(x_lin - 1)

            canonical = true
            m0 = Int32(1)
            if kx != ZECH_ZERO && reps > Int32(1)
                m0 = reps
                m = kx
                for j in Int32(1):reps - Int32(1)
                    m = Int32((Int64(m) * t_step) % order)
                    if m < kx
                        canonical = false
                        break
                    elseif m == kx
                        m0 = j
                        break
                    end
                end
            end

            if canonical
                # Horner assembly of g_ew(x0) from hoisted coefficients
                g0 = zech_add(h0_0, zech_mul(zech_add(h0_1, zech_mul(zech_add(h0_2,
                        zech_mul(zech_add(h0_3, zech_mul(h0_4, kx, order), zech_table, order),
                        kx, order), zech_table, order), kx, order), zech_table, order),
                        kx, order), zech_table, order)
                g1 = zech_add(h1_0, zech_mul(zech_add(h1_1, zech_mul(zech_add(h1_2,
                        zech_mul(h1_3, kx, order), zech_table, order), kx, order),
                        zech_table, order), kx, order), zech_table, order)
                g2 = zech_add(h2_0, zech_mul(zech_add(h2_1,
                        zech_mul(h2_2, kx, order), zech_table, order), kx, order),
                        zech_table, order)
                g3 = zech_add(h3_0, zech_mul(h3_1, kx, order), zech_table, order)
                g4 = h4_0

                nroots = _count_roots_deg4_zech(g0, g1, g2, g3, g4,
                                                 zech_table, half_order, order, q, q_pow)

                acc += Int64(s) * Int64(m0) * Int64(nroots)
            end

            x_lin += 1
        end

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
        x0 = @inbounds leaders[i]
        s  = @inbounds leader_sizes[i]

        g0, g1, g2, g3, g4 = _build_g_2d_zech_deg4(f_coeffs, f_exps, n_terms,
                                                    x0, zech_table, half_order, order)

        nroots = _count_roots_deg4_zech(g0, g1, g2, g3, g4,
                                         zech_table, half_order, order, q, q_pow)
        acc += Int64(s) * nroots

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

    mp = get_minpoly(q)
    FT = GF3Elem{q, mp}

    f_coeffs, f_exps, n_terms = poly_to_gpu(f)
    q_pow = qn

    counter = CUDA.zeros(Int64, 1)
    threads = 256
    max_blocks = Int32(65535)

    # ---- 0D: f(1,0,0,0) on CPU ----
    f_coeffs_cpu = Array(f_coeffs)
    f_exps_cpu   = Array(f_exps)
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
    @cuda threads=threads blocks=blocks_3d zech_npc_kernel_3d_deg4(
        counter, f_coeffs, f_exps, n_terms,
        ft.zech_table,
        t.leaders, t.leader_sizes, t.leader_steps, t.leader_reps,
        ft.half_order, ft.order,
        q, q_pow, chunks_per_leader, total_items)

    CUDA.synchronize()

    total = Base.checked_add(Base.checked_add(Int64(Array(counter)[1]), Int64(count_0d)), Int64(count_1d))
    return total
end
