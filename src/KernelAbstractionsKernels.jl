# KernelAbstractions kernels share field arithmetic, polynomial evaluation,
# and root-counting helpers with CUDA. Backend-specific enumeration,
# coefficient preparation, and reductions remain in this file.

# KernelAbstractions enumeration/reduction wrapper for npc_kernel_3d.


# ============================================================
# 3D kernel: one logical thread per (x0, y0) pair.
# Grid-stride loop so we can handle any q^2 = 3^{2n} pairs.
# ============================================================

@kernel function ka_npc_kernel_3d(partials,
                        f_coeffs, f_exps, n_terms::Int32,
                        total_pairs::Int64,
                        field_n::Int32,           # extension degree n (passed for 3D loop)
                        ::Val{FT}) where FT       # FT = GF3Elem{N, MP}
    _N = GF3_field_degree(FT)
    q  = Int64(3)^_N   # |F_{3^N}|
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

    acc = Int64(0)

    i = Int64(tid)
    while i <= total_pairs
        # Map linear index i to (x0, y0) pair (0-based)
        x_idx = (i - 1) % q
        y_idx = (i - 1) ÷ q

        x0 = index_to_gf3elem(Int64(x_idx), FT)
        y0 = index_to_gf3elem(Int64(y_idx), FT)

        # Build univariate polynomial g(w) = f(w, x0, y0, 1)
        g = _build_g(f_coeffs, f_exps, n_terms, x0, y0)

        nroots = if poly_iszero(g)
            Int32(q)   # g = 0 means every w is a root
        else
            g_monic = poly_make_monic(g)
            Int32(count_roots(g_monic, Int(_N)))
        end

        acc += Int64(nroots)

        i += stride
    end
    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for npc_kernel_2d.


# ============================================================
# 2D kernel: iterate (w0, x0) ∈ F_{3^n}², check f(w0,x0,1,0)=0
# ============================================================

@kernel function ka_npc_kernel_2d(partials,
                        f_coeffs, f_exps, n_terms::Int32,
                        total_pairs::Int64,
                        ::Val{FT}) where FT
    _N = GF3_field_degree(FT)
    q  = Int64(3)^_N
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

    acc = Int64(0)

    i = Int64(tid)
    while i <= total_pairs
        w_idx = (i - 1) % q
        x_idx = (i - 1) ÷ q

        w0 = index_to_gf3elem(Int64(w_idx), FT)
        x0 = index_to_gf3elem(Int64(x_idx), FT)
        y0 = one(FT)
        z0 = zero(FT)

        val = _eval_poly(f_coeffs, f_exps, n_terms, w0, x0, y0, z0)

        if iszero(val)
            acc += Int64(1)
        end

        i += stride
    end
    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for npc_kernel_1d.


# ============================================================
# 1D kernel: iterate w0 ∈ F_{3^n}, check f(w0,1,0,0)=0
# ============================================================

@kernel function ka_npc_kernel_1d(partials,
                        f_coeffs, f_exps, n_terms::Int32,
                        total_elems::Int64,
                        ::Val{FT}) where FT
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

    acc = Int64(0)

    i = Int64(tid)
    while i <= total_elems
        w0 = index_to_gf3elem(i - 1, FT)
        x0 = one(FT)
        y0 = zero(FT)
        z0 = zero(FT)

        val = _eval_poly(f_coeffs, f_exps, n_terms, w0, x0, y0, z0)

        if iszero(val)
            acc += Int64(1)
        end

        i += stride
    end
    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for cached_npc_kernel_3d.


# ============================================================
# 3D kernel: one thread per (x0, y0), count roots via tables
# ============================================================

@kernel function ka_cached_npc_kernel_3d(partials,
                               f_coeffs, f_exps, n_terms::Int32,
                               case1_table, case3b_table,
                               euler_exp::Int64, frob_iters::Int32,
                               q_pow::Int64,
                               total_pairs::Int64,
                               ::Val{FT}) where FT
    _N = GF3_field_degree(FT)
    q = Int64(3)^_N
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

    acc = Int64(0)

    i = Int64(tid)
    while i <= total_pairs
        x_idx = (i - 1) % q
        y_idx = (i - 1) ÷ q

        x0 = index_to_gf3elem(Int64(x_idx), FT)
        y0 = index_to_gf3elem(Int64(y_idx), FT)

        g0, g1, g2, g3 = _build_g_cached(f_coeffs, f_exps, n_terms, x0, y0)

        nroots = _count_roots_cached(g0, g1, g2, g3,
                                      case1_table, case3b_table,
                                      euler_exp, frob_iters, q_pow,
                                      Val(FT))

        acc += Int64(nroots)

        i += stride
    end
    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for cached_npc_kernel_2d.


# ============================================================
# 2D kernel: one thread per x0, y=1 z=0, count roots via tables
# ============================================================

@kernel function ka_cached_npc_kernel_2d(partials,
                               f_coeffs, f_exps, n_terms::Int32,
                               case1_table, case3b_table,
                               euler_exp::Int64, frob_iters::Int32,
                               q_pow::Int64,
                               total_elems::Int64,
                               ::Val{FT}) where FT
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

    acc = Int64(0)

    i = Int64(tid)
    while i <= total_elems
        x0 = index_to_gf3elem(i - 1, FT)

        g0, g1, g2, g3 = _build_g_2d_cached(f_coeffs, f_exps, n_terms, x0)

        nroots = _count_roots_cached(g0, g1, g2, g3,
                                      case1_table, case3b_table,
                                      euler_exp, frob_iters, q_pow,
                                      Val(FT))

        acc += Int64(nroots)

        i += stride
    end
    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for zech_npc_kernel_3d.


# ============================================================
# 3D kernel: one work item per (leader, chunk of ZECH_CHUNK x's)
#
# For a leader y0 with coset size s:
#   * x logs are checked for canonicality under k → 3^s·k mod order
#     (the residual Frobenius action once y0 returns to itself).
#     For full-size cosets (s = q) every x is canonical — no check.
#   * Each canonical pair contributes orbit_size · nroots, where
#     orbit_size = s · (x-orbit size under the residual action).
# ============================================================

@kernel function ka_zech_npc_kernel_3d(partials,
                             f_coeffs, f_exps, n_terms::Int32,
                             zech_table,
                             case1_log, case3b_log,
                             leaders, leader_sizes, leader_steps, leader_reps,
                             case3b_exp::Int64,
                             half_order::Int32, order::Int32,
                             q_pow::Int64,
                             chunks_per_leader::Int64,
                             total_items::Int64)
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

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

        for i in 1:n_terms
            cv = @inbounds f_coeffs[i]
            ev = @inbounds f_exps[i]

            ew = (ev)       & 0xff
            ex = (ev >> 8)  & 0xff
            ey = (ev >> 16) & 0xff

            y_pow = if ey == 0x00; Int32(0)       # α^0 = 1
                    elseif ey == 0x01; ky
                    elseif ey == 0x02; y0_2
                    elseif ey == 0x03; y0_3
                    else               y0_4
                    end

            # cv ∈ {1, 2}; 2 = -1 in char 3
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
            else
                if     ex == 0x00; h3_0 = zech_add(h3_0, contrib, zech_table, order)
                else               h3_1 = zech_add(h3_1, contrib, zech_table, order)
                end
            end
        end

        # ---- Loop over the x chunk ----
        x_end = min(x_lin + ZECH_CHUNK, q_pow)
        while x_lin < x_end
            kx = x_lin == 0 ? ZECH_ZERO : Int32(x_lin - 1)

            # Canonicality of kx under k → 3^s·k mod order, and the
            # x-orbit size m0 under that action. Orbit size of the
            # (x, y) pair is s·m0.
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
                x0_2 = zech_mul(kx, kx, order)
                x0_3 = zech_mul(x0_2, kx, order)
                x0_4 = zech_mul(x0_2, x0_2, order)

                g3 = zech_add(h3_0, zech_mul(h3_1, kx, order), zech_table, order)
                g2 = zech_add(zech_add(h2_0,
                        zech_mul(h2_1, kx, order), zech_table, order),
                        zech_mul(h2_2, x0_2, order), zech_table, order)
                g1 = zech_add(zech_add(zech_add(h1_0,
                        zech_mul(h1_1, kx, order), zech_table, order),
                        zech_mul(h1_2, x0_2, order), zech_table, order),
                        zech_mul(h1_3, x0_3, order), zech_table, order)
                g0 = zech_add(zech_add(zech_add(zech_add(h0_0,
                        zech_mul(h0_1, kx, order), zech_table, order),
                        zech_mul(h0_2, x0_2, order), zech_table, order),
                        zech_mul(h0_3, x0_3, order), zech_table, order),
                        zech_mul(h0_4, x0_4, order), zech_table, order)

                nroots = _count_roots_zech(g0, g1, g2, g3,
                                            case1_log, case3b_log,
                                            zech_table,
                                            case3b_exp,
                                            half_order, order, q_pow)

                acc += Int64(s) * Int64(m0) * Int64(nroots)
            end

            x_lin += 1
        end

        item += stride
    end

    # ---- Warp-level reduction: one atomic per warp ----
    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for zech_npc_kernel_2d.


@kernel function ka_zech_npc_kernel_2d(partials,
                             f_coeffs, f_exps, n_terms::Int32,
                             zech_table,
                             case1_log, case3b_log,
                             leaders, leader_sizes,
                             case3b_exp::Int64,
                             half_order::Int32, order::Int32,
                             q_pow::Int64,
                             n_leaders::Int64)
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

    acc = Int64(0)

    i = Int64(tid)
    while i <= n_leaders
        x0 = @inbounds leaders[i]
        s  = @inbounds leader_sizes[i]

        g0, g1, g2, g3 = _build_g_2d_zech(f_coeffs, f_exps, n_terms,
                                            x0, zech_table,
                                            half_order, order)

        nroots = _count_roots_zech(g0, g1, g2, g3,
                                    case1_log, case3b_log,
                                    zech_table,
                                    case3b_exp,
                                    half_order, order, q_pow)

        acc += Int64(s) * nroots

        i += stride
    end

    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for ztrace_npc_kernel_3d.


# ============================================================
# 3D kernel: one work item per (y-coset leader, chunk of x's).
# Identical structure to zech_npc_kernel_3d, but no case tables
# and the root call is the trace-based partials (n threaded in).
# ============================================================
@kernel function ka_ztrace_npc_kernel_3d(partials,
                              f_coeffs, f_exps, n_terms::Int32,
                              zech_table, trace_bits,
                              leaders, leader_sizes, leader_steps, leader_reps,
                              half_order::Int32, order::Int32,
                              q_pow::Int64,
                              chunks_per_leader::Int64,
                              total_items::Int64)
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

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
            else
                if     ex == 0x00; h3_0 = zech_add(h3_0, contrib, zech_table, order)
                else               h3_1 = zech_add(h3_1, contrib, zech_table, order)
                end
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
                x0_2 = zech_mul(kx, kx, order)
                x0_3 = zech_mul(x0_2, kx, order)
                x0_4 = zech_mul(x0_2, x0_2, order)

                g3 = zech_add(h3_0, zech_mul(h3_1, kx, order), zech_table, order)
                g2 = zech_add(zech_add(h2_0,
                        zech_mul(h2_1, kx, order), zech_table, order),
                        zech_mul(h2_2, x0_2, order), zech_table, order)
                g1 = zech_add(zech_add(zech_add(h1_0,
                        zech_mul(h1_1, kx, order), zech_table, order),
                        zech_mul(h1_2, x0_2, order), zech_table, order),
                        zech_mul(h1_3, x0_3, order), zech_table, order)
                g0 = zech_add(zech_add(zech_add(zech_add(h0_0,
                        zech_mul(h0_1, kx, order), zech_table, order),
                        zech_mul(h0_2, x0_2, order), zech_table, order),
                        zech_mul(h0_3, x0_3, order), zech_table, order),
                        zech_mul(h0_4, x0_4, order), zech_table, order)

                nroots = _count_roots_zech_trace(g0, g1, g2, g3,
                                                 trace_bits, zech_table,
                                                 half_order, order, q_pow)

                acc += Int64(s) * Int64(m0) * Int64(nroots)
            end

            x_lin += 1
        end

        item += stride
    end

    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for ztrace_npc_kernel_2d.


# ============================================================
# 2D kernel: one thread per x-coset leader, y=1 z=0
# ============================================================
@kernel function ka_ztrace_npc_kernel_2d(partials,
                              f_coeffs, f_exps, n_terms::Int32,
                              zech_table, trace_bits,
                              leaders, leader_sizes,
                              half_order::Int32, order::Int32,
                              q_pow::Int64,
                              n_leaders::Int64)
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

    acc = Int64(0)

    i = Int64(tid)
    while i <= n_leaders
        x0 = @inbounds leaders[i]
        s  = @inbounds leader_sizes[i]

        g0, g1, g2, g3 = _build_g_2d_zech(f_coeffs, f_exps, n_terms,
                                          x0, zech_table,
                                          half_order, order)

        nroots = _count_roots_zech_trace(g0, g1, g2, g3,
                                         trace_bits, zech_table,
                                         half_order, order, q_pow)

        acc += Int64(s) * nroots

        i += stride
    end

    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for zech_npc_kernel_3d_deg4.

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

@kernel function ka_zech_npc_kernel_3d_deg4(partials,
                                  f_coeffs, f_exps, n_terms::Int32,
                                  zech_table,
                                  leaders, leader_sizes, leader_steps, leader_reps,
                                  half_order::Int32, order::Int32,
                                  q::Int, q_pow::Int64,
                                  chunks_per_leader::Int64,
                                  total_items::Int64)
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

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
    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for zech_npc_kernel_2d_deg4.


@kernel function ka_zech_npc_kernel_2d_deg4(partials,
                                  f_coeffs, f_exps, n_terms::Int32,
                                  zech_table,
                                  leaders, leader_sizes,
                                  half_order::Int32, order::Int32,
                                  q::Int, q_pow::Int64,
                                  n_leaders::Int64)
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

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

    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for deg4table_npc_kernel_3d.


# ============================================================
# 3D kernel — same per-leader hoisting / Horner build of g0..g4
# as zech_npc_kernel_3d_deg4, but the root call is the table path.
# ============================================================
@kernel function ka_deg4table_npc_kernel_3d(partials,
                                 f_coeffs, f_exps, n_terms::Int32,
                                 zech_table,
                                 table2d, cbrt_log, dim::Int64,
                                 leaders, leader_sizes, leader_steps, leader_reps,
                                 half_order::Int32, order::Int32,
                                 q::Int, q_pow::Int64,
                                 chunks_per_leader::Int64,
                                 total_items::Int64)
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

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

                nroots = _count_roots_deg4_table(g0, g1, g2, g3, g4,
                                                 table2d, cbrt_log, dim,
                                                 zech_table, half_order, order, q, q_pow)

                acc += Int64(s) * Int64(m0) * Int64(nroots)
            end

            x_lin += 1
        end

        item += stride
    end

    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# KernelAbstractions enumeration/reduction wrapper for deg4table_npc_kernel_2d.


# ============================================================
# 2D kernel: one thread per x-coset leader, y=1 z=0
# ============================================================
@kernel function ka_deg4table_npc_kernel_2d(partials,
                                 f_coeffs, f_exps, n_terms::Int32,
                                 zech_table,
                                 table2d, cbrt_log, dim::Int64,
                                 leaders, leader_sizes,
                                 half_order::Int32, order::Int32,
                                 q::Int, q_pow::Int64,
                                 n_leaders::Int64)
    tid = @index(Global, Linear)
    stride = Int64(@ndrange()[1])

    acc = Int64(0)

    i = Int64(tid)
    while i <= n_leaders
        x0 = @inbounds leaders[i]
        s  = @inbounds leader_sizes[i]

        g0, g1, g2, g3, g4 = _build_g_2d_zech_deg4(f_coeffs, f_exps, n_terms,
                                                   x0, zech_table, half_order, order)

        nroots = _count_roots_deg4_table(g0, g1, g2, g3, g4,
                                         table2d, cbrt_log, dim,
                                         zech_table, half_order, order, q, q_pow)
        acc += Int64(s) * nroots

        i += stride
    end

    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end
