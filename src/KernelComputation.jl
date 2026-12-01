# Device-safe point-count work shared by the CUDA and KernelAbstractions
# wrappers. The wrappers retain their own launch/index/reduction strategy;
# these helpers own the field evaluation, Frobenius orbit and root-count path.

@inline function _generic_3d_fiber_count(i::Int64, f_coeffs, f_exps,
                                         n_terms::Int32, q::Int64,
                                         ::Type{FT}) where FT
    x_idx = (i - 1) % q
    y_idx = (i - 1) ÷ q
    x0 = index_to_gf3elem(x_idx, FT)
    y0 = index_to_gf3elem(y_idx, FT)
    g = _build_g(f_coeffs, f_exps, n_terms, x0, y0)
    poly_iszero(g) && return q
    Int64(count_roots(poly_make_monic(g), Int(GF3_field_degree(FT))))
end

@inline function _generic_2d_boundary_count(i::Int64, f_coeffs, f_exps,
                                            n_terms::Int32,
                                            ::Type{FT}) where FT
    q = Int64(3)^GF3_field_degree(FT)
    w0 = index_to_gf3elem((i - 1) % q, FT)
    x0 = index_to_gf3elem((i - 1) ÷ q, FT)
    iszero(_eval_poly(f_coeffs, f_exps, n_terms, w0, x0, one(FT), zero(FT))) ? Int64(1) : Int64(0)
end

@inline function _generic_1d_boundary_count(i::Int64, f_coeffs, f_exps,
                                            n_terms::Int32,
                                            ::Type{FT}) where FT
    w0 = index_to_gf3elem(i - 1, FT)
    iszero(_eval_poly(f_coeffs, f_exps, n_terms, w0, one(FT), zero(FT), zero(FT))) ? Int64(1) : Int64(0)
end

@inline function _cached_3d_fiber_count(i::Int64, f_coeffs, f_exps,
                                        n_terms::Int32, case1_table,
                                        case3b_table, euler_exp::Int64,
                                        frob_iters::Int32, q_pow::Int64,
                                        ::Type{FT}) where FT
    q = Int64(3)^GF3_field_degree(FT)
    x0 = index_to_gf3elem((i - 1) % q, FT)
    y0 = index_to_gf3elem((i - 1) ÷ q, FT)
    g0, g1, g2, g3 = _build_g_cached(f_coeffs, f_exps, n_terms, x0, y0)
    Int64(_count_roots_cached(g0, g1, g2, g3, case1_table, case3b_table,
                              euler_exp, frob_iters, q_pow, Val(FT)))
end

@inline function _cached_2d_fiber_count(i::Int64, f_coeffs, f_exps,
                                        n_terms::Int32, case1_table,
                                        case3b_table, euler_exp::Int64,
                                        frob_iters::Int32, q_pow::Int64,
                                        ::Type{FT}) where FT
    x0 = index_to_gf3elem(i - 1, FT)
    g0, g1, g2, g3 = _build_g_2d_cached(f_coeffs, f_exps, n_terms, x0)
    Int64(_count_roots_cached(g0, g1, g2, g3, case1_table, case3b_table,
                              euler_exp, frob_iters, q_pow, Val(FT)))
end

@inline function _zech_orbit_info(kx::Int32, reps::Int32,
                                  t_step::Int32, order::Int32)
    canonical = true
    orbit_size = Int32(1)
    if kx != ZECH_ZERO && reps > Int32(1)
        orbit_size = reps
        m = kx
        for j in Int32(1):reps - Int32(1)
            m = Int32((Int64(m) * t_step) % order)
            if m < kx
                canonical = false
                break
            elseif m == kx
                orbit_size = j
                break
            end
        end
    end
    (canonical, orbit_size)
end

@inline function _zech_cubic_y_coefficients(f_coeffs, f_exps,
                                             n_terms::Int32, ky::Int32,
                                             zech_table,
                                             half_order::Int32,
                                             order::Int32)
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
        ew = ev & 0xff
        ex = (ev >> 8) & 0xff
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

    (h0_0, h0_1, h0_2, h0_3, h0_4,
     h1_0, h1_1, h1_2, h1_3,
     h2_0, h2_1, h2_2,
     h3_0, h3_1)
end

@inline function _zech_cubic_from_y(h, kx::Int32, zech_table, order::Int32)
    x0_2 = zech_mul(kx, kx, order)
    x0_3 = zech_mul(x0_2, kx, order)
    x0_4 = zech_mul(x0_2, x0_2, order)
    g3 = zech_add(h[13], zech_mul(h[14], kx, order), zech_table, order)
    g2 = zech_add(zech_add(h[10], zech_mul(h[11], kx, order), zech_table, order),
                  zech_mul(h[12], x0_2, order), zech_table, order)
    g1 = zech_add(zech_add(zech_add(h[6], zech_mul(h[7], kx, order), zech_table, order),
                           zech_mul(h[8], x0_2, order), zech_table, order),
                  zech_mul(h[9], x0_3, order), zech_table, order)
    g0 = zech_add(zech_add(zech_add(zech_add(h[1], zech_mul(h[2], kx, order), zech_table, order),
                                    zech_mul(h[3], x0_2, order), zech_table, order),
                           zech_mul(h[4], x0_3, order), zech_table, order),
                  zech_mul(h[5], x0_4, order), zech_table, order)
    (g0, g1, g2, g3)
end

@inline function _zech_cubic_y_coefficients_at(y_coefficients, leader::Int64)
    h0 = @inbounds y_coefficients[leader, 1]
    h1 = @inbounds y_coefficients[leader, 2]
    h2 = @inbounds y_coefficients[leader, 3]
    h3 = @inbounds y_coefficients[leader, 4]
    h4 = @inbounds y_coefficients[leader, 5]
    h5 = @inbounds y_coefficients[leader, 6]
    h6 = @inbounds y_coefficients[leader, 7]
    h7 = @inbounds y_coefficients[leader, 8]
    h8 = @inbounds y_coefficients[leader, 9]
    h9 = @inbounds y_coefficients[leader, 10]
    h10 = @inbounds y_coefficients[leader, 11]
    h11 = @inbounds y_coefficients[leader, 12]
    h12 = @inbounds y_coefficients[leader, 13]
    h13 = @inbounds y_coefficients[leader, 14]
    (h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13)
end

@inline _zech_cubic_root_count(::Val{:zech}, g0, g1, g2, g3, trace_bits,
                               zech_table, case1_log, case3b_log,
                               case3b_exp::Int64, half_order::Int32,
                               order::Int32, q_pow::Int64) =
    _count_roots_zech(g0, g1, g2, g3, case1_log, case3b_log, zech_table,
                      case3b_exp, half_order, order, q_pow)

@inline _zech_cubic_root_count(::Val{:ztrace}, g0, g1, g2, g3, trace_bits,
                               zech_table, case1_log, case3b_log,
                               case3b_exp::Int64, half_order::Int32,
                               order::Int32, q_pow::Int64) =
    _count_roots_zech_trace(g0, g1, g2, g3, trace_bits, zech_table,
                            half_order, order, q_pow)

@inline function _zech_cubic_chunk_count(::Val{METHOD}, item::Int64,
                                         y_coefficients,
                                         zech_table, leaders, leader_sizes,
                                         leader_steps, leader_reps,
                                         case1_log, case3b_log, trace_bits,
                                         case3b_exp::Int64,
                                         half_order::Int32, order::Int32,
                                         q_pow::Int64,
                                         chunks_per_leader::Int64) where METHOD
    lidx = (item - 1) ÷ chunks_per_leader
    cidx = (item - 1) % chunks_per_leader
    x_lin = cidx * ZECH_CHUNK
    s = @inbounds leader_sizes[lidx + 1]
    t_step = @inbounds leader_steps[lidx + 1]
    reps = @inbounds leader_reps[lidx + 1]
    h = _zech_cubic_y_coefficients_at(y_coefficients, lidx + 1)

    total = Int64(0)
    x_end = min(x_lin + ZECH_CHUNK, q_pow)
    while x_lin < x_end
        kx = x_lin == 0 ? ZECH_ZERO : Int32(x_lin - 1)
        canonical, m0 = _zech_orbit_info(kx, reps, t_step, order)
        if canonical
            g0, g1, g2, g3 = _zech_cubic_from_y(h, kx, zech_table, order)
            nroots = _zech_cubic_root_count(Val(METHOD), g0, g1, g2, g3,
                                             trace_bits, zech_table,
                                             case1_log, case3b_log,
                                             case3b_exp, half_order, order,
                                             q_pow)
            total += Int64(s) * Int64(m0) * Int64(nroots)
        end
        x_lin += 1
    end
    total
end

@inline function _zech_cubic_leader_count(::Val{METHOD}, i::Int64,
                                          f_coeffs, f_exps, n_terms::Int32,
                                          zech_table, case1_log, case3b_log,
                                          trace_bits, case3b_exp::Int64,
                                          half_order::Int32, order::Int32,
                                          q_pow::Int64, leaders, leader_sizes) where METHOD
    x0 = @inbounds leaders[i]
    s = @inbounds leader_sizes[i]
    g0, g1, g2, g3 = _build_g_2d_zech(f_coeffs, f_exps, n_terms, x0,
                                      zech_table, half_order, order)
    nroots = _zech_cubic_root_count(Val(METHOD), g0, g1, g2, g3,
                                     trace_bits, zech_table,
                                     case1_log, case3b_log,
                                     case3b_exp, half_order, order, q_pow)
    Int64(s) * Int64(nroots)
end

@inline function _zech_quartic_y_coefficients(f_coeffs, f_exps,
                                               n_terms::Int32, ky::Int32,
                                               zech_table,
                                               half_order::Int32,
                                               order::Int32)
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
        ew = ev & 0xff
        ex = (ev >> 8) & 0xff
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
        else
            h4_0 = zech_add(h4_0, contrib, zech_table, order)
        end
    end

    (h0_0, h0_1, h0_2, h0_3, h0_4,
     h1_0, h1_1, h1_2, h1_3,
     h2_0, h2_1, h2_2,
     h3_0, h3_1, h4_0)
end

@inline function _zech_quartic_from_y(h, kx::Int32,
                                      zech_table, order::Int32)
    g0 = zech_add(h[1], zech_mul(zech_add(h[2], zech_mul(zech_add(h[3],
              zech_mul(zech_add(h[4], zech_mul(h[5], kx, order), zech_table, order),
              kx, order), zech_table, order), kx, order), zech_table, order),
              kx, order), zech_table, order)
    g1 = zech_add(h[6], zech_mul(zech_add(h[7], zech_mul(zech_add(h[8],
              zech_mul(h[9], kx, order), zech_table, order), kx, order),
              zech_table, order), kx, order), zech_table, order)
    g2 = zech_add(h[10], zech_mul(zech_add(h[11],
              zech_mul(h[12], kx, order), zech_table, order), kx, order),
              zech_table, order)
    g3 = zech_add(h[13], zech_mul(h[14], kx, order), zech_table, order)
    (g0, g1, g2, g3, h[15])
end

@inline function _zech_quartic_y_coefficients_at(y_coefficients, leader::Int64)
    h0 = @inbounds y_coefficients[leader, 1]
    h1 = @inbounds y_coefficients[leader, 2]
    h2 = @inbounds y_coefficients[leader, 3]
    h3 = @inbounds y_coefficients[leader, 4]
    h4 = @inbounds y_coefficients[leader, 5]
    h5 = @inbounds y_coefficients[leader, 6]
    h6 = @inbounds y_coefficients[leader, 7]
    h7 = @inbounds y_coefficients[leader, 8]
    h8 = @inbounds y_coefficients[leader, 9]
    h9 = @inbounds y_coefficients[leader, 10]
    h10 = @inbounds y_coefficients[leader, 11]
    h11 = @inbounds y_coefficients[leader, 12]
    h12 = @inbounds y_coefficients[leader, 13]
    h13 = @inbounds y_coefficients[leader, 14]
    h14 = @inbounds y_coefficients[leader, 15]
    (h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14)
end

@inline _zech_quartic_root_count(::Val{:gcd}, g0, g1, g2, g3, g4,
                                 table2d, cbrt_log, dim::Int64,
                                 zech_table, half_order::Int32,
                                 order::Int32, q::Int, q_pow::Int64) =
    _count_roots_deg4_zech(g0, g1, g2, g3, g4, zech_table,
                            half_order, order, q, q_pow)

@inline _zech_quartic_root_count(::Val{:table}, g0, g1, g2, g3, g4,
                                 table2d, cbrt_log, dim::Int64,
                                 zech_table, half_order::Int32,
                                 order::Int32, q::Int, q_pow::Int64) =
    _count_roots_deg4_table(g0, g1, g2, g3, g4,
                            table2d, cbrt_log, dim, zech_table,
                            half_order, order, q, q_pow)

@inline function _zech_quartic_chunk_count(::Val{METHOD}, item::Int64,
                                           y_coefficients,
                                           zech_table, table2d, cbrt_log,
                                           dim::Int64, leaders, leader_sizes,
                                           leader_steps, leader_reps,
                                           half_order::Int32, order::Int32,
                                           q::Int, q_pow::Int64,
                                           chunks_per_leader::Int64) where METHOD
    lidx = (item - 1) ÷ chunks_per_leader
    cidx = (item - 1) % chunks_per_leader
    x_lin = cidx * ZECH_CHUNK
    s = @inbounds leader_sizes[lidx + 1]
    t_step = @inbounds leader_steps[lidx + 1]
    reps = @inbounds leader_reps[lidx + 1]
    h = _zech_quartic_y_coefficients_at(y_coefficients, lidx + 1)

    total = Int64(0)
    x_end = min(x_lin + ZECH_CHUNK, q_pow)
    while x_lin < x_end
        kx = x_lin == 0 ? ZECH_ZERO : Int32(x_lin - 1)
        canonical, m0 = _zech_orbit_info(kx, reps, t_step, order)
        if canonical
            g0, g1, g2, g3, g4 = _zech_quartic_from_y(h, kx,
                                                      zech_table, order)
            nroots = _zech_quartic_root_count(Val(METHOD), g0, g1, g2, g3, g4,
                                               table2d, cbrt_log, dim,
                                               zech_table, half_order, order,
                                               q, q_pow)
            total += Int64(s) * Int64(m0) * Int64(nroots)
        end
        x_lin += 1
    end
    total
end

@inline function _zech_quartic_leader_count(::Val{METHOD}, i::Int64,
                                            f_coeffs, f_exps, n_terms::Int32,
                                            zech_table, table2d, cbrt_log,
                                            dim::Int64, leaders, leader_sizes,
                                            half_order::Int32, order::Int32,
                                            q::Int, q_pow::Int64) where METHOD
    x0 = @inbounds leaders[i]
    s = @inbounds leader_sizes[i]
    g0, g1, g2, g3, g4 = _build_g_2d_zech_deg4(f_coeffs, f_exps, n_terms,
                                               x0, zech_table,
                                               half_order, order)
    nroots = _zech_quartic_root_count(Val(METHOD), g0, g1, g2, g3, g4,
                                       table2d, cbrt_log, dim, zech_table,
                                       half_order, order, q, q_pow)
    Int64(s) * Int64(nroots)
end
