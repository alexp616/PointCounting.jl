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
        acc += _generic_3d_fiber_count(i, f_coeffs, f_exps,
                                       n_terms, q, FT)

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
        acc += _generic_2d_boundary_count(i, f_coeffs, f_exps,
                                         n_terms, FT)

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
        acc += _generic_1d_boundary_count(i, f_coeffs, f_exps,
                                         n_terms, FT)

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
        acc += _cached_3d_fiber_count(i, f_coeffs, f_exps, n_terms,
                                      case1_table, case3b_table, euler_exp,
                                      frob_iters, q_pow, FT)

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
        acc += _cached_2d_fiber_count(i, f_coeffs, f_exps, n_terms,
                                      case1_table, case3b_table, euler_exp,
                                      frob_iters, q_pow, FT)

        i += stride
    end
    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end


# Prepare the y-dependent polynomial coefficients once per coset leader. The
# 3D counting kernels then reuse this compact row for every x chunk.
@kernel function ka_zech_cubic_y_coefficients_kernel!(y_coefficients,
                                                       f_coeffs, f_exps,
                                                       n_terms::Int32,
                                                       zech_table,
                                                       leaders,
                                                       half_order::Int32,
                                                       order::Int32,
                                                       n_leaders::Int64)
    i = Int64(@index(Global, Linear))
    stride = Int64(@ndrange()[1])
    while i <= n_leaders
        ky = @inbounds leaders[i]
        h = _zech_cubic_y_coefficients(f_coeffs, f_exps, n_terms, ky,
                                       zech_table, half_order, order)
        @inbounds begin
            y_coefficients[i, 1] = h[1]
            y_coefficients[i, 2] = h[2]
            y_coefficients[i, 3] = h[3]
            y_coefficients[i, 4] = h[4]
            y_coefficients[i, 5] = h[5]
            y_coefficients[i, 6] = h[6]
            y_coefficients[i, 7] = h[7]
            y_coefficients[i, 8] = h[8]
            y_coefficients[i, 9] = h[9]
            y_coefficients[i, 10] = h[10]
            y_coefficients[i, 11] = h[11]
            y_coefficients[i, 12] = h[12]
            y_coefficients[i, 13] = h[13]
            y_coefficients[i, 14] = h[14]
        end
        i += stride
    end
    return nothing
end

@kernel function ka_zech_quartic_y_coefficients_kernel!(y_coefficients,
                                                         f_coeffs, f_exps,
                                                         n_terms::Int32,
                                                         zech_table,
                                                         leaders,
                                                         half_order::Int32,
                                                         order::Int32,
                                                         n_leaders::Int64)
    i = Int64(@index(Global, Linear))
    stride = Int64(@ndrange()[1])
    while i <= n_leaders
        ky = @inbounds leaders[i]
        h = _zech_quartic_y_coefficients(f_coeffs, f_exps, n_terms, ky,
                                         zech_table, half_order, order)
        @inbounds begin
            y_coefficients[i, 1] = h[1]
            y_coefficients[i, 2] = h[2]
            y_coefficients[i, 3] = h[3]
            y_coefficients[i, 4] = h[4]
            y_coefficients[i, 5] = h[5]
            y_coefficients[i, 6] = h[6]
            y_coefficients[i, 7] = h[7]
            y_coefficients[i, 8] = h[8]
            y_coefficients[i, 9] = h[9]
            y_coefficients[i, 10] = h[10]
            y_coefficients[i, 11] = h[11]
            y_coefficients[i, 12] = h[12]
            y_coefficients[i, 13] = h[13]
            y_coefficients[i, 14] = h[14]
            y_coefficients[i, 15] = h[15]
        end
        i += stride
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
                             y_coefficients,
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
        acc += _zech_cubic_chunk_count(Val(:zech), item, y_coefficients,
                                        zech_table, leaders, leader_sizes,
                                        leader_steps, leader_reps,
                                        case1_log, case3b_log, nothing,
                                        case3b_exp, half_order, order, q_pow,
                                        chunks_per_leader)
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
        acc += _zech_cubic_leader_count(Val(:zech), i, f_coeffs, f_exps, n_terms,
                                         zech_table, case1_log, case3b_log, nothing,
                                         case3b_exp, half_order, order, q_pow,
                                         leaders, leader_sizes)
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
                              y_coefficients,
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
        acc += _zech_cubic_chunk_count(Val(:ztrace), item, y_coefficients,
                                        zech_table, leaders, leader_sizes,
                                        leader_steps, leader_reps, nothing, nothing,
                                        trace_bits, Int64(0), half_order, order, q_pow,
                                        chunks_per_leader)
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
        acc += _zech_cubic_leader_count(Val(:ztrace), i, f_coeffs, f_exps, n_terms,
                                         zech_table, nothing, nothing, trace_bits,
                                         Int64(0), half_order, order, q_pow,
                                         leaders, leader_sizes)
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
                                  y_coefficients,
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
        acc += _zech_quartic_chunk_count(Val(:gcd), item, y_coefficients,
                                          zech_table, nothing, nothing, Int64(0),
                                          leaders, leader_sizes, leader_steps, leader_reps,
                                          half_order, order, q, q_pow, chunks_per_leader)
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
        acc += _zech_quartic_leader_count(Val(:gcd), i, f_coeffs, f_exps, n_terms,
                                            zech_table, nothing, nothing, Int64(0),
                                            leaders, leader_sizes, half_order, order,
                                            q, q_pow)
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
                                 y_coefficients,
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
        acc += _zech_quartic_chunk_count(Val(:table), item, y_coefficients,
                                          zech_table, table2d, cbrt_log, dim,
                                          leaders, leader_sizes, leader_steps, leader_reps,
                                          half_order, order, q, q_pow, chunks_per_leader)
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
        acc += _zech_quartic_leader_count(Val(:table), i, f_coeffs, f_exps, n_terms,
                                            zech_table, table2d, cbrt_log, dim,
                                            leaders, leader_sizes, half_order, order,
                                            q, q_pow)
        i += stride
    end

    acc = @groupreduce(+, acc, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        @inbounds partials[@index(Group, Linear)] = acc
    end
    return nothing

end
