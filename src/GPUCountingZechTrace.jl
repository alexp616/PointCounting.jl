# ============================================================
# Table-free cubic point counting via the Artin–Schreier trace.
#
# Same strata / Frobenius-orbit / per-leader-hoisting structure as
# GPUCountingZech.jl, but the per-thread root count of the cubic
# g(w) = f(w,x0,y0,1) (w^4 coeff = 0) is decided WITHOUT lookup
# tables. In Zech logs:
#   * "is a square"  = log parity        (Euler criterion, free)
#   * sqrt(·)        = halve the log      (free)
#   * the 0-vs-3 split for a square discriminant is an
#     Artin–Schreier trace condition, computed on the fly as
#     n-1 cube-and-add Zech steps.
# This removes the case1/case3b tables entirely (and with them the
# MAX_Q cap): only the Zech addition table + Frobenius coset
# leaders are needed. See updated_zeros.md, Part I.
# ============================================================

# ------------------------------------------------------------
# Lightweight table: field arithmetic + Frobenius coset leaders
# + a bit-packed Artin–Schreier trace table. The trace table is
# the only O(3^q) array (1 bit per field element, surface-
# independent), and it stays tiny: 3^q/8 bytes (≈22 KB at q=11,
# ≈145 MB at q=19) — far smaller than the cubic case tables it
# replaces, so the no-MAX_Q property is preserved. It removes the
# per-thread trace LOOP (q−1 64-bit mods + q−1 table lookups for
# ~half the threads), which profiling showed dominates at high q.
# ------------------------------------------------------------
struct ZechLeaderTable{FT<:ZechFieldTable, L<:AbstractVector{Int32},
                       S<:AbstractVector{Int32}, ST<:AbstractVector{Int32},
                       R<:AbstractVector{Int32}, TB<:AbstractVector{UInt32}}
    field_table::FT
    leaders::L
    leader_sizes::S
    leader_steps::ST
    leader_reps::R
    trace_bits::TB # bit k = 1 ⟺ Tr_{F_{3^q}/F_3}(α^k) == 0
    n_leaders::Int64
    q::Int
end

# ------------------------------------------------------------
# Bit-packed table of the Artin–Schreier trace condition:
# trace_bits has bit k set iff Tr(α^k) == 0 (k a Zech log,
# 0 ≤ k < order). O(3^q · q) one-time CPU build; surface-
# independent (reused across every surface at this q).
# ------------------------------------------------------------
function compute_trace_bits(q::Int, ft::ZechFieldTable)
    mp = get_minpoly(q)
    FT = GF3Elem{q, mp}
    order = Int64(3)^q - 1
    nwords = Int64(cld(order, 32))
    bits = zeros(UInt32, nwords)
    exp_cpu = ft.exp_table                  # exp_cpu[k+1] = element index of α^k
    for k in 0:order-1
        x = index_to_gf3elem(Int64(exp_cpu[k+1]), FT)
        # Tr(x) = Σ_{i=0}^{q-1} x^{3^i}; land in F_3, test == 0.
        tr = x
        xp = x
        for _ in 1:q-1
            xp = xp * xp * xp               # Frobenius (cube)
            tr = tr + xp
        end
        if iszero(tr)
            w = (k >> 5) + 1
            @inbounds bits[w] |= (UInt32(1) << (k & 31))
        end
    end
    bits
end

function generate_zech_leader_table(q::Int; backend=_default_backend())
    ft = compute_zech_field_table(q; backend=backend)
    leaders, sizes, steps, reps = compute_frobenius_leaders(q)
    trace_bits = compute_trace_bits(q, ft)
    ZechLeaderTable(ft,
                    _backend_copy(backend, leaders), _backend_copy(backend, sizes),
                    _backend_copy(backend, steps), _backend_copy(backend, reps),
                    _backend_copy(backend, trace_bits),
                    Int64(length(leaders)), q)
end

# ------------------------------------------------------------
# Tr_{F_{3^q}/F_3}(α^k) == 0 ?   O(1) bit-table lookup.
# (k a Zech log; ZECH_ZERO ⟹ x = 0 ⟹ Tr = 0.)
# ------------------------------------------------------------
@inline function zech_trace_is_zero(k::Int32, trace_bits)
    k == ZECH_ZERO && return true
    w = @inbounds trace_bits[(k >> 5) + 1]
    return (w >> (k & Int32(31))) & UInt32(1) == UInt32(1)
end

# ------------------------------------------------------------
# Per-thread root count of g0 + g1 w + g2 w² + g3 w³, table-free.
# Mirrors _count_roots_zech but replaces the two table lookups
# (Case 1, Case 3b) with a discriminant-parity + trace test.
# ------------------------------------------------------------
@inline function _count_roots_zech_trace(g0::Int32, g1::Int32, g2::Int32, g3::Int32,
                                         trace_bits,
                                         zech_table,
                                         half_order::Int32, order::Int32,
                                         q_pow::Int64)
    if !zech_iszero(g3)
        if !zech_iszero(g2)
            # ---- Case 1 (a ≠ 0): id = t = k/a³, disc(v³+v²+t) = -t ----
            inv_g2 = zech_inv(g2, order)
            inv_g3 = zech_inv(g3, order)

            t = zech_mul(g1, inv_g2, order)    # g1/g2
            b = zech_mul(g1, inv_g3, order)    # g1/g3
            c = zech_mul(g0, inv_g3, order)    # g0/g3

            t3 = zech_mul(zech_mul(t, t, order), t, order)
            bt = zech_mul(b, t, order)
            neg_bt = zech_neg(bt, half_order, order)
            k = zech_add(zech_add(t3, neg_bt, zech_table, order), c, zech_table, order)

            inv_a = zech_mul(g3, inv_g2, order)
            inv_a3 = zech_mul(zech_mul(inv_a, inv_a, order), inv_a, order)
            id = zech_mul(k, inv_a3, order)

            nt = zech_neg(id, half_order, order)        # -t  ( = disc )
            zech_iszero(nt) && return Int32(2)          # t = 0 → v²(v+1): 2 roots
            isodd(nt) && return Int32(1)                # -t nonsquare → 1 root
            slog = nt >> 1                              # log of sqrt(-t)
            return zech_trace_is_zero(slog, trace_bits) ? Int32(3) : Int32(0)

        elseif zech_iszero(g1)
            # Case 2 (a=0, b=0): w³ + c → 1 root
            return Int32(1)

        elseif zech_iszero(g0)
            # Case 3a (a=0, b≠0, c=0): -g1/g3 square iff log of -g1·g3 is even
            val = zech_neg(zech_mul(g1, g3, order), half_order, order)
            return iseven(val) ? Int32(3) : Int32(1)

        else
            # ---- Case 3b (a=0, b≠0, c≠0): depressed w³ + b'w + c' ----
            # b' = g1/g3, c' = g0/g3. 3 roots ⟺ -b' a nonzero square and
            # Tr(c'/(b'·sqrt(-b'))) = 0.
            inv_g3 = zech_inv(g3, order)
            bp = zech_mul(g1, inv_g3, order)
            cp = zech_mul(g0, inv_g3, order)

            nb = zech_neg(bp, half_order, order)        # -b'
            isodd(nb) && return Int32(1)                # -b' nonsquare → 1 root
            slog = nb >> 1                              # log of sqrt(-b')
            denom = zech_mul(bp, slog, order)           # b'·sqrt(-b')
            arg = zech_mul(cp, zech_inv(denom, order), order)
            return zech_trace_is_zero(arg, trace_bits) ? Int32(3) : Int32(0)
        end

    elseif !zech_iszero(g2)
        # ---- degree 2: discriminant parity test ----
        inv_g2 = zech_inv(g2, order)
        bp = zech_mul(g1, inv_g2, order)
        cp = zech_mul(g0, inv_g2, order)
        bp2 = zech_mul(bp, bp, order)
        disc = zech_sub(bp2, cp, zech_table, half_order, order)
        zech_iszero(disc) && return Int32(1)
        return iseven(disc) ? Int32(2) : Int32(0)

    elseif !zech_iszero(g1)
        return Int32(1)                                 # degree 1
    elseif !zech_iszero(g0)
        return Int32(0)                                 # nonzero constant
    else
        return Int32(q_pow)                             # zero polynomial
    end
end

# ============================================================
# 3D kernel: one work item per (y-coset leader, chunk of x's).
# Identical structure to zech_npc_kernel_3d, but no case tables
# and the root call is the trace-based counter (n threaded in).
# ============================================================
function ztrace_npc_kernel_3d(counter,
                              f_coeffs, f_exps, n_terms::Int32,
                              zech_table, trace_bits,
                              leaders, leader_sizes, leader_steps, leader_reps,
                              half_order::Int32, order::Int32,
                              q_pow::Int64,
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
function ztrace_npc_kernel_2d(counter,
                              f_coeffs, f_exps, n_terms::Int32,
                              zech_table, trace_bits,
                              leaders, leader_sizes,
                              half_order::Int32, order::Int32,
                              q_pow::Int64,
                              n_leaders::Int64)
    tid    = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = Int64(gridDim().x) * blockDim().x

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
# Host function: ztrace_naive_point_count (cubic only)
# ============================================================
function _ztrace_naive_point_count_cuda(f::MPolyRingElem, K::FqField, t::ZechLeaderTable)
    p = Int(characteristic(K))
    @assert p == 3 "Only characteristic 3 is currently supported"

    q  = Int(degree(K))
    qn = Int64(3)^q

    ft = t.field_table
    if Int(ft.q) != qn
        throw(ArgumentError("ZechFieldTable q=$(ft.q) does not match field size $qn"))
    end

    # This method is cubic-only.
    es = exponents(f)
    cs = coefficients(f)
    for (c, e) in zip(cs, es)
        if e[1] == 4 && !iszero(lift(ZZ, c))
            throw(DomainError(f, "ztrace_naive_point_count handles only g of degree ≤ 3 " *
                                 "(w^4 coefficient must be 0); use deg4table_naive_point_count"))
        end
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

    # ---- 1D: g(w) = f(w,1,0,0) on CPU via GF3Elem count_roots (single poly) ----
    g0, g1, g2, g3, g4 = _build_g_1d_deg4(f_coeffs_cpu, f_exps_cpu, n_terms, FT)
    g1d = poly_from_coeffs((g0, g1, g2, g3, g4))
    count_1d = poly_iszero(g1d) ? Int(qn) : Int(count_roots(poly_make_monic(g1d), q))

    # ---- 2D: one thread per x-coset leader ----
    blocks_2d = Int32(min(cld(t.n_leaders, threads), max_blocks))
    @cuda threads=threads blocks=blocks_2d ztrace_npc_kernel_2d(
        counter, f_coeffs, f_exps, n_terms,
        ft.zech_table, t.trace_bits,
        t.leaders, t.leader_sizes,
        ft.half_order, ft.order,
        q_pow, t.n_leaders)

    # ---- 3D: one work item per (y-coset leader, chunk of x's) ----
    chunks_per_leader = cld(qn, Int64(ZECH_CHUNK))
    total_items = t.n_leaders * chunks_per_leader
    blocks_3d = Int32(min(cld(total_items, threads), max_blocks))
    @cuda threads=threads blocks=blocks_3d ztrace_npc_kernel_3d(
        counter, f_coeffs, f_exps, n_terms,
        ft.zech_table, t.trace_bits,
        t.leaders, t.leader_sizes, t.leader_steps, t.leader_reps,
        ft.half_order, ft.order,
        q_pow, chunks_per_leader, total_items)

    CUDA.synchronize()

    return Int(Base.checked_add(Base.checked_add(Int64(Array(counter)[1]), Int64(count_0d)), Int64(count_1d)))
end

# Overload: (f, K) — build the lightweight table on the fly
function _ztrace_naive_point_count_cuda_default(f::MPolyRingElem, K::FqField)
    t = generate_zech_leader_table(Int(degree(K)))
    ztrace_naive_point_count(f, K, t)
end

# Overload: (f) — use base ring
_ztrace_naive_point_count_cuda_default_ring(f::MPolyRingElem) = _ztrace_naive_point_count_cuda_default(f, base_ring(f))
