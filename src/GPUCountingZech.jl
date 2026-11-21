# ============================================================
# Zech-logarithm GPU point counting for K3 surfaces over F_{3^n}
#
# Same algorithm as GPUCountingCached.jl, but field arithmetic
# is done in Zech log representation: multiplication = integer
# addition, inversion = integer subtraction, addition = table lookup.
#
# Additional optimizations over the cached version:
#   * Frobenius-orbit counting: root counts of g(w) = f(w,x0,y0,1)
#     are invariant under (x0,y0) → (x0³,y0³) since f has F_3
#     coefficients. Only one representative per orbit is evaluated,
#     weighted by orbit size — ~q× less work in the 3D stratum.
#     Orbits are enumerated via cyclotomic coset leaders of the
#     y-coordinate (precomputed per field, reused across surfaces).
#   * Euler criterion = log parity: α^k is a square iff k is even
#     (the group order 3^q − 1 is even). No exponentiation needed.
#   * Case tables re-indexed by Zech log (no exp_table lookup) and
#     coordinates enumerated directly in log space (no log_table).
#   * Per-leader hoisting: the 34-term sparse polynomial loop is
#     collapsed once per (leader, x-chunk) into 14 coefficients
#     h_{ew,ex}(y0); each x then needs only ~10 Zech additions.
#   * One atomic per warp (register accumulation + shuffle reduce)
#     instead of one atomic per (x0,y0) pair.
# ============================================================

# Number of consecutive x values processed per work item in the 3D
# kernel; amortizes the per-leader h_{ew,ex} precomputation.
const ZECH_CHUNK = 16

# ============================================================
# Data structure: bundles ZeroTable + ZechFieldTable + derived
# log-indexed tables and Frobenius coset leaders
# ============================================================

struct ZechCachedTable{ZT<:ZeroTable, FT<:ZechFieldTable,
                       C1<:AbstractVector{UInt8}, C3<:AbstractVector{UInt8},
                       L<:AbstractVector{Int32}, S<:AbstractVector{Int32},
                       ST<:AbstractVector{Int32}, R<:AbstractVector{Int32}}
    zero_table::ZT
    field_table::FT
    case1_log::C1 # size order+1: [1] = count for id=0, [k+2] = count for id=α^k
    case3b_log::C3 # size order: [k+1] = count for λ=α^k
    leaders::L   # coset leader logs (ZECH_ZERO entry covers the zero element)
    leader_sizes::S # coset size s for each leader
    leader_steps::ST # 3^s mod order for each leader
    leader_reps::R # q ÷ s for each leader
    n_leaders::Int64
    case1_cpu::Vector{UInt8}        # CPU copies of the element-indexed case tables,
    case3b_cpu::Vector{UInt8}       # used for the O(1) 1D-stratum lookup
    q::Int
end

# ============================================================
# Frobenius coset leaders (CPU, O(3^q))
#
# A "leader" is the minimal log in its cyclotomic coset under
# k → 3k mod order. The zero field element gets a ZECH_ZERO
# entry with coset size 1.
# ============================================================

function compute_frobenius_leaders(q::Int)
    order = Int64(3)^q - 1
    leaders = Int32[]
    sizes   = Int32[]

    # zero element: fixed by Frobenius
    push!(leaders, ZECH_ZERO)
    push!(sizes, Int32(1))

    visited = falses(order)
    for k in Int64(0):order-1
        visited[k+1] && continue
        # k is the smallest unvisited log, hence the leader of its coset
        s = 1
        m = (3k) % order
        while m != k
            visited[m+1] = true
            s += 1
            m = (3m) % order
        end
        push!(leaders, Int32(k))
        push!(sizes, Int32(s))
    end

    steps = Int32[powermod(3, s, order) for s in sizes]
    reps  = Int32[q ÷ s for s in sizes]
    (leaders, sizes, steps, reps)
end

# ============================================================
# Table generation
# ============================================================

function generate_zech_table(q::Int; backend=_default_backend())
    zt = generate_table(q; backend=backend)
    ft = compute_zech_field_table(q; backend=backend)

    order = Int64(3)^q - 1

    # Permute element-indexed case tables into log-indexed ones
    exp_cpu = ft.exp_table               # exp_cpu[k+1] = element index of α^k
    c1      = Array(zt.case1_table)      # c1[idx+1]    = count for id with element index idx
    c3b     = Array(zt.case3b_table)     # c3b[idx]     = count for λ with element index idx ≥ 1

    case1_log = Vector{UInt8}(undef, order + 1)
    case1_log[1] = c1[1]                 # id = 0 (element index 0)
    for k in 0:order-1
        case1_log[k+2] = c1[exp_cpu[k+1] + 1]
    end

    case3b_log = Vector{UInt8}(undef, order)
    for k in 0:order-1
        case3b_log[k+1] = c3b[exp_cpu[k+1]]
    end

    leaders, sizes, steps, reps = compute_frobenius_leaders(q)

    ZechCachedTable(zt, ft,
                    _backend_copy(backend, case1_log), _backend_copy(backend, case3b_log),
                    _backend_copy(backend, leaders), _backend_copy(backend, sizes),
                    _backend_copy(backend, steps), _backend_copy(backend, reps),
                    Int64(length(leaders)),
                    c1, c3b, q)
end

# ============================================================
# Count roots using Zech arithmetic (same case analysis as
# GPUCountingCached.jl, but with log-indexed tables and the
# parity Euler criterion)
# ============================================================

function _count_roots_zech(g0::Int32, g1::Int32, g2::Int32, g3::Int32,
                           case1_log, case3b_log,
                           zech_table,
                           case3b_exp::Int64,
                           half_order::Int32, order::Int32,
                           q_pow::Int64)

    if !zech_iszero(g3)
        if !zech_iszero(g2)
            # Case 1 (a ≠ 0): a = g2/g3, b = g1/g3, c = g0/g3, t = b/a = g1/g2
            inv_g2 = zech_inv(g2, order)
            inv_g3 = zech_inv(g3, order)

            t = zech_mul(g1, inv_g2, order)    # g1/g2
            b = zech_mul(g1, inv_g3, order)    # g1/g3
            c = zech_mul(g0, inv_g3, order)    # g0/g3

            # k = t³ - b·t + c
            t3 = zech_mul(zech_mul(t, t, order), t, order)
            bt = zech_mul(b, t, order)
            neg_bt = zech_neg(bt, half_order, order)
            k = zech_add(zech_add(t3, neg_bt, zech_table, order), c, zech_table, order)

            # inv_a = g3/g2 = g3 * inv_g2
            inv_a = zech_mul(g3, inv_g2, order)
            inv_a3 = zech_mul(zech_mul(inv_a, inv_a, order), inv_a, order)
            id = zech_mul(k, inv_a3, order)

            # Log-indexed lookup: slot 1 holds id = 0
            idx = zech_iszero(id) ? Int32(0) : id + Int32(1)
            return Int32(@inbounds case1_log[idx + 1])

        elseif zech_iszero(g1)
            # Case 2 (a=0, b=0): w³ + c → always 1 root
            return Int32(1)

        elseif zech_iszero(g0)
            # Case 3a (a=0, b≠0, c=0): -g1/g3 is a square iff its log is even
            # (squareness trick: same parity as log of -g1·g3)
            val = zech_neg(zech_mul(g1, g3, order), half_order, order)
            return iseven(val) ? Int32(3) : Int32(1)

        else
            # Case 3b (a=0, b≠0, c≠0):
            # b = g1/g3, inv_c = g3/g0
            inv_g3 = zech_inv(g3, order)
            inv_g0 = zech_inv(g0, order)
            b = zech_mul(g1, inv_g3, order)
            inv_c = zech_mul(g3, inv_g0, order)

            # λ = b · inv(c)^{2·3^{q-1}}  →  in Zech: b + case3b_exp·inv_c
            temp = zech_pow(inv_c, case3b_exp, order)
            lambda = zech_mul(b, temp, order)

            # λ ≠ 0 guaranteed in this branch; log-indexed lookup
            return Int32(@inbounds case3b_log[lambda + 1])
        end

    elseif !zech_iszero(g2)
        # ---- degree 2: discriminant test ----
        inv_g2 = zech_inv(g2, order)
        bp = zech_mul(g1, inv_g2, order)     # b' = g1/g2
        cp = zech_mul(g0, inv_g2, order)     # c' = g0/g2
        # Δ = b'² - c'
        bp2 = zech_mul(bp, bp, order)
        disc = zech_sub(bp2, cp, zech_table, half_order, order)
        if zech_iszero(disc)
            return Int32(1)
        end
        # Δ is a square iff its log is even
        return iseven(disc) ? Int32(2) : Int32(0)

    elseif !zech_iszero(g1)
        # ---- degree 1: exactly 1 root ----
        return Int32(1)

    elseif !zech_iszero(g0)
        # ---- degree 0, nonzero constant: 0 roots ----
        return Int32(0)

    else
        # ---- zero polynomial: all elements are roots ----
        return Int32(q_pow)
    end
end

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

function zech_npc_kernel_3d(counter,
                             f_coeffs, f_exps, n_terms::Int32,
                             zech_table,
                             case1_log, case3b_log,
                             leaders, leader_sizes, leader_steps, leader_reps,
                             case3b_exp::Int64,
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
# (root counts are Frobenius-invariant here too)
# ============================================================

function _build_g_2d_zech(f_coeffs, f_exps, n_terms::Int32,
                           x0::Int32,
                           zech_table,
                           half_order::Int32, order::Int32)
    g0 = ZECH_ZERO
    g1 = ZECH_ZERO
    g2 = ZECH_ZERO
    g3 = ZECH_ZERO

    x0_2 = zech_mul(x0, x0, order)
    x0_3 = zech_mul(x0_2, x0, order)
    x0_4 = zech_mul(x0_2, x0_2, order)

    for i in 1:n_terms
        cv = @inbounds f_coeffs[i]
        ev = @inbounds f_exps[i]

        ew = (ev)       & 0xff
        ex = (ev >> 8)  & 0xff
        ez = (ev >> 24) & 0xff

        # z = 0: skip terms with ez > 0; y = 1: y^ey = 1
        ez > 0 && continue

        # Select precomputed power of x0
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
        else               g3 = zech_add(g3, contrib, zech_table, order)
        end
    end

    (g0, g1, g2, g3)
end

function zech_npc_kernel_2d(counter,
                             f_coeffs, f_exps, n_terms::Int32,
                             zech_table,
                             case1_log, case3b_log,
                             leaders, leader_sizes,
                             case3b_exp::Int64,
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

        nroots = _count_roots_zech(g0, g1, g2, g3,
                                    case1_log, case3b_log,
                                    zech_table,
                                    case3b_exp,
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
# Host function: zech_naive_point_count
# ============================================================

# Overload 3 (main implementation): with ZechCachedTable
function _zech_naive_point_count_cuda(f::MPolyRingElem, K::FqField, t::ZechCachedTable)
    p = Int(characteristic(K))
    @assert p == 3 "Only characteristic 3 is currently supported"

    q  = Int(degree(K))
    qn = Int64(3)^q

    # Validate table
    ft = t.field_table
    if Int(ft.q) != qn
        throw(ArgumentError("ZechFieldTable q=$(ft.q) does not match field size $qn"))
    end

    # Detect w^4 coefficient: if nonzero, g(w) has degree 4 and the
    # cubic case-analysis tables don't apply — use the Frobenius+GCD path.
    es = exponents(f)
    cs = coefficients(f)
    has_w4 = false
    for (c, e) in zip(cs, es)
        if e[1] == 4 && !iszero(lift(ZZ, c))
            has_w4 = true
            break
        end
    end
    if has_w4
        return _zech_naive_point_count_deg4_cuda(f, K, t)
    end

    mp  = get_minpoly(q)
    FT  = GF3Elem{q, mp}

    f_coeffs, f_exps, n_terms = poly_to_gpu(f)

    # Precomputed constants
    case3b_exp = (Int64(2) * Int64(3)^(q - 1)) % (qn - Int64(1))
    q_pow      = qn

    counter = CUDA.zeros(Int64, 1)
    threads = 256
    max_blocks = Int32(65535)

    # ---- 0D: check f(1, 0, 0, 0) on CPU using GF3Elem ----
    f_coeffs_cpu = Array(f_coeffs)
    f_exps_cpu   = Array(f_exps)
    val_0d = _eval_poly_cpu(f_coeffs_cpu, f_exps_cpu, n_terms,
                             one(FT), zero(FT), zero(FT), zero(FT))
    count_0d = iszero(val_0d) ? 1 : 0

    # ---- 1D: g(w) = f(w, 1, 0, 0) — count roots on CPU using GF3Elem ----
    euler_exp = (qn - Int64(1)) ÷ Int64(2)
    g0, g1, g2, g3 = _build_g_1d_cached(f_coeffs_cpu, f_exps_cpu, n_terms, FT)
    frob_iters = Int32(q - 1)
    count_1d = if !iszero(g3)
        inv_g3 = inv(g3)
        a = g2 * inv_g3; b = g1 * inv_g3; c = g0 * inv_g3
        _count_roots_1d_table(a, b, c, euler_exp, frob_iters,
                               t.case1_cpu, t.case3b_cpu)
    elseif !iszero(g2)
        inv_g2 = inv(g2)
        bp = g1 * inv_g2; cp = g0 * inv_g2
        disc = bp * bp - cp
        if iszero(disc); 1
        elseif isone(_pow_positive(disc, euler_exp)); 2
        else 0 end
    elseif !iszero(g1); 1
    elseif !iszero(g0); 0
    else Int(qn)
    end

    # ---- 2D: one thread per x-coset leader ----
    blocks_2d = Int32(min(cld(t.n_leaders, threads), max_blocks))
    @cuda threads=threads blocks=blocks_2d zech_npc_kernel_2d(
        counter, f_coeffs, f_exps, n_terms,
        ft.zech_table,
        t.case1_log, t.case3b_log,
        t.leaders, t.leader_sizes,
        case3b_exp,
        ft.half_order, ft.order,
        q_pow, t.n_leaders)

    # ---- 3D: one work item per (y-coset leader, chunk of x's) ----
    chunks_per_leader = cld(qn, Int64(ZECH_CHUNK))
    total_items = t.n_leaders * chunks_per_leader
    blocks_3d = Int32(min(cld(total_items, threads), max_blocks))
    @cuda threads=threads blocks=blocks_3d zech_npc_kernel_3d(
        counter, f_coeffs, f_exps, n_terms,
        ft.zech_table,
        t.case1_log, t.case3b_log,
        t.leaders, t.leader_sizes, t.leader_steps, t.leader_reps,
        case3b_exp,
        ft.half_order, ft.order,
        q_pow, chunks_per_leader, total_items)

    CUDA.synchronize()

    total = Base.checked_add(Base.checked_add(Int64(Array(counter)[1]), Int64(count_0d)), Int64(count_1d))
    return total
end

# CPU helper for the 1D stratum: same case analysis as the kernels,
# but a single polynomial — O(1) lookups in the CPU table copies
# (replaces the O(3^q) brute-force scan in _count_roots_1d_cpu).
function _count_roots_1d_table(a::F, b::F, c::F, euler_exp::Int64,
                                frob_iters::Int32,
                                case1_cpu::Vector{UInt8},
                                case3b_cpu::Vector{UInt8}) where F
    if !iszero(a)
        inv_a = inv(a)
        t = b * inv_a
        k = t * t * t - b * t + c
        inv_a3 = inv_a * inv_a * inv_a
        id = k * inv_a3
        return Int(case1_cpu[gf3elem_to_index(id) + 1])
    elseif iszero(b)
        return 1
    elseif iszero(c)
        euler = _pow_positive(-b, euler_exp)
        return isone(euler) ? 3 : 1
    else
        inv_c = inv(c)
        temp = inv_c
        for _ in Int32(1):frob_iters
            temp = temp * temp * temp
        end
        temp = temp * temp
        lambda = b * temp
        return Int(case3b_cpu[gf3elem_to_index(lambda)])
    end
end

# Overload 1: (f, K) — generate table on the fly
function _zech_naive_point_count_cuda_default(f::MPolyRingElem, K::FqField)
    q = Int(degree(K))
    t = generate_zech_table(q)
    zech_naive_point_count(f, K, t)
end

# Overload 2: (f) — use base ring
function _zech_naive_point_count_cuda_default_ring(f::MPolyRingElem)
    zech_naive_point_count(f, base_ring(f))
end
