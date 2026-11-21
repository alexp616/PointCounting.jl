# ============================================================
# Cached GPU point counting for K3 surfaces over F_{3^n}
#
# Exploits the assumption that the w^4 coefficient is zero,
# reducing g(w) to degree ≤ 3 and using precomputed lookup
# tables instead of Frobenius + GCD.
# ============================================================

const MAX_Q = 11

# ============================================================
# Data structures
# ============================================================

struct ZeroTable
    case1_table::AbstractVector{UInt8} # size 3^q, indexed by element index (0-based)
    case3b_table::AbstractVector{UInt8} # size 3^q - 1, indexed by (element index - 1)
    q::Int
end

struct ZeroTables
    tables::Vector{Union{Nothing, ZeroTable}}   # length MAX_Q
end

# ============================================================
# Table computation (CPU, scatter approach, O(3^n) each)
# ============================================================

function compute_case1_table(q::Int)
    mp = get_minpoly(q)
    FT = GF3Elem{q, mp}
    qn = Int64(3)^q
    table = zeros(UInt8, qn)

    for v_idx in Int64(0):Int64(qn - 1)
        v = index_to_gf3elem(v_idx, FT)
        # v is a root of v³ + v² + id = 0  ⟺  id = -(v³ + v²)
        id = -(v * v * v + v * v)
        table[gf3elem_to_index(id) + 1] += UInt8(1)
    end
    table
end

function compute_case3b_table(q::Int)
    mp = get_minpoly(q)
    FT = GF3Elem{q, mp}
    qn = Int64(3)^q
    table = zeros(UInt8, qn - 1)

    # v = 0 is never a root of v³ + λv + 1 (gives 0 + 0 + 1 = 1 ≠ 0), skip
    for v_idx in Int64(1):Int64(qn - 1)
        v = index_to_gf3elem(v_idx, FT)
        # v is a root of v³ + λv + 1 = 0  ⟺  λ = -(v² + v⁻¹)
        lambda = -(v * v + inv(v))
        # λ could be zero (when v³ = -1); skip if so
        if !iszero(lambda)
            table[gf3elem_to_index(lambda)] += UInt8(1)   # index(λ) ≥ 1 since λ ≠ 0
        end
    end
    table
end

# ============================================================
# Serialization / generation
# ============================================================

function serialize_table(q::Int)
    (q < 1 || q > MAX_Q) && throw(ArgumentError("Invalid q=$q, must be in [1, $MAX_Q]"))

    c1 = compute_case1_table(q)
    c3b = compute_case3b_table(q)

    mkpath("serialized")
    open("serialized/cache_$q.jls", "w") do io
        Serialization.serialize(io, (c1, c3b))
    end
    nothing
end

function generate_table(q::Int; backend=_default_backend())
    (q < 1 || q > MAX_Q) && throw(ArgumentError("Invalid q=$q, must be in [1, $MAX_Q]"))

    path = "serialized/cache_$q.jls"
    if isfile(path)
        c1, c3b = open(path, "r") do io
            Serialization.deserialize(io)
        end
    else
        c1 = compute_case1_table(q)
        c3b = compute_case3b_table(q)
    end

    ZeroTable(_backend_copy(backend, c1), _backend_copy(backend, c3b), q)
end

function generate_tables(; backend=_default_backend())
    tables = Vector{Union{Nothing, ZeroTable}}(nothing, MAX_Q)
    for q in 1:MAX_Q
        tables[q] = generate_table(q; backend=backend)
    end
    ZeroTables(tables)
end

# ============================================================
# Root counting helper — called per-thread from GPU kernels.
# Implements the full case analysis from zeros.md.
# ============================================================

function _count_roots_cached(
        g0::F, g1::F, g2::F, g3::F,
        case1_table, case3b_table,
        euler_exp::Int64, frob_iters::Int32,
        q_pow::Int64,              # = 3^q (for zero-poly edge case)
        ::Val{FT}) where {F, FT}

    if !iszero(g3)
        # ---- degree 3: branch on unnormalized coefficients first ----
        if !iszero(g2)
            # Case 1 (a ≠ 0): Montgomery batch inversion for inv(g2) and inv(g3)
            product = g2 * g3
            inv_product = inv(product)
            inv_g2 = g3 * inv_product
            inv_g3 = g2 * inv_product

            # t = b/a = (g1/g3)/(g2/g3) = g1/g2
            t = g1 * inv_g2
            # b = g1/g3, c = g0/g3
            b = g1 * inv_g3
            c = g0 * inv_g3
            # k = t³ - b·t + c  (since 2 = -1 in char 3)
            bt = b * t
            k = t * t * t - bt + c
            # id = k / a³ where a = g2/g3, so inv_a = g3·inv_g2 (already have inv_g2)
            # inv_a³ = (g3·inv_g2)³ = g3³·inv_g2³
            # But simpler: inv_a = g3 * inv_g2, inv_a³ = inv_a * inv_a * inv_a
            inv_a = g3 * inv_g2
            inv_a3 = inv_a * inv_a * inv_a
            id = k * inv_a3
            idx = gf3elem_to_index(id)
            return Int32(@inbounds case1_table[idx + 1])
        elseif iszero(g1)
            # Case 2 (a=0, b=0): w³ + c → always 1 root. No inversion needed.
            return Int32(1)
        elseif iszero(g0)
            # Case 3a (a=0, b≠0, c=0): w³ + bw → check if -b is a square.
            # Squareness trick: (-g1/g3)^((q-1)/2) = (-g1·g3)^((q-1)/2)
            # since g3^{-(q-1)/2} = g3^{(q-1)/2} (Fermat). No inversion needed!
            val = -(g1 * g3)
            euler = _pow_positive(val, euler_exp)
            return isone(euler) ? Int32(3) : Int32(1)
        else
            # Case 3b (a=0, b≠0, c≠0): Montgomery batch inversion for inv(g0) and inv(g3)
            product = g0 * g3
            inv_product = inv(product)
            inv_g0 = g3 * inv_product
            inv_g3 = g0 * inv_product

            # b = g1/g3, c = g0/g3, inv_c = g3/g0 = g3·inv_g0
            b = g1 * inv_g3
            inv_c = g3 * inv_g0
            # λ = b · inv(c)^{2·3^{n-1}}: cube (n-1) times, then square
            temp = inv_c
            for _ in Int32(1):frob_iters
                temp = temp * temp * temp
            end
            temp = temp * temp
            lambda = b * temp
            idx = gf3elem_to_index(lambda)
            return Int32(@inbounds case3b_table[idx])
        end
    elseif !iszero(g2)
        # ---- degree 2: discriminant test ----
        inv_g2 = inv(g2)
        bp = g1 * inv_g2
        cp = g0 * inv_g2
        # Δ = b'² - c'  (since 4 ≡ 1 in char 3)
        disc = bp * bp - cp
        if iszero(disc)
            return Int32(1)
        end
        euler = _pow_positive(disc, euler_exp)
        return isone(euler) ? Int32(2) : Int32(0)
    elseif !iszero(g1)
        # ---- degree 1: exactly 1 root ----
        return Int32(1)
    elseif !iszero(g0)
        # ---- degree 0, nonzero constant: 0 roots ----
        return Int32(0)
    else
        # ---- zero polynomial: all elements are roots ----
        return Int32(q_pow)
    end
end

# ============================================================
# Build g(w) = f(w, x0, y0, 1) — only 4 coefficients (w^4 = 0)
# ============================================================

function _build_g_cached(f_coeffs, f_exps, n_terms::Int32,
                          x0::GF3Elem{N, MP}, y0::GF3Elem{N, MP}) where {N, MP}
    F = GF3Elem{N, MP}
    z = zero(F)
    g0, g1, g2, g3 = z, z, z, z

    # Precompute powers of x0 and y0 (exponents range 0–4 for degree-4 polynomial)
    x0_2 = x0 * x0
    x0_3 = x0_2 * x0
    x0_4 = x0_2 * x0_2
    y0_2 = y0 * y0
    y0_3 = y0_2 * y0
    y0_4 = y0_2 * y0_2

    for i in 1:n_terms
        cv  = @inbounds f_coeffs[i]
        ev  = @inbounds f_exps[i]

        ew = (ev)       & 0xff
        ex = (ev >> 8)  & 0xff
        ey = (ev >> 16) & 0xff

        # Select precomputed power of x0
        x_pow = if ex == 0x00; one(F)
                elseif ex == 0x01; x0
                elseif ex == 0x02; x0_2
                elseif ex == 0x03; x0_3
                else               x0_4
                end

        # Select precomputed power of y0
        y_pow = if ey == 0x00; one(F)
                elseif ey == 0x01; y0
                elseif ey == 0x02; y0_2
                elseif ey == 0x03; y0_3
                else               y0_4
                end

        # Multiply x_pow * y_pow, then apply scalar (cv ∈ {1,2}, and 2 = -1 in char 3)
        contrib = x_pow * y_pow
        if cv == UInt32(2)
            contrib = -contrib
        end

        if     ew == 0x00;  g0 = g0 + contrib
        elseif ew == 0x01;  g1 = g1 + contrib
        elseif ew == 0x02;  g2 = g2 + contrib
        else                g3 = g3 + contrib
        end
    end

    (g0, g1, g2, g3)
end

# ============================================================
# Build g(w) = f(w, x0, 1, 0) for 2D stratum
# ============================================================

function _build_g_2d_cached(f_coeffs, f_exps, n_terms::Int32,
                             x0::GF3Elem{N, MP}) where {N, MP}
    F = GF3Elem{N, MP}
    z = zero(F)
    g0, g1, g2, g3 = z, z, z, z

    # Precompute powers of x0
    x0_2 = x0 * x0
    x0_3 = x0_2 * x0
    x0_4 = x0_2 * x0_2

    for i in 1:n_terms
        cv  = @inbounds f_coeffs[i]
        ev  = @inbounds f_exps[i]

        ew = (ev)       & 0xff
        ex = (ev >> 8)  & 0xff
        ez = (ev >> 24) & 0xff

        # z = 0: skip terms with ez > 0; y = 1: y^ey = 1
        ez > 0 && continue

        # Select precomputed power of x0
        contrib = if ex == 0x00; one(F)
                  elseif ex == 0x01; x0
                  elseif ex == 0x02; x0_2
                  elseif ex == 0x03; x0_3
                  else               x0_4
                  end

        # Apply scalar (cv ∈ {1,2}, and 2 = -1 in char 3)
        if cv == UInt32(2)
            contrib = -contrib
        end

        if     ew == 0x00;  g0 = g0 + contrib
        elseif ew == 0x01;  g1 = g1 + contrib
        elseif ew == 0x02;  g2 = g2 + contrib
        else                g3 = g3 + contrib
        end
    end

    (g0, g1, g2, g3)
end

# ============================================================
# Build g(w) = f(w, 1, 0, 0) for 1D stratum (CPU only)
# ============================================================

function _build_g_1d_cached(f_coeffs, f_exps, n_terms::Int32,
                             ::Type{GF3Elem{N, MP}}) where {N, MP}
    F = GF3Elem{N, MP}
    z = zero(F)
    g0, g1, g2, g3 = z, z, z, z

    for i in 1:n_terms
        cv = f_coeffs[i]
        ev = f_exps[i]

        ew = (ev)       & 0xff
        ey = (ev >> 16) & 0xff
        ez = (ev >> 24) & 0xff

        # y = 0, z = 0: skip terms with ey > 0 or ez > 0
        (ey > 0 || ez > 0) && continue
        # x = 1: x^ex = 1

        cf = F(Int(cv))

        if     ew == 0;  g0 = g0 + cf
        elseif ew == 1;  g1 = g1 + cf
        elseif ew == 2;  g2 = g2 + cf
        else             g3 = g3 + cf
        end
    end

    (g0, g1, g2, g3)
end

# ============================================================
# 3D kernel: one thread per (x0, y0), count roots via tables
# ============================================================

function cached_npc_kernel_3d(counter,
                               f_coeffs, f_exps, n_terms::Int32,
                               case1_table, case3b_table,
                               euler_exp::Int64, frob_iters::Int32,
                               q_pow::Int64,
                               total_pairs::Int64,
                               ::Val{FT}) where FT
    _N = GF3_field_degree(FT)
    q = Int64(3)^_N

    tid    = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x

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

        CUDA.@atomic counter[] += nroots

        i += stride
    end
    return nothing
end

# ============================================================
# 2D kernel: one thread per x0, y=1 z=0, count roots via tables
# ============================================================

function cached_npc_kernel_2d(counter,
                               f_coeffs, f_exps, n_terms::Int32,
                               case1_table, case3b_table,
                               euler_exp::Int64, frob_iters::Int32,
                               q_pow::Int64,
                               total_elems::Int64,
                               ::Val{FT}) where FT
    tid    = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x

    i = Int64(tid)
    while i <= total_elems
        x0 = index_to_gf3elem(i - 1, FT)

        g0, g1, g2, g3 = _build_g_2d_cached(f_coeffs, f_exps, n_terms, x0)

        nroots = _count_roots_cached(g0, g1, g2, g3,
                                      case1_table, case3b_table,
                                      euler_exp, frob_iters, q_pow,
                                      Val(FT))

        CUDA.@atomic counter[] += nroots

        i += stride
    end
    return nothing
end

# ============================================================
# Host function: cached_naive_point_count
# ============================================================

# Overload 3 (main implementation): with ZeroTable
function _cached_naive_point_count_cuda(f::MPolyRingElem, K::FqField, t::ZeroTable)
    p = Int(characteristic(K))
    @assert p == 3 "Only characteristic 3 is currently supported"

    q  = Int(degree(K))
    qn = Int64(3)^q

    # Validate table
    if length(t.case1_table) != qn
        throw(ArgumentError("Invalid table: case1_table has size $(length(t.case1_table)), expected $qn"))
    end
    if length(t.case3b_table) != qn - 1
        throw(ArgumentError("Invalid table: case3b_table has size $(length(t.case3b_table)), expected $(qn - 1)"))
    end

    # Check w^4 coefficient is zero
    es = exponents(f)
    cs = coefficients(f)
    for (c, e) in zip(cs, es)
        if e[1] == 4 && !iszero(lift(ZZ, c))
            throw(DomainError(f, "w^4 term is nonzero!"))
        end
    end

    mp  = get_minpoly(q)
    FT  = GF3Elem{q, mp}
    FTV = Val(FT)

    f_coeffs, f_exps, n_terms = poly_to_gpu(f)

    # Precomputed constants for kernels
    euler_exp  = (qn - Int64(1)) ÷ Int64(2)
    frob_iters = Int32(q - 1)
    q_pow      = qn

    counter = CUDA.zeros(Int64, 1)
    threads = 256
    max_blocks = Int32(65535)

    # ---- 0D: check f(1, 0, 0, 0) ----
    f_coeffs_cpu = Array(f_coeffs)
    f_exps_cpu   = Array(f_exps)
    val_0d = _eval_poly_cpu(f_coeffs_cpu, f_exps_cpu, n_terms,
                             one(FT), zero(FT), zero(FT), zero(FT))
    count_0d = iszero(val_0d) ? 1 : 0

    # ---- 1D: g(w) = f(w, 1, 0, 0) — count roots on CPU ----
    g0, g1, g2, g3 = _build_g_1d_cached(f_coeffs_cpu, f_exps_cpu, n_terms, FT)
    count_1d = if !iszero(g3)
        inv_g3 = inv(g3)
        a = g2 * inv_g3; b = g1 * inv_g3; c = g0 * inv_g3
        _count_roots_1d_cpu(a, b, c, euler_exp, frob_iters, qn, FT)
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

    # ---- 2D: one thread per x0 ----
    total_2d  = qn
    blocks_2d = Int32(min(cld(total_2d, threads), max_blocks))
    @cuda threads=threads blocks=blocks_2d cached_npc_kernel_2d(
        counter, f_coeffs, f_exps, n_terms,
        t.case1_table, t.case3b_table,
        euler_exp, frob_iters, q_pow,
        total_2d, FTV)

    # ---- 3D: one thread per (x0, y0) ----
    total_3d  = qn^2
    blocks_3d = Int32(min(cld(total_3d, threads), max_blocks))
    @cuda threads=threads blocks=blocks_3d cached_npc_kernel_3d(
        counter, f_coeffs, f_exps, n_terms,
        t.case1_table, t.case3b_table,
        euler_exp, frob_iters, q_pow,
        total_3d, FTV)

    CUDA.synchronize()

    total = Base.checked_add(Base.checked_add(Int64(Array(counter)[1]), Int64(count_0d)), Int64(count_1d))
    return total
end

# CPU helper for 1D degree-3 root counting (same case analysis, no tables needed for just one poly)
function _count_roots_1d_cpu(a::F, b::F, c::F, euler_exp::Int64,
                              frob_iters::Int32, qn::Int64, ::Type{FT}) where {F, FT}
    if !iszero(a)
        inv_a = inv(a)
        t = b * inv_a
        k = t * t * t - b * t + c
        inv_a3 = inv_a * inv_a * inv_a
        id = k * inv_a3
        # For 1D we only have one polynomial — count roots directly
        # by evaluating v³ + v² + id for all v. But this is O(3^n).
        # Instead, use the same table approach: compute the count inline.
        count = 0
        for v_idx in Int64(0):Int64(qn - 1)
            v = index_to_gf3elem(v_idx, FT)
            val = v * v * v + v * v + id
            iszero(val) && (count += 1)
        end
        return count
    elseif iszero(b)
        return 1
    elseif iszero(c)
        neg_b = -b
        euler = _pow_positive(neg_b, euler_exp)
        return isone(euler) ? 3 : 1
    else
        inv_c = inv(c)
        temp = inv_c
        for _ in Int32(1):frob_iters
            temp = temp * temp * temp
        end
        temp = temp * temp
        lambda = b * temp
        # Count roots of v³ + λv + 1
        count = 0
        for v_idx in Int64(0):Int64(qn - 1)
            v = index_to_gf3elem(v_idx, FT)
            val = v * v * v + lambda * v + one(FT)
            iszero(val) && (count += 1)
        end
        return count
    end
end

# Overload 1: (f, K) — generate table on the fly
function _cached_naive_point_count_cuda_default(f::MPolyRingElem, K::FqField)
    q = Int(degree(K))
    t = generate_table(q)
    cached_naive_point_count(f, K, t)
end

# Overload 2: (f) — use base ring
function _cached_naive_point_count_cuda_default_ring(f::MPolyRingElem)
    cached_naive_point_count(f, base_ring(f))
end

# Overload 4: (f, K, ZeroTables)
function _cached_naive_point_count_cuda_many(f::MPolyRingElem, K::FqField, ts::ZeroTables)
    q = Int(degree(K))
    if q < 1 || q > MAX_Q || ts.tables[q] === nothing
        throw(ArgumentError("No table available for q=$q"))
    end
    _cached_naive_point_count_cuda(f, K, ts.tables[q])
end
