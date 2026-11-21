# ============================================================
# GPU point counting for K3 surfaces over F_{3^n}
# ============================================================

# ============================================================
# CPU-side: convert Oscar MPolyRingElem → GPU-friendly arrays
#
# Returns (coeffs, exps, n_terms) where:
#   coeffs[i]  = coefficient of the i-th monomial as UInt32
#   exps[i]    = packed exponents (ew, ex, ey, ez) as 4 bytes in UInt32
#                byte 0 (LSB) = ew, byte 1 = ex, byte 2 = ey, byte 3 = ez
# ============================================================

function poly_to_host(f::MPolyRingElem)
    p  = Int(characteristic(base_ring(f)))
    cs = coefficients(f)
    es = exponents(f)

    coeffs_v = UInt32[]
    exps_v   = UInt32[]

    for (c, e) in zip(cs, es)
        # c is an element of GF(p); lift to integer mod p
        cv = UInt32(lift(ZZ, c) % p)
        iszero(cv) && continue   # skip zero monomials

        ew, ex, ey, ez = UInt32.(e)   # e is a vector [e_w, e_x, e_y, e_z]
        packed_exp = ew | (ex << 8) | (ey << 16) | (ez << 24)

        push!(coeffs_v, cv)
        push!(exps_v, packed_exp)
    end

    n_terms = length(coeffs_v)
    return (coeffs_v, exps_v, Int32(n_terms))
end

function poly_to_gpu(f::MPolyRingElem)
    coeffs, exps, n_terms = poly_to_host(f)
    return (CuArray(coeffs), CuArray(exps), n_terms)
end

# ============================================================
# GPU kernel helpers — evaluate g(w) = f(w, x0, y0, 1)
# from the sparse representation.
# ============================================================

# Build g(w) = f(w, x0, y0, 1) as a GF3nPoly, operating on a mutable
# coefficient buffer represented as a 5-element NTuple (degree 0..4).
function _build_g(f_coeffs, f_exps, n_terms::Int32,
                   x0::GF3Elem{N, MP}, y0::GF3Elem{N, MP}) where {N, MP}
    F = GF3Elem{N, MP}
    z = zero(F)
    g0, g1, g2, g3, g4 = z, z, z, z, z

    for i in 1:n_terms
        cv  = @inbounds f_coeffs[i]
        ev  = @inbounds f_exps[i]

        ew = (ev)       & 0xff
        ex = (ev >> 8)  & 0xff
        ey = (ev >> 16) & 0xff

        cf      = F(Int(cv))
        contrib = cf * (x0 ^ Int(ex)) * (y0 ^ Int(ey))

        if     ew == 0;  g0 = g0 + contrib
        elseif ew == 1;  g1 = g1 + contrib
        elseif ew == 2;  g2 = g2 + contrib
        elseif ew == 3;  g3 = g3 + contrib
        else             g4 = g4 + contrib   # ew == 4
        end
    end

    poly_from_coeffs((g0, g1, g2, g3, g4))
end

# ============================================================
# 3D kernel: one logical thread per (x0, y0) pair.
# Grid-stride loop so we can handle any q^2 = 3^{2n} pairs.
# ============================================================

function npc_kernel_3d(counter,
                        f_coeffs, f_exps, n_terms::Int32,
                        total_pairs::Int64,
                        field_n::Int32,           # extension degree n (passed for 3D loop)
                        ::Val{FT}) where FT       # FT = GF3Elem{N, MP}
    _N = GF3_field_degree(FT)
    q  = Int64(3)^_N   # |F_{3^N}|

    tid = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x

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

        CUDA.@atomic counter[] += nroots

        i += stride
    end
    return nothing
end

# ============================================================
# 2D kernel: iterate (w0, x0) ∈ F_{3^n}², check f(w0,x0,1,0)=0
# ============================================================

function npc_kernel_2d(counter,
                        f_coeffs, f_exps, n_terms::Int32,
                        total_pairs::Int64,
                        ::Val{FT}) where FT
    _N = GF3_field_degree(FT)
    q  = Int64(3)^_N

    tid    = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x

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
            CUDA.@atomic counter[] += Int32(1)
        end

        i += stride
    end
    return nothing
end

# ============================================================
# 1D kernel: iterate w0 ∈ F_{3^n}, check f(w0,1,0,0)=0
# ============================================================

function npc_kernel_1d(counter,
                        f_coeffs, f_exps, n_terms::Int32,
                        total_elems::Int64,
                        ::Val{FT}) where FT
    tid    = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x

    i = Int64(tid)
    while i <= total_elems
        w0 = index_to_gf3elem(i - 1, FT)
        x0 = one(FT)
        y0 = zero(FT)
        z0 = zero(FT)

        val = _eval_poly(f_coeffs, f_exps, n_terms, w0, x0, y0, z0)

        if iszero(val)
            CUDA.@atomic counter[] += Int32(1)
        end

        i += stride
    end
    return nothing
end

# ============================================================
# Helpers
# ============================================================

# Evaluate the full multivariate polynomial f at (w0, x0, y0, z0)
function _eval_poly(f_coeffs, f_exps, n_terms::Int32,
                     w0::F, x0::F, y0::F, z0::F) where F <: GF3Elem
    acc = zero(F)
    for i in 1:n_terms
        cv = @inbounds f_coeffs[i]
        ev = @inbounds f_exps[i]

        ew = (ev)       & 0xff
        ex = (ev >> 8)  & 0xff
        ey = (ev >> 16) & 0xff
        ez = (ev >> 24) & 0xff

        contrib = F(Int(cv)) * (w0 ^ Int(ew)) * (x0 ^ Int(ex)) *
                               (y0 ^ Int(ey)) * (z0 ^ Int(ez))
        acc = acc + contrib
    end
    acc
end

# Map a 0-based integer index to an element of F_{3^N}
# @generated: repeated ÷3 (cheap constant divisor), GPU-safe
@generated function index_to_gf3elem(idx::Int64, ::Type{GF3Elem{N, MP}}) where {N, MP}
    stmts = Expr[]
    push!(stmts, :(rem = idx))
    for k in 1:N
        push!(stmts, :($(Symbol(:c_, k)) = UInt8(rem % Int64(3))))
        if k < N
            push!(stmts, :(rem = rem ÷ Int64(3)))
        end
    end
    result_syms = [Symbol(:c_, k) for k in 1:N]
    push!(stmts, :(return GF3Elem{$N, $MP}(($(result_syms...),))))
    Expr(:block, stmts...)
end

# Extract extension degree N from a GF3Elem type
@inline GF3_field_degree(::Type{GF3Elem{N, MP}}) where {N, MP} = N

# ============================================================
# Host function
# ============================================================

function _gpu_naive_point_count_cuda(f::MPolyRingElem, K::FqField)
    p = Int(characteristic(K))
    @assert p == 3 "Only characteristic 3 is currently supported"

    n  = Int(degree(K))       # extension degree
    mp = get_minpoly(n)       # NTuple{n, UInt8}
    FT = GF3Elem{n, mp}
    FTV = Val(FT)

    f_coeffs, f_exps, n_terms = poly_to_gpu(f)
    counter = CUDA.zeros(Int64, 1)

    q       = Int64(3)^n
    threads = 256
    max_blocks = Int32(65535)

    # 0D: check (1, 0, 0, 0)
    f_coeffs_cpu = Array(f_coeffs)
    f_exps_cpu   = Array(f_exps)
    val_0d   = _eval_poly_cpu(f_coeffs_cpu, f_exps_cpu, n_terms, one(FT), zero(FT), zero(FT), zero(FT))
    count_0d = iszero(val_0d) ? 1 : 0

    # 1D: iterate w0 ∈ F_{3^n}, check f(w0, 1, 0, 0)
    total_1d  = q
    blocks_1d = Int32(min(cld(total_1d, threads), max_blocks))
    @cuda threads=threads blocks=blocks_1d npc_kernel_1d(
        counter, f_coeffs, f_exps, n_terms, total_1d, FTV)

    # 2D: iterate (w0, x0) ∈ F_{3^n}², check f(w0, x0, 1, 0)
    total_2d  = q^2
    blocks_2d = Int32(min(cld(total_2d, threads), max_blocks))
    @cuda threads=threads blocks=blocks_2d npc_kernel_2d(
        counter, f_coeffs, f_exps, n_terms, total_2d, FTV)

    # 3D: iterate (x0, y0) ∈ F_{3^n}², compute roots of g(w) = f(w, x0, y0, 1)
    total_3d  = q^2
    blocks_3d = Int32(min(cld(total_3d, threads), max_blocks))
    @cuda threads=threads blocks=blocks_3d npc_kernel_3d(
        counter, f_coeffs, f_exps, n_terms, total_3d, Int32(n), FTV)

    CUDA.synchronize()

    total = Base.checked_add(Int64(Array(counter)[1]), Int64(count_0d))
    return total
end

function _gpu_naive_point_count_cuda_default_ring(f::MPolyRingElem)
    gpu_naive_point_count(f, base_ring(f))
end

# CPU version of _eval_poly for the 0D check (avoids GPU roundtrip)
function _eval_poly_cpu(f_coeffs, f_exps, n_terms::Int32,
                         w0::F, x0::F, y0::F, z0::F) where F <: GF3Elem
    acc = zero(F)
    for i in 1:n_terms
        cv = f_coeffs[i]
        ev = f_exps[i]

        ew = (ev)       & 0xff
        ex = (ev >> 8)  & 0xff
        ey = (ev >> 16) & 0xff
        ez = (ev >> 24) & 0xff

        contrib = F(Int(cv)) * (w0 ^ Int(ew)) * (x0 ^ Int(ex)) *
                               (y0 ^ Int(ey)) * (z0 ^ Int(ez))
        acc = acc + contrib
    end
    acc
end
