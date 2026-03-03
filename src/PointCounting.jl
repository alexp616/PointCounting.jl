module PointCounting

using Oscar

struct cuPoly
    coeffs::CuVector
    exps::CuVector{UInt64}
    bits::Int
end

function eval(poly::cuPoly, point::NTuple{4, Any})
    
end

function naive_point_count(f::MPolyRingElem)
    R = parent(f)
    k = base_ring(R)
    q = try
        Int(order(k))
    catch
        error("naive point counting only implemented for finite fields")
    end

    elems = collect(k)
    nvars = length(gens(R))

    rationalpoints = Tuple[]
    zero_k = zero(k)
    for xs in Iterators.product(ntuple(_ -> elems, nvars)...)
        if evaluate(f, collect(xs)) == zero_k
            push!(rationalpoints, xs)
        end
    end

    n_aff_points = length(rationalpoints)
    n_proj_points = divexact(n_aff_points - 1, q - 1)

    (rationalpoints, n_proj_points)
end

function naive_point_count(f::MPolyRingElem)
    return naive_point_count(f, base_ring())
end

"""
Counts points of the hypersurface defined by `f` over a finite field extension `K`.

Returns `(affine_points, projective_points)` where `affine_points` are tuples in `K`.
"""
function naive_point_count(f::MPolyRingElem, K::FqField)
    R = parent(f)
    nvars = length(gens(R))

    # Base-change f to a polynomial over K so evaluation accepts K-elements
    SK, varsK = polynomial_ring(K, nvars)
    phi = hom(R, SK, varsK)
    fK = phi(f)
    
    display(fK)

    q = Int(order(K))
    elems = collect(K)

    rationalpoints = Tuple[]
    zero_K = zero(K)
    for xs in Iterators.product(ntuple(_ -> elems, nvars)...)
        if evaluate(fK, collect(xs)) == zero_K
            push!(rationalpoints, xs)
        end
    end

    n_aff_points = length(rationalpoints)
    n_proj_points = divexact(n_aff_points - 1, q - 1)

    (rationalpoints, n_proj_points)
end

end