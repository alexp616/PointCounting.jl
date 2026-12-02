"""
    oscar_naive_point_count(f, K::FqField)
    oscar_naive_point_count(f)

Return the number of projective points of the homogeneous hypersurface `f`
over `K`, which defaults to `base_ring(f)`. This CPU reference enumerates
affine tuples over `K` and converts the number of nonzero solutions to a
projective count. Use it for small fields. The base change to `K` must exist,
and the origin must be a zero of `f`.
"""
function oscar_naive_point_count(f::MPolyRingElem, K::FqField)
    R = parent(f)
    nvars = length(gens(R))

    # Base-change f to a polynomial over K so evaluation accepts K-elements
    SK, varsK = polynomial_ring(K, nvars)
    phi = hom(R, SK, varsK)
    fK = phi(f)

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

    n_proj_points
end

function oscar_naive_point_count(f::MPolyRingElem)
    return oscar_naive_point_count(f, base_ring(f))
end
