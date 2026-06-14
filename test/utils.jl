using Combinatorics

function allmonomialcombos(vars, deg)
  repeated_vars = repeat(vars, deg)
  multiset_combinations(repeated_vars, deg)
end

function random_k3(p)
    nVars = 4
    _, vars = polynomial_ring(GF(p), nVars)
    
    var_combos = collect(allmonomialcombos(vars,4))
    nMons = length(var_combos)

    coefs = rand(0:p - 1,nMons)

    res = zero(vars[1])
    for i in 1:nMons
        res = res + coefs[i] * prod(var_combos[i])
    end

    res
end

# Random K3 surface with w^4 coefficient = 0
function random_k3_no_w4(p)
    nVars = 4
    _, vars = polynomial_ring(GF(p), nVars)

    var_combos = collect(allmonomialcombos(vars, 4))
    nMons = length(var_combos)

    coefs = rand(0:p - 1, nMons)

    res = zero(vars[1])
    for i in 1:nMons
        mon = prod(var_combos[i])
        # Skip the w^4 monomial (vars[1]^4)
        if mon == vars[1]^4
            continue
        end
        res = res + coefs[i] * mon
    end

    res
end

# Random K3 surface with a guaranteed-nonzero w^4 coefficient, so the
# degree-4 (Frobenius+GCD) path is exercised.
function random_k3_with_w4(p)
    _, vars = polynomial_ring(GF(p), 4)
    w = vars[1]
    f = random_k3(p)
    if iszero(coeff(f, [4, 0, 0, 0]))
        f = f + w^4
    end
    f
end