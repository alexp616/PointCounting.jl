# Verification of candidate changes-of-variable for root counting over F_{3^n}.
using Oscar

# distinct roots in F of univariate poly given by coeff vector (low->high)
function rootcount(F, coeffs)
    cnt = 0
    for x in F
        s = zero(F)
        p = one(F)
        for c in coeffs
            s += c * p
            p *= x
        end
        if iszero(s); cnt += 1; end
    end
    cnt
end

# absolute trace to F_3 (as integer 0,1,2), computed as sum of Frobenius conjugates
function tr3(F, x)
    n = degree(F)
    s = zero(F)
    t = x
    for _ in 1:n
        s += t
        t = t^3
    end
    iszero(s) ? 0 : (isone(s) ? 1 : 2)
end

function run_checks(n)
    F, a = finite_field(3, n, "a")
    elts = collect(F)
    nz = [x for x in elts if !iszero(x)]
    println("=== F_3^$n  (q=$(3^n)) ===")

    # ---- Claim A: disc(v^3+v^2+t) = -t ; and reciprocal v=1/u reduction
    okA = true; okRec = true
    for t in nz
        rc_v = rootcount(F, [t, zero(F), one(F), one(F)])          # v^3+v^2+t
        # reciprocal depressed cubic u^3 + (1/t)u + (1/t)
        it = inv(t)
        rc_u = rootcount(F, [it, it, zero(F), one(F)])
        if rc_v != rc_u; okRec = false; end
    end
    println("  reciprocal v=1/u  (v^3+v^2+t  <-> u^3+u/t+1/t): ", okRec ? "OK" : "FAIL")

    # ---- Claim B: depressed cubic via additive poly + Artin-Schreier trace
    #   w^3+bw+c with -b = s^2 nonzero square: 3 roots iff Tr(-c/s^3)=0 else 0
    okB = true
    for b in elts, c in elts
        rc = rootcount(F, [c, b, zero(F), one(F)])  # w^3+bw+c
        # predicted
        if iszero(b)
            pred = 1
        else
            mb = -b
            if !is_square(mb)
                pred = 1
            else
                s = sqrt(mb)
                val = -c * inv(s^3)
                pred = (tr3(F, val) == 0) ? 3 : 0
            end
        end
        # only compare separable (c not making repeated root). repeated root when disc=0.
        # disc(w^3+bw+c) in char3 = -b^3 (=> =0 iff b=0). b=0 handled (w^3=-c =>1 root, matches).
        if rc != pred
            okB = false
            if n <= 2
                println("    B mismatch b=$b c=$c rc=$rc pred=$pred")
            end
        end
    end
    println("  cubic Artin-Schreier trace criterion: ", okB ? "OK" : "FAIL")

    # ---- Claim C: Case1 a!=0 reduces to v^3+v^2+t, t=k/a^3, k=(b/a)^3+2b^2/a+c
    okC = true
    for _ in 1:200
        a = rand(nz); b = rand(elts); c = rand(elts)
        rc_orig = rootcount(F, [c, b, a, one(F)])
        k = (b*inv(a))^3 + 2*b^2*inv(a) + c
        t = k*inv(a)^3
        rc_norm = rootcount(F, [t, zero(F), one(F), one(F)])
        if rc_orig != rc_norm; okC = false; end
    end
    println("  Case1 -> v^3+v^2+t reduction: ", okC ? "OK" : "FAIL")

    # ---- Claim D: quartic depression w=y-a kills cubic term (char3, 4=1)
    #   and preserves root count
    okD = true; okCubicGone = true
    Fx, x = polynomial_ring(F, "x")
    for _ in 1:100
        a=rand(elts); b=rand(elts); c=rand(elts); d=rand(elts)
        q1 = x^4 + a*x^3 + b*x^2 + c*x + d
        q2 = q1(x - a)   # substitute w = y - a
        if !iszero(coeff(q2, 3)); okCubicGone = false; end
        # root counts
        rc1 = count(r->iszero(q1(r)), elts)
        rc2 = count(r->iszero(q2(r)), elts)
        if rc1 != rc2; okD = false; end
    end
    println("  quartic depress w=y-a kills cubic term: ", okCubicGone ? "OK" : "FAIL")
    println("  quartic depression preserves rootcount: ", okD ? "OK" : "FAIL")

    # ---- Claim E: quartic scaling invariants determine rootcount
    #   depressed u^4+p u^2+q u+r ; p!=0 -> (q^2/p^3, r/p^2) invariant under u->mu u
    #   verify: rootcount is constant on scaling orbit (i.e. invariants well-defined)
    okE = true
    for _ in 1:300
        p=rand(elts); qq=rand(nz); r=rand(elts)
        if iszero(p); continue; end
        rc0 = rootcount(F, [r, qq, p, zero(F), one(F)])
        mu = rand(nz)
        # scaled: t^4 + (p/mu^2)t^2 + (q/mu^3)t + r/mu^4
        rc1 = rootcount(F, [r*inv(mu^4), qq*inv(mu^3), p*inv(mu^2), zero(F), one(F)])
        if rc0 != rc1; okE = false; end
    end
    println("  quartic scaling preserves rootcount (invariant table valid): ", okE ? "OK" : "FAIL")

    # ---- Claim F: do invariants (q^2/p^3, r/p^2) FULLY separate root counts?
    #   map invariant-pair -> set of observed rootcounts; flag any collision
    seen = Dict{Tuple{typeof(a),typeof(a)},Set{Int}}()
    collide = false
    for p in nz, qq in elts, r in elts
        rc = rootcount(F, [r, qq, p, zero(F), one(F)])
        key = (qq^2 * inv(p^3), r * inv(p^2))
        st = get!(seen, key, Set{Int}())
        push!(st, rc)
        if length(st) > 1; collide = true; end
    end
    println("  invariants (q^2/p^3, r/p^2) determine rootcount (no collision): ",
            collide ? "FAIL" : "OK")
    println()
end

for n in 2:4
    run_checks(n)
end
println("DONE")
