using Oscar

function rootcount(F, coeffs)
    cnt = 0
    for x in F
        s = zero(F); p = one(F)
        for c in coeffs; s += c*p; p *= x; end
        iszero(s) && (cnt += 1)
    end
    cnt
end

tr3(F,x) = (n=degree(F); s=zero(F); t=x; for _ in 1:n; s+=t; t=t^3; end; iszero(s) ? 0 : (isone(s) ? 1 : 2))
cbrt3(F,x) = x^(3^(degree(F)-1))   # unique cube root in char 3

function run(n)
    F,a = finite_field(3,n,"a")
    elts = collect(F); nz = [x for x in elts if !iszero(x)]
    println("=== F_3^$n ===")

    # (1) quartic q!=0 normalization mu=q^(1/3): (p',r') determines rootcount?
    seen = Dict{Tuple{typeof(a),typeof(a)},Set{Int}}(); collide=false
    for p in elts, qq in nz, r in elts
        rc = rootcount(F, [r, qq, p, zero(F), one(F)])
        mu = cbrt3(F, qq); im = inv(mu)
        pp = p*im^2; rr = r*im^4          # scaled form: u^4 + pp u^2 + 1 u + rr
        key = (pp, rr)
        st = get!(seen,key,Set{Int}()); push!(st,rc)
        length(st)>1 && (collide=true)
    end
    println("  quartic q!=0: (p',r') after mu=q^(1/3) determines rootcount: ", collide ? "FAIL" : "OK")

    # (1b) p=0 slice -> 1D: u^4+qu+r, q!=0 -> r' alone determines rootcount?
    seen1 = Dict{typeof(a),Set{Int}}(); coll1=false
    for qq in nz, r in elts
        rc = rootcount(F, [r, qq, zero(F), zero(F), one(F)])
        mu = cbrt3(F,qq); rr = r*inv(mu)^4
        st = get!(seen1, rr, Set{Int}()); push!(st,rc)
        length(st)>1 && (coll1=true)
    end
    println("  quartic p=0,q!=0: r' alone (1D) determines rootcount: ", coll1 ? "FAIL" : "OK")

    # (2a) a!=0 cubic: 3 roots <=> -t square AND Tr(sqrt(-t))=0,  t = k/a^3
    ok=true
    for _ in 1:400
        aa=rand(nz); b=rand(elts); c=rand(elts)
        rc = rootcount(F, [c,b,aa,one(F)])
        k=(b*inv(aa))^3 + 2*b^2*inv(aa) + c; t=k*inv(aa)^3
        if iszero(t)
            pred = rootcount(F,[t,zero(F),one(F),one(F)])  # edge t=0, skip prediction test
        else
            mt = -t
            if !is_square(mt); pred=1
            else
                s=sqrt(mt); pred = (tr3(F,s)==0) ? 3 : 0   # sqrt(-t)
            end
            rc != pred && (ok=false)
        end
    end
    println("  a!=0 cubic: -t square & Tr(sqrt(-t))=0 -> 3 roots: ", ok ? "OK" : "FAIL")

    # (2b) shared trace-bit reformulation, depressed a=0: w^3+bw+c, -b=s^2!=0:
    #      3 roots <=> Tr(c/(b*s))=0 with s=sqrt(-b). (Zech: log = logc-logb-log b /2 ... )
    okz=true
    for b in nz, c in elts
        rc = rootcount(F,[c,b,zero(F),one(F)])
        mb=-b
        if !is_square(mb); pred=1
        else
            s=sqrt(mb); pred=(tr3(F, c*inv(b*s))==0) ? 3 : 0
        end
        rc!=pred && (okz=false)
    end
    println("  a=0 cubic: Tr(c/(b*sqrt(-b)))=0 -> 3 roots: ", okz ? "OK" : "FAIL")
    println()
end

for n in 2:4; run(n); end
println("DONE")
