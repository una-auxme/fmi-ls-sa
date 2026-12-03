# Correctness of the LS-SA reference FMU (run before the benchmarks): analytic partial derivatives vs. central
# finite differences of the actual FMU functions (incl. real state and time events), transpose consistency of
# fmi3GetDirectionalDerivative / fmi3GetAdjointDerivative, and spec strictness. Exits with 1 on failure.

include("common.jl")

const FD = 1e-6
const RESULTS = Tuple{Int,String,Bool,Float64}[]

# elementwise = true: every entry on its own (|a - b| <= atol + rtol * max(|a|, |b|)), instead of the norm of the
# whole difference (which accumulates rounding differences over many entries, e.g. of dense coupling)
function check(N, name, A, B; rtol=1e-6, atol=1e-7, elementwise=false)
    err = maximum(abs.(A .- B); init=0.0)
    ok = size(A) == size(B) && (elementwise ? all(abs.(A .- B) .<= atol .+ rtol .* max.(abs.(A), abs.(B))) :
                                isapprox(A, B; rtol=rtol, atol=atol))
    push!(RESULTS, (N, name, ok, err))
    println(@sprintf("  %-4s %-64s max|Δ| = %.2e", ok ? "ok" : "FAIL", name, err))
    return ok
end

onehot(n, j) = (e = zeros(n); e[j] = 1.0; e)

function test(N)
    println("\nN = $N", COUPLED ? ", coupled: K = $(coupling_K(N))" : "")
    bb = BouncingBalls(N)
    md = bb.fmu.modelDescription
    n = 2N
    rng = Xoshiro(1234)
    G = (time=bb.time_vr, gf=vrs(md, ["ground_flexibility"])[1], P=vrs(md, ["base_event_period"])[1], Tn=bb.Tn_vr)
    drag_vr = vrs(md, ["drag_coefficient$i" for i in 1:N])

    # all Float64 variables (globals 0..5 and per ball everything except the Int32 bounce counter)
    all_vr = vcat(UInt32[0, 1, 2, 3, 4, 5], sort(vcat(bb.x_vr, bb.der_vr, bb.z_vr, bb.pre_vr, bb.e_vr, bb.k_vr,
        drag_vr, vrs(md, ["error_h_start$i" for i in 1:N]), bb.c_vr)))
    # (11N+6)^2 Jacobian entries: random subset for large N
    jac_vr = N <= 300 ? all_vr : vcat(all_vr[1:6], sort(all_vr[6 .+ randperm(rng, length(all_vr) - 6)[1:600]]))

    jvp(u, k, s) = (o = zeros(length(u)); jvp!(bb, o, u, k, s); o)
    vjp(u, k, s) = (o = zeros(length(k)); vjp!(bb, o, u, k, s); o)
    jac(u, k) = reduce(hcat, [jvp(u, k, onehot(length(k), j)) for j in eachindex(k)])
    jacT(u, k) = reduce(vcat, [vjp(u, k, onehot(length(u), i))' for i in eachindex(u)])
    getf(vr) = (o = zeros(length(vr)); getf!(bb, o, vr); o)
    getx() = (o = zeros(n); getx!(bb, o); o)
    getdx() = (o = zeros(n); getdx!(bb, o); o)
    getz() = (o = zeros(N); getz!(bb, o); o)

    S = Ref{FMICore.fmi3FMUState}(C_NULL)
    # central differences of f() w.r.t. perturb!(δ), each evaluation starting from the snapshot S
    fd(f, perturb!) = (restore!(bb, S); perturb!(FD); fp = f(); restore!(bb, S); perturb!(-FD); fm = f(); restore!(bb, S); (fp .- fm) ./ (2FD))
    event(f) = () -> (to_event!(bb); update!(bb); f())
    pert = Ref(0.0)
    with_param(vr, p0, f) = () -> (to_event!(bb); setf!(bb, [vr], [p0 + pert[]]); update!(bb); f())

    # ---- [A] Continuous-Time Mode --------------------------------------------------------------
    to_event!(bb)
    setf!(bb, bb.e_vr, 0.5 .+ 0.5 .* rand(rng, N))
    setf!(bb, bb.k_vr, randn(rng, N))
    setf!(bb, drag_vr, 0.05 .+ 0.2 .* rand(rng, N))
    setf!(bb, [G.gf], [0.15])
    COUPLED && setf!(bb, bb.c_vr, 0.5 .+ rand(rng, N))
    update!(bb)
    to_ct!(bb)
    settime!(bb, 0.3)
    x0 = gen_air!(rng, zeros(n))
    setx!(bb, x0)
    snapshot!(bb, S)

    check(N, "JVP Jacobian == (VJP Jacobian)ᵀ (Continuous-Time Mode)", jac(jac_vr, jac_vr), jacT(jac_vr, jac_vr); rtol=1e-14, atol=1e-14, elementwise=true)
    check(N, "dxdot/dx vs FD", jac(bb.der_vr, bb.x_vr), reduce(hcat, [fd(getdx, δ -> setx!(bb, x0 .+ δ .* onehot(n, j))) for j in 1:n]))
    check(N, "dz/dx vs FD", jac(bb.z_vr, bb.x_vr), reduce(hcat, [fd(getz, δ -> setx!(bb, x0 .+ δ .* onehot(n, j))) for j in 1:n]))
    check(N, "dxdot/dt vs FD", jac(bb.der_vr, [G.time]), reshape(fd(getdx, δ -> settime!(bb, 0.3 + δ)), :, 1))
    p_vr = vcat(bb.e_vr, bb.k_vr, drag_vr, [G.gf], bb.c_vr)
    p0 = getf(p_vr)
    fdp(f) = reduce(hcat, [fd(() -> (to_event!(bb); setf!(bb, p_vr[j:j], [p0[j] + pert[]]); update!(bb); to_ct!(bb); f()),
        δ -> (pert[] = δ)) for j in eachindex(p_vr)])
    check(N, "dxdot/dp (e, k, drag, ground_flexibility) vs FD", jac(bb.der_vr, p_vr), fdp(getdx))
    check(N, "dz/dp (e, k, drag, ground_flexibility) vs FD", jac(bb.z_vr, p_vr), fdp(getz))
    check(N, "dx/dp == 0 in Continuous-Time Mode", jac(bb.x_vr, p_vr), zeros(n, length(p_vr)); atol=0)
    check(N, "dT/d(x, pre(x)) == 0 (no time event in last event iteration)", jac([G.Tn], vcat(bb.x_vr, bb.pre_vr)), zeros(1, 2n); atol=0)

    # declared `dependencies` of the ModelStructure (as parsed by FMIImport) == nonzero pattern of the analytic
    # Jacobian w.r.t. the FMI 3.0 knowns (states, parameters, independent variable). At this random point every
    # declared partial derivative is nonzero, so the declaration must be exact: a missing dependency would make
    # finite differences with coloring wrong, a superfluous one only slower.
    ms = md.modelStructure
    deps = vcat(ms.outputs, ms.continuousStateDerivatives, ms.eventIndicators)
    check(N, "all ModelStructure unknowns declare dependencies", [all(d -> !isnothing(d.dependencies), deps)], [true]; atol=0)
    unk_vr = UInt32[d.index for d in deps]
    glob_vr = UInt32[G.time, vrs(md, ["g"])[1], G.gf]
    ball_vr = vcat(bb.x_vr, bb.e_vr, bb.k_vr, drag_vr, bb.c_vr)
    known_vr = vcat(glob_vr, N <= 100 ? ball_vr : ball_vr[sort(randperm(rng, length(ball_vr))[1:300])])
    declared = [k in something(d.dependencies, UInt[]) for d in deps, k in known_vr]
    check(N, "declared dependencies == nonzero pattern of the Jacobian", Float64.(jac(unk_vr, known_vr) .!= 0), Float64.(declared); atol=0)

    # ---- [B] event map at a state event (incl. clamping) -----------------------------------------
    restore!(bb, S)
    xm = zeros(n)
    for i in 1:N
        if isodd(i)
            xm[2i-1] = -0.1; xm[2i] = -1.0 - 2rand(rng)   # below ground, falling -> bounce
        else
            xm[2i-1] = 0.5 + rand(rng); xm[2i] = randn(rng)
        end
    end
    N >= 3 && (xm[6] = -0.05)                              # ball 3: |v+| < v_min -> clamped to 0
    setx!(bb, xm)
    snapshot!(bb, S)
    J_fd = reduce(hcat, [fd(event(getx), δ -> setx!(bb, xm .+ δ .* onehot(n, j))) for j in 1:n])
    ep_vr = vcat(bb.e_vr, [G.gf])
    ep0 = getf(ep_vr)
    J_fd_p = reduce(hcat, [fd(with_param(ep_vr[j], ep0[j], getx), δ -> (pert[] = δ)) for j in eachindex(ep_vr)])
    to_event!(bb)
    update!(bb)
    check(N, "pre(x) == x- after the event iteration", getf(bb.pre_vr), xm; atol=0)
    check(N, "dx+/dpre(x) vs FD (handle state event)", jac(bb.x_vr, bb.pre_vr), J_fd)
    check(N, "dx+/d(e, ground_flexibility) in Event Mode vs FD", jac(bb.x_vr, ep_vr), J_fd_p)
    check(N, "JVP Jacobian == (VJP Jacobian)ᵀ (Event Mode)", jac(jac_vr, jac_vr), jacT(jac_vr, jac_vr); rtol=1e-14, atol=1e-14, elementwise=true)
    to_ct!(bb)

    # ---- [C] time event: state dependent next event time, kick + bounce --------------------------
    restore!(bb, S)
    T0 = next_event_time(bb)
    settime!(bb, T0)
    xc = gen_air!(rng, zeros(n))
    xc[1] = -0.1; xc[2] = -5.0                               # ball 1: kick (+2), still falling -> bounce
    setx!(bb, xc)
    snapshot!(bb, S)
    T_fd = reduce(hcat, [fd(event(() -> [next_event_time(bb)]), δ -> setx!(bb, xc .+ δ .* onehot(n, j))) for j in 1:n])
    Jx_fd = reduce(hcat, [fd(event(getx), δ -> setx!(bb, xc .+ δ .* onehot(n, j))) for j in 1:n])
    P0 = getf([G.P])[1]
    TP_fd = fd(with_param(G.P, P0, () -> [next_event_time(bb)]), δ -> (pert[] = δ))
    restore!(bb, S); settime!(bb, T0 + FD); to_event!(bb); update!(bb); T_plus = next_event_time(bb); to_ct!(bb)
    restore!(bb, S); to_event!(bb); update!(bb); T1 = next_event_time(bb)
    check(N, "time event handled (next event time advanced)", [T1 > T0], [true]; atol=0)
    check(N, "dT/dpre(x) vs FD (handle time event)", jac([G.Tn], bb.pre_vr), T_fd)
    check(N, "dT/dbase_event_period vs FD", jac([G.Tn], [G.P]), reshape(TP_fd, 1, 1))
    check(N, "dT/dt vs forward FD", jac([G.Tn], [G.time]), reshape([(T_plus - T1) / FD], 1, 1); rtol=1e-5)
    check(N, "dx+/dpre(x) at time event (kick + bounce) vs FD", jac(bb.x_vr, bb.pre_vr), Jx_fd)
    check(N, "VJP of dT/dpre(x) == JVP row", vjp([G.Tn], bb.pre_vr, [1.0])', jac([G.Tn], bb.pre_vr); rtol=0, atol=1e-15)

    # ---- [E] fast paths (block structured lists, cached plans) == generic path (permuted lists) ----
    g_vr = vrs(md, ["g"])[1]
    pairs = [(bb.z_vr, bb.x_vr), (bb.der_vr, bb.x_vr), (bb.der_vr, bb.e_vr), (bb.x_vr, bb.pre_vr), (bb.x_vr, bb.e_vr),
        (bb.z_vr, bb.e_vr), (bb.der_vr, bb.k_vr), ([G.Tn], bb.pre_vr), (bb.der_vr, [G.time]), (bb.z_vr, [G.gf]),
        (bb.x_vr, [G.gf]), (bb.der_vr, [g_vr]), (bb.x_vr[1:2:end], bb.x_vr), (bb.z_vr[2:end], bb.x_vr[3:end]),
        (bb.x_vr[1:end-2], bb.pre_vr[3:end]), (bb.pre_vr, [G.Tn]), (bb.x_vr, vcat(bb.e_vr, bb.e_vr))]
    if COUPLED  # coupling terms: der(v) w.r.t. stiffness / states of the neighbors, partial ball ranges
        append!(pairs, [(bb.der_vr, bb.c_vr), (bb.der_vr[3:end], bb.c_vr[1:end-1]), (bb.der_vr[1:end-2], bb.x_vr[3:end]),
            # small blocks in the middle: neighbors outside the block reach beyond its end
            (bb.der_vr[3:min(end, 5)], bb.c_vr[2:min(end, 4)]), (bb.der_vr[2:min(end, 4)], bb.x_vr[5:min(end, 12)])])
    end
    function fast_vs_generic()
        dev = 0.0
        for (U, K) in pairs, _ in 1:2   # > PLAN_CACHE_SIZE patterns: plans get evicted and re-created
            (isempty(U) || isempty(K)) && continue
            pu, pk = randperm(rng, length(U)), randperm(rng, length(K))
            v, w = randn(rng, length(K)), randn(rng, length(U))
            a = jvp(U, K, v)
            b = jvp(U[pu], K[pk], v[pk])[invperm(pu)]
            c = vjp(U, K, w)
            d = vjp(U[pu], K[pk], w[pu])[invperm(pk)]
            dev = max(dev, maximum(abs.(a .- b)) / max(1.0, maximum(abs.(a))), maximum(abs.(c .- d)) / max(1.0, maximum(abs.(c))))
        end
        return dev
    end
    check(N, "fast paths == generic path (Event Mode, after time event)", [fast_vs_generic()], [0.0]; rtol=0, atol=1e-12)
    to_ct!(bb)
    check(N, "fast paths == generic path (Continuous-Time Mode)", [fast_vs_generic()], [0.0]; rtol=0, atol=1e-12)

    # ---- [D] spec strictness: these calls must fail ----------------------------------------------
    bb.fmu.executionConfig.assertOnError = false
    st = with_logger(SimpleLogger(stderr, Logging.Error + 1)) do
        setf!(bb, bb.e_vr[1:1], [0.8])
    end
    check(N, "fmi3SetFloat64(tunable e) in Continuous-Time Mode is rejected", [st == fmi3StatusError], [true]; atol=0)
    st = with_logger(SimpleLogger(stderr, Logging.Error + 1)) do
        jvp!(bb, zeros(1), bb.z_vr[1:1], bb.bounce_vr[1:1], [1.0])
    end
    check(N, "derivative w.r.t. Int32 bounce_count is rejected", [st == fmi3StatusError], [true]; atol=0)

    free!(bb, S)
    close(bb)
end

foreach(test, BALL_COUNTS)
nfail = count(r -> !r[3], RESULTS)
println("\n", nfail == 0 ? "ALL $(length(RESULTS)) CHECKS PASSED" : "$(nfail) OF $(length(RESULTS)) CHECKS FAILED")
exit(nfail == 0 ? 0 : 1)
