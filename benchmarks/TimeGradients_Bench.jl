# =================================================================================================================
# 3) Time gradients (paper Sec. 4.3)
#
# Sensitivity: J = dxdot/dt, the state derivatives xdot (2N) w.r.t. the independent variable time (1 known).
# der(v_i) = g + k_i*t - drag*(1-e)*v*|v| depends explicitly on time through k_i; the k_i are set to random values
# (tunable parameters, set once in Event Mode), otherwise the gradient would be zero.
#
# Situation: Continuous-Time Mode, the solver has just set (x, t) and evaluated xdot(x, t), which is known and
# therefore not part of the timing.
#
# Best option per FMU capability level:
#   any FMU without LS-SA: FMI 3.0 does not provide derivatives w.r.t. the independent variable, also not with the
#       optional directional / adjoint derivatives. So: a forward finite difference via fmi3SetTime(t + h) and
#       re-evaluation (no snapshot needed: nothing in the FMU changes when the time is set in Continuous-Time Mode).
#       Declared dependencies do not help either: there is only one known (the time), i.e. a single column.
#   LS-SA: derivatives w.r.t. `time` are required -> one directional / adjoint derivative call.
#
# Products: with a single known, all products (scalar d der(v1)/dt, JVP (dxdot/dt) s, VJP w' (dxdot/dt)) need
# exactly one finite-difference perturbation: the cheapest scheme and the full Jacobian coincide.
# =================================================================================================================

include("common.jl")

const NAME = "3_benchmark_time_gradients"
exps = Dict(
    :scalar => Experiment("$(NAME)_scalar", "Time gradient: single entry d der(v1)/dt"),
    :JVP => Experiment("$(NAME)_JVP", "Time gradient: JVP (dxdot/dt) s"),
    :VJP => Experiment("$(NAME)_VJP", "Time gradient: VJP w' (dxdot/dt)"),
)

const T0 = 0.3   # time of the evaluation (before the first time event of the FMU)

function bench(N)
    bb = BouncingBalls(N)
    n = 2N

    # random d(g)/dt per ball: tunable parameters can only be changed in Event Mode
    to_event!(bb)
    setf!(bb, bb.k_vr, randn(Xoshiro(3), N))
    update!(bb)
    to_ct!(bb)

    x = zeros(n)
    dx0 = zeros(n)      # nominal xdot
    dxp = zeros(n)      # xdot at the perturbed time
    s = [0.7]           # JVP seed (one known: a scalar)
    w = randn(Xoshiro(2), n)
    out_jvp = zeros(n)
    out_vjp = zeros(1)
    t_vr = [bb.time_vr]
    dv1 = bb.der_vr[2:2]  # der(v1)
    seed1 = [1.0]
    out1 = zeros(1)
    gen!(rng) = gen_air!(rng, x)

    # untimed: the solver has set (x, t) and, for finite differences, the nominal xdot is known
    prep_lssa() = (ensure_ct!(bb); settime!(bb, T0); setx!(bb, x); nothing)
    prep_fd() = (ensure_ct!(bb); settime!(bb, T0); setx!(bb, x); getdx!(bb, dx0); nothing)

    # ---- scalar d der(v1)/dt -----------------------------------------------------------------------------------
    measure!(exps[:scalar], N, [
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (jvp!(bb, out1, dv1, t_vr, seed1); out1[1])),
            # FD: perturb the time, read only der(v1) via fmi3GetFloat64 (O(1))
            Method(:fd, ALL_WITHOUT_LSSA, "finite differences", prep_fd, () -> begin
                h = fdstep(T0)
                settime!(bb, T0 + h)
                getf!(bb, out1, dv1)
                (out1[1] - dx0[2]) / h
            end),
        ], gen!)

    # ---- JVP (dxdot/dt) s --------------------------------------------------------------------------------------
    measure!(exps[:JVP], N, [
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (jvp!(bb, out_jvp, bb.der_vr, t_vr, s); out_jvp)),
            Method(:fd, ALL_WITHOUT_LSSA, "finite differences", prep_fd, () -> begin
                h = fdstep(T0) / abs(s[1])
                settime!(bb, T0 + h * s[1])
                getdx!(bb, dxp)
                @. out_jvp = (dxp - dx0) / h
            end),
        ], gen!)

    # ---- VJP w' (dxdot/dt) -------------------------------------------------------------------------------------
    measure!(exps[:VJP], N, [
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (vjp!(bb, out_vjp, bb.der_vr, t_vr, w); out_vjp)),
            # FD: the full Jacobian is a single column here
            Method(:fd, ALL_WITHOUT_LSSA, "finite differences", prep_fd, () -> begin
                h = fdstep(T0)
                settime!(bb, T0 + h)
                getdx!(bb, dxp)
                @. dxp = (dxp - dx0) / h
                out_vjp[1] = dot(w, dxp)
                out_vjp
            end),
        ], gen!)

    close(bb)
end

foreach(bench, BALL_COUNTS)
finish(exps)
