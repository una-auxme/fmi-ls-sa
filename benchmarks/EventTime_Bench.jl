# =================================================================================================================
# 4) Event time (paper Sec. 4.4)
#
# Sensitivity: J = dT/dx-, the time of the next time event T w.r.t. the states right before the current time event
# (with LS-SA: w.r.t. pre(x)). At a time event all balls are kicked and the FMU schedules the next time event
# depending on the state: T = t + base_event_period * (1 + 0.1 * mean(pre(h))).
#
# Situation: the simulation starts from a random initial state x0 (all balls high enough in the air) with
# base_event_period = 0.2 (set during initialization), integrates with explicit Euler and reaches the first time
# event before any ball touches the ground. The FMU is in Continuous-Time Mode at t = T0, x = x-. This simulation and
# the nominal event handling are done by every method in the same way and are not timed.
#
# Best option per FMU capability level:
#   get/set FMU state (with or without derivatives): snapshot x- (fmi3GetFMUState); per perturbation restore it,
#       perturb x-, handle the time event (fmi3EnterEventMode + fmi3UpdateDiscreteStates, which returns the next
#       event time) and record T; finally restore the snapshot. The workaround of the paper.
#   no get/set FMU state (with or without derivatives): handling the event changes the FMU (kick, next event time,
#       pre values), so every further perturbation and the final restore need a replay of the simulation:
#       fmi3Reset, re-initialization with x0, simulate to x- again. Plain FMI 3.0 derivatives do not help: the next
#       event time is not a variable, and x- is not addressable after the event. For the same reason, declared
#       dependencies do not help.
#   LS-SA: after the nominal event handling, one directional / adjoint derivative call of the variable
#       `nextEventTime` w.r.t. pre(x) (the FMU caches these partials when it handles the time event).
#
# Products:
#   scalar  dT/dpre(h1)        1 perturbed event handling
#   JVP     (dT/dpre(x)) v     1 perturbed event handling (perturbation along v)
#   VJP     w (dT/dpre(x))     2N perturbed event handlings (full Jacobian, a single row)
# =================================================================================================================

include("common.jl")

const NAME = "4_benchmark_event_time"
exps = Dict(
    :scalar => Experiment("$(NAME)_scalar", "Next event time: single entry dT/dpre(h1)"),
    :JVP => Experiment("$(NAME)_JVP", "Next event time: JVP (dT/dpre(x)) v"),
    :VJP => Experiment("$(NAME)_VJP", "Next event time: VJP w (dT/dpre(x))"),
)

const BASE_EVENT_PERIOD = 0.2

# random initial states: all balls at h in [2, 4] with |v| <= 1, so no ball reaches the ground before t ~ 0.55 s,
# while the first time event is at 0.2 * (1 + 0.1 * mean(h)) <= 0.28 s
function gen_initial!(rng, x0)
    for i in 1:length(x0)÷2
        x0[2i-1] = 2.0 + 2.0 * rand(rng)
        x0[2i] = -1.0 + 2.0 * rand(rng)
    end
    return x0
end

function bench(N)
    bb = BouncingBalls(N)
    n = 2N

    x0 = zeros(n)
    xm = zeros(n)       # x- (state at the time event)
    xr = zeros(n)       # x- reached by a replay
    xp = zeros(n)       # perturbed x-
    dx = zeros(n)
    z = zeros(N)
    f0 = Ref(0.0)       # nominal next event time
    J = zeros(1, n)
    v = randn(Xoshiro(1), n)
    w = [0.8]
    out1 = zeros(1)
    out = zeros(n)
    Tn = [bb.Tn_vr]
    preh1 = bb.pre_vr[1:1]
    seed1 = [1.0]
    pvr = [bb.P_vr]
    pval = [BASE_EVENT_PERIOD]
    S = Ref{FMICore.fmi3FMUState}(C_NULL)
    Sp = Ref{FMICore.fmi3FMUState}(C_NULL)
    gen!(rng) = gen_initial!(rng, x0)

    # untimed: the simulation from x0 to the first time event (FMU in Continuous-Time Mode at x-, t = T0)
    function simulate!()
        reinitialize!(bb, x0, pvr, pval)
        simulate_to_event!(bb, xm, dx, z) == :time || error("scenario: expected the time event first")
        return nothing
    end

    # LS-SA: the simulation has handled the time event, the FMU is in Event Mode
    prep_lssa() = (simulate!(); to_event!(bb); update!(bb); nothing)

    # workarounds: FMU at x- (time event not handled yet); the nominal next event time is known to the simulation
    # (obtained here untimed through a helper snapshot - bookkeeping only)
    function prep_fd()
        simulate!()
        snapshot!(bb, Sp)
        to_event!(bb)
        update!(bb)
        f0[] = next_event_time(bb)
        restore!(bb, Sp)
        return nothing
    end

    # handle the time event at the perturbed x- = xp; fmi3UpdateDiscreteStates returns the next event time
    handle_perturbed() = (setx!(bb, xp); to_event!(bb); update!(bb); next_event_time(bb))

    sample_snapshot() = (restore!(bb, S); handle_perturbed())

    function replay!()
        reinitialize!(bb, x0, pvr, pval)
        simulate_to_event!(bb, xr, dx, z)
        xr == xm || error("replay did not reproduce x-")
        return nothing
    end

    function jacobian_snapshot!()
        snapshot!(bb, S)
        for j in 1:n
            copyto!(xp, xm); h = fdstep(xm[j]); xp[j] += h
            J[1, j] = (sample_snapshot() - f0[]) / h
        end
        restore!(bb, S)
        return J
    end
    function jacobian_replay!()
        for j in 1:n
            j > 1 && replay!()
            copyto!(xp, xm); h = fdstep(xm[j]); xp[j] += h
            J[1, j] = (handle_perturbed() - f0[]) / h
        end
        replay!()
        return J
    end

    # forward differences of T ~ 0.5 with steps ~1e-8: round-off ~ eps*T/h per entry, far below the tolerance;
    # the derivatives themselves are small (0.02 / N per entry), hence the absolute tolerance
    tol = (rtol=1e-3, atol=2e-7)

    # ---- scalar dT/dpre(h1) ---------------------------------------------------------------------------------------
    measure!(exps[:scalar], N, [
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (jvp!(bb, out1, Tn, preh1, seed1); out1[1])),
            Method(:snapshot, [:state, :both], "snapshot + finite differences", prep_fd, () -> begin
                snapshot!(bb, S)
                copyto!(xp, xm); h = fdstep(xm[1]); xp[1] += h
                r = (sample_snapshot() - f0[]) / h
                restore!(bb, S)
                r
            end),
            Method(:resim, [:none, :dep, :deriv], "re-simulation + finite differences", prep_fd, () -> begin
                copyto!(xp, xm); h = fdstep(xm[1]); xp[1] += h
                r = (handle_perturbed() - f0[]) / h
                replay!()
                r
            end),
        ], gen!; tol...)

    # ---- JVP (dT/dpre(x)) v ---------------------------------------------------------------------------------------
    measure!(exps[:JVP], N, [
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (jvp!(bb, out1, Tn, bb.pre_vr, v); out1[1])),
            Method(:snapshot, [:state, :both], "snapshot + finite differences", prep_fd, () -> begin
                snapshot!(bb, S)
                h = fdstep_dir(xm, v)
                @. xp = xm + h * v
                r = (sample_snapshot() - f0[]) / h
                restore!(bb, S)
                r
            end),
            Method(:resim, [:none, :dep, :deriv], "re-simulation + finite differences", prep_fd, () -> begin
                h = fdstep_dir(xm, v)
                @. xp = xm + h * v
                r = (handle_perturbed() - f0[]) / h
                replay!()
                r
            end),
        ], gen!; tol...)

    # ---- VJP w (dT/dpre(x)) ---------------------------------------------------------------------------------------
    measure!(exps[:VJP], N, [
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (vjp!(bb, out, Tn, bb.pre_vr, w); out)),
            Method(:snapshot, [:state, :both], "snapshot + finite differences", prep_fd,
                () -> (Jm = jacobian_snapshot!(); @views out .= w[1] .* Jm[1, :]; out)),
            Method(:resim, [:none, :dep, :deriv], "re-simulation + finite differences", prep_fd,
                () -> (Jm = jacobian_replay!(); @views out .= w[1] .* Jm[1, :]; out)),
        ], gen!; tol...)

    ensure_ct!(bb)
    free!(bb, S)
    free!(bb, Sp)
    close(bb)
end

foreach(bench, BALL_COUNTS)
finish(exps)
