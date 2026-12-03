# =================================================================================================================
# 2) Discontinuous state change (paper Sec. 4.2)
#
# Sensitivity: J = dx+/dx-, the Jacobian of the event map x+ = a(x-): states after the event w.r.t. the states
# right before the event (with LS-SA: w.r.t. the `previous` variables pre(x)).
#
# Situation: the simulation starts from a random initial state x0 (all balls in the air), integrates with explicit
# Euler and detects the first state event (a ball hits the ground). The FMU is in Continuous-Time Mode at x-, the
# event is about to be handled. This simulation is done by every method in the same way and is not timed; the
# nominal event handling (Event Mode, event iteration) is not timed either (the simulation does it anyway).
#
# Best option per FMU capability level:
#   get/set FMU state (with or without derivatives): snapshot x- with fmi3GetFMUState; per perturbation restore it
#       (fmi3SetFMUState), perturb x-, handle the event (fmi3EnterEventMode + fmi3UpdateDiscreteStates) and read x+;
#       finally restore the snapshot so that the simulation can handle the nominal event. The workaround of the paper.
#   no get/set FMU state (with or without derivatives): handling a (perturbed) event changes discrete states
#       (bounce counters, pre values) that the importer cannot set back. A generic importer has to *replay* the
#       simulation: fmi3Reset, re-initialization with x0, simulate to x- again, then perturb and handle the event.
#       The first perturbation can use the current FMU (it is still at x-), every further one and the final
#       restore of the nominal situation need a replay. Plain FMI 3.0 derivatives and declared dependencies do not
#       help: x- is not addressable after the event (no `previous` variables), and FMI 3.0 cannot express a
#       dependency of x+ on x-.
#   LS-SA: after the nominal event handling, one directional / adjoint derivative call of x w.r.t. pre(x).
#
# Products:
#   scalar  dv1+/dpre(v1)       1 perturbed event handling
#   JVP     (dx+/dpre(x)) v     1 perturbed event handling (perturbation along v)
#   VJP     w' (dx+/dpre(x))    2N perturbed event handlings (full Jacobian)
# =================================================================================================================

include("common.jl")

const NAME = "2_benchmark_previous_state"
exps = Dict(
    :scalar => Experiment("$(NAME)_scalar", "Event map: single entry dv1+/dpre(v1)"),
    :JVP => Experiment("$(NAME)_JVP", "Event map: JVP (dx+/dpre(x)) v"),
    :VJP => Experiment("$(NAME)_VJP", "Event map: VJP w' (dx+/dpre(x))"),
)

# random initial states: all balls in the air; every ball hits the ground within ~0.65 s, the first time event of
# the FMU is at t >= 1 s, so the first event is always a state event
function gen_initial!(rng, x0)
    for i in 1:length(x0)÷2
        x0[2i-1] = 0.2 + 1.3 * rand(rng)
        x0[2i] = -3.0 + 3.5 * rand(rng)
    end
    return x0
end

function bench(N)
    bb = BouncingBalls(N)
    n = 2N

    x0 = zeros(n)       # initial state of the simulation (random per sample)
    xm = zeros(n)       # x- (state right before the event)
    xr = zeros(n)       # x- reached by a replay (must equal xm)
    xp = zeros(n)       # perturbed x-
    f0 = zeros(n)       # nominal x+
    fp = zeros(n)       # perturbed x+
    dx = zeros(n)
    z = zeros(N)
    J = zeros(n, n)
    v = randn(Xoshiro(1), n)
    w = randn(Xoshiro(2), n)
    out = zeros(n)
    v1 = bb.x_vr[2:2]       # v1 (after the event)
    prev1 = bb.pre_vr[2:2]  # pre(v1)
    seed1 = [1.0]
    out1 = zeros(1)
    S = Ref{FMICore.fmi3FMUState}(C_NULL)   # snapshot of the get/set-state workaround (reused, see snapshot!)
    Sp = Ref{FMICore.fmi3FMUState}(C_NULL)  # untimed helper snapshot to obtain the nominal x+
    gen!(rng) = gen_initial!(rng, x0)

    # untimed: the simulation from x0 to the first state event (FMU in Continuous-Time Mode at x-)
    function simulate!()
        reinitialize!(bb, x0, NO_VR, NO_VAL)
        simulate_to_event!(bb, xm, dx, z) == :state || error("scenario: expected a state event first")
        return nothing
    end

    # LS-SA: the simulation has handled the event, the FMU is in Event Mode with x = x+ and pre(x) = x-
    prep_lssa() = (simulate!(); to_event!(bb); update!(bb); nothing)

    # workarounds: FMU at x- (event detected, not handled); the nominal x+ is known to the simulation (obtained here
    # untimed through a helper snapshot - bookkeeping only, the workarounds themselves are charged for their own
    # snapshots / replays)
    function prep_fd()
        simulate!()
        snapshot!(bb, Sp)
        to_event!(bb)
        update!(bb)
        getx!(bb, f0)
        restore!(bb, Sp)
        return nothing
    end

    # handle the event at the perturbed x- = xp and read x+ (the FMU must be at x- in Continuous-Time Mode)
    handle_perturbed!() = (setx!(bb, xp); to_event!(bb); update!(bb); getx!(bb, fp); nothing)

    # get/set state: back to x- via the snapshot
    sample_snapshot!() = (restore!(bb, S); handle_perturbed!())

    # no get/set state: back to x- via a replay of the simulation (deterministic: must reach exactly xm)
    function replay!()
        reinitialize!(bb, x0, NO_VR, NO_VAL)
        simulate_to_event!(bb, xr, dx, z)
        xr == xm || error("replay did not reproduce x-")
        return nothing
    end

    # full Jacobian dx+/dx- (columns by forward differences)
    function jacobian_snapshot!()
        snapshot!(bb, S)
        for j in 1:n
            copyto!(xp, xm); h = fdstep(xm[j]); xp[j] += h
            sample_snapshot!()
            @views @. J[:, j] = (fp - f0) / h
        end
        restore!(bb, S)       # the simulation continues with the nominal event
        return J
    end
    function jacobian_replay!()
        for j in 1:n
            j > 1 && replay!()  # the first perturbation uses the FMU that is still at x-
            copyto!(xp, xm); h = fdstep(xm[j]); xp[j] += h
            handle_perturbed!()
            @views @. J[:, j] = (fp - f0) / h
        end
        replay!()             # the simulation continues with the nominal event
        return J
    end

    # ---- scalar dv1+/dpre(v1) -----------------------------------------------------------------------------------
    measure!(exps[:scalar], N, [
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (jvp!(bb, out1, v1, prev1, seed1); out1[1])),
            Method(:snapshot, [:state, :both], "snapshot + finite differences", prep_fd, () -> begin
                snapshot!(bb, S)
                copyto!(xp, xm); h = fdstep(xm[2]); xp[2] += h
                sample_snapshot!()
                restore!(bb, S)
                (fp[2] - f0[2]) / h
            end),
            Method(:resim, [:none, :dep, :deriv], "re-simulation + finite differences", prep_fd, () -> begin
                copyto!(xp, xm); h = fdstep(xm[2]); xp[2] += h
                handle_perturbed!()
                replay!()
                (fp[2] - f0[2]) / h
            end),
        ], gen!)

    # ---- JVP (dx+/dpre(x)) v -----------------------------------------------------------------------------------
    measure!(exps[:JVP], N, [
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (jvp!(bb, out, bb.x_vr, bb.pre_vr, v); out)),
            Method(:snapshot, [:state, :both], "snapshot + finite differences", prep_fd, () -> begin
                snapshot!(bb, S)
                h = fdstep_dir(xm, v)
                @. xp = xm + h * v
                sample_snapshot!()
                restore!(bb, S)
                @. out = (fp - f0) / h
            end),
            Method(:resim, [:none, :dep, :deriv], "re-simulation + finite differences", prep_fd, () -> begin
                h = fdstep_dir(xm, v)
                @. xp = xm + h * v
                handle_perturbed!()
                replay!()
                @. out = (fp - f0) / h
            end),
        ], gen!)

    # ---- VJP w' (dx+/dpre(x)) ---------------------------------------------------------------------------------
    measure!(exps[:VJP], N, [
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (vjp!(bb, out, bb.x_vr, bb.pre_vr, w); out)),
            Method(:snapshot, [:state, :both], "snapshot + finite differences", prep_fd,
                () -> mul!(out, transpose(jacobian_snapshot!()), w)),
            Method(:resim, [:none, :dep, :deriv], "re-simulation + finite differences", prep_fd,
                () -> mul!(out, transpose(jacobian_replay!()), w)),
        ], gen!)

    ensure_ct!(bb)
    free!(bb, S)
    free!(bb, Sp)
    close(bb)
end

foreach(bench, BALL_COUNTS)
finish(exps)
