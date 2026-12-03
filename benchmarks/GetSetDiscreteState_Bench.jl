# =================================================================================================================
# 6) Get / set discrete state (paper Sec. 4.6)
#
# Task: bring the FMU into a given discrete state d (the bounce counters) together with a given continuous state x,
# e.g. to start a training mini-batch from recorded data. Random targets per sample: d1 in 1:7 (scalar case: only
# ball 1) or every d_i in 0:7 (vector case: all balls), x random (all balls in the air).
#
# Best option per FMU capability level:
#   plain FMI 3.0 (no LS-SA): the discrete state is hidden (neither readable nor writable). The importer has to
#       *drive* the FMU into it, starting from a known discrete state:
#         - get/set FMU state (with or without derivatives): the known start is a snapshot of the initial state
#           (fmi3SetFMUState).
#         - no get/set FMU state (with or without derivatives / dependencies, which cannot set states): the known
#           start is fmi3Reset + re-initialization.
#       Driving there (the cheapest way, but model specific): every ball that still needs bounces is placed on the
#       ground while falling (fmi3SetContinuousStates) and one event iteration is run (fmi3EnterEventMode +
#       fmi3UpdateDiscreteStates + fmi3EnterContinuousTimeMode): max(d) event iterations; finally x is set.
#       A generic importer without model knowledge would have to simulate until the state is reached, which is
#       orders of magnitude more expensive (depends on the simulated time) and only works for states the
#       simulation actually passes through - not benchmarked.
#       Derivative functions do not help here at all.
#   LS-SA: the discrete states are exposed: fmi3EnterEventMode, fmi3SetInt32(bounce_count, d), event iteration,
#       fmi3EnterContinuousTimeMode, fmi3SetContinuousStates(x).
# =================================================================================================================

include("common.jl")

const NAME = "6_benchmark_discrete_state_get_set"
exps = Dict(
    :scalar => Experiment("$(NAME)_scalar", "Discrete state: set bounce_count1 (+ continuous state)"),
    :vector => Experiment("$(NAME)_vector", "Discrete state: set all bounce counters (+ continuous state)"),
)

const MAX_BOUNCES = 7

function bench(N)
    bb = BouncingBalls(N)
    n = 2N

    # known initial discrete state (all counters 0) for the get/set-state workaround, Continuous-Time Mode
    Base = Ref{FMICore.fmi3FMUState}(C_NULL)
    snapshot!(bb, Base)

    x = zeros(n)            # target continuous state
    d = zeros(Int32, N)     # target counters
    xg = zeros(n)           # states used to trigger the bounces
    xs = zeros(n)
    cnt = zeros(Int32, 1)
    cnts = zeros(Int32, N)
    b1 = bb.bounce_vr[1:1]
    d1 = zeros(Int32, 1)

    gen_scalar!(rng) = (gen_air!(rng, x); fill!(d, 0); d[1] = rand(rng, 1:MAX_BOUNCES); d1[1] = d[1]; nothing)
    gen_vector!(rng) = (gen_air!(rng, x); rand!(rng, d, 0:MAX_BOUNCES); nothing)

    # untimed: the FMU is somewhere in a simulation (here: its initial state)
    prep() = (ensure_ct!(bb); restore!(bb, Base); nothing)
    # result check (untimed): the reached counters and continuous states
    observe_scalar() = (geti!(bb, cnt, b1); getx!(bb, xs); vcat(Float64(cnt[1]), xs))
    observe_vector() = (geti!(bb, cnts, bb.bounce_vr); getx!(bb, xs); vcat(Float64.(cnts), xs))

    # LS-SA: discrete states are settable in Event Mode
    lssa!(vr, val) = (to_event!(bb); seti!(bb, vr, val); update!(bb); to_ct!(bb); setx!(bb, x); nothing)

    # drive the counters to d by targeted state events (model specific), then set x
    function drive!()
        for k in 1:maximum(d)
            for i in 1:N
                if d[i] >= k        # on the ground while falling -> bounces in this event iteration
                    xg[2i-1] = -0.1
                    xg[2i] = -1.0
                else                # resting in the air -> no event
                    xg[2i-1] = 1.0
                    xg[2i] = 0.0
                end
            end
            setx!(bb, xg)
            to_event!(bb)
            update!(bb)
            to_ct!(bb)
        end
        setx!(bb, x)
        return nothing
    end

    snapshot_drive!() = (restore!(bb, Base); drive!())                       # known start: snapshot
    reset_drive!() = (reinitialize!(bb, NO_X, NO_VR, NO_VAL); drive!())     # known start: reset + initialization

    measure!(exps[:scalar], N, [
            Method(:lssa, [:lssa], "set discrete states", prep, () -> lssa!(b1, d1); observe=observe_scalar),
            Method(:snapshot, [:state, :both], "snapshot + drive there via events", prep, snapshot_drive!; observe=observe_scalar),
            Method(:reset, [:none, :dep, :deriv], "reset + drive there via events", prep, reset_drive!; observe=observe_scalar),
        ], gen_scalar!; rtol=0.0, atol=0.0)

    measure!(exps[:vector], N, [
            Method(:lssa, [:lssa], "set discrete states", prep, () -> lssa!(bb.bounce_vr, d); observe=observe_vector),
            Method(:snapshot, [:state, :both], "snapshot + drive there via events", prep, snapshot_drive!; observe=observe_vector),
            Method(:reset, [:none, :dep, :deriv], "reset + drive there via events", prep, reset_drive!; observe=observe_vector),
        ], gen_vector!; rtol=0.0, atol=0.0)

    ensure_ct!(bb)
    free!(bb, Base)
    close(bb)
end

foreach(bench, BALL_COUNTS)
finish(exps)
