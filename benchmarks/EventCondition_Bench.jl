# =================================================================================================================
# 1) Event indicators (paper Sec. 4.1)
#
# Sensitivity: J = dz/dx, the event indicators z (N) w.r.t. the continuous states x (2N). Needed to differentiate
# the time of a state event (the event happens where z(x(t), t) = 0).
#
# Situation: Continuous-Time Mode, the solver has just set x and evaluated the FMU at x. The nominal event
# indicators z(x) are known (the solver monitors them for zero crossings) and therefore not part of the timing.
#
# Best option per FMU capability level:
#   any FMU without LS-SA (no matter if it supports get/set FMU state and/or directional/adjoint derivatives):
#       FMI 3.0 *permits* derivatives of event indicators via fmi3GetDirectionalDerivative / -AdjointDerivative,
#       but does not require them; an importer cannot rely on them. So: forward finite differences, which only need
#       fmi3SetContinuousStates + fmi3GetEventIndicators. No FMU-state snapshot is needed, because z only depends
#       on (x, t, p) and nothing in the FMU changes when x is perturbed.
#   FMU that declares `dependencies` (ModelStructure, <EventIndicator dependencies="...">): the importer knows that
#       z_i depends only on h_i (of the states). For the VJP, the full Jacobian is then obtained with finite
#       differences with coloring: all h_i are perturbed in one evaluation, the v_i not at all (zero columns).
#       For the scalar entry and the JVP, one evaluation is needed anyway: dependencies do not help there.
#   FMU with LS-SA: derivatives of event indicators are required -> one directional / adjoint derivative call.
#
# Products:
#   scalar  dz1/dh1        finite differences: 1 extra evaluation (perturb h1, read only z1 via fmi3GetFloat64)
#   JVP     (dz/dx) v      finite differences: 1 extra evaluation (perturb x along v)
#   VJP     w' (dz/dx)     finite differences: 2N extra evaluations (one per state, the full Jacobian), there is no
#                          cheaper finite-difference scheme for a vector-Jacobian product without knowing the sparsity;
#                          with declared dependencies: one evaluation per color (here 1)
# =================================================================================================================

include("common.jl")

const NAME = "1_benchmark_event_indicators"
exps = Dict(
    :scalar => Experiment("$(NAME)_scalar", "Event indicators: single entry dz1/dh1"),
    :JVP => Experiment("$(NAME)_JVP", "Event indicators: JVP (dz/dx) v"),
    :VJP => Experiment("$(NAME)_VJP", "Event indicators: VJP w' (dz/dx)"),
)

function bench(N)
    bb = BouncingBalls(N)
    n = 2N

    # preallocated buffers: no Julia allocations inside the timed functions
    x = zeros(n)        # current states (random per sample)
    xp = zeros(n)       # perturbed states
    z0 = zeros(N)       # nominal event indicators
    zp = zeros(N)       # perturbed event indicators
    J = zeros(N, n)
    v = randn(Xoshiro(1), n)
    w = randn(Xoshiro(2), N)
    out_jvp = zeros(N)
    out_vjp = zeros(n)
    z1 = bb.z_vr[1:1]   # value reference of event indicator 1
    h1 = bb.x_vr[1:1]   # value reference of state h1
    seed1 = [1.0]
    out1 = zeros(1)
    hs = zeros(n)       # finite-difference steps per state (coloring)
    gen!(rng) = gen_air!(rng, x)

    # FMI3 + dependencies: coloring of dz/dx from the declared dependencies, computed once (importer, untimed)
    cz = ColumnColoring(declared_dependencies(bb, bb.z_vr), bb.x_vr)
    @assert length(cz.colors) == 1 "expected one color for dz/dx (z_i depends on h_i only)"

    # untimed: the solver has set x (LS-SA) and, for finite differences, the nominal z(x) is known
    prep_lssa() = (ensure_ct!(bb); setx!(bb, x); nothing)
    prep_fd() = (ensure_ct!(bb); setx!(bb, x); getz!(bb, z0); nothing)

    # ---- scalar dz1/dh1 ---------------------------------------------------------------------------------------
    measure!(exps[:scalar], N, [
            # LS-SA: a single 1x1 directional derivative
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (jvp!(bb, out1, z1, h1, seed1); out1[1])),
            # FD: perturb h1 only. The states can only be set as a whole (fmi3SetContinuousStates, O(N)); the single
            # event indicator is read via fmi3GetFloat64 (event indicators are variables in FMI 3.0), O(1).
            Method(:fd, ALL_WITHOUT_LSSA, "finite differences", prep_fd, () -> begin
                copyto!(xp, x)
                h = fdstep(x[1])
                xp[1] += h
                setx!(bb, xp)
                getf!(bb, out1, z1)
                (out1[1] - z0[1]) / h
            end),
        ], gen!)

    # ---- JVP (dz/dx) v ----------------------------------------------------------------------------------------
    measure!(exps[:JVP], N, [
            # LS-SA: one directional derivative call with seed v
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (jvp!(bb, out_jvp, bb.z_vr, bb.x_vr, v); out_jvp)),
            # FD: a single directional perturbation x + h*v gives (dz/dx) v directly
            Method(:fd, ALL_WITHOUT_LSSA, "finite differences", prep_fd, () -> begin
                h = fdstep_dir(x, v)
                @. xp = x + h * v
                setx!(bb, xp)
                getz!(bb, zp)
                @. out_jvp = (zp - z0) / h
            end),
        ], gen!)

    # ---- VJP w' (dz/dx) ---------------------------------------------------------------------------------------
    measure!(exps[:VJP], N, [
            # LS-SA: one adjoint derivative call with seed w
            Method(:lssa, [:lssa], "derivative call", prep_lssa,
                () -> (vjp!(bb, out_vjp, bb.z_vr, bb.x_vr, w); out_vjp)),
            # FD: perturbations only give columns J e_j, a row combination w'J needs all of them
            Method(:fd, [:none, :state, :deriv, :both], "finite differences", prep_fd, () -> begin
                for j in 1:n
                    copyto!(xp, x)
                    h = fdstep(x[j])
                    xp[j] += h
                    setx!(bb, xp)
                    getz!(bb, zp)
                    @views @. J[:, j] = (zp - z0) / h
                end
                mul!(out_vjp, transpose(J), w)
            end),
            # FD with coloring: the columns of one color are perturbed together (each with its own step); every
            # changed z_i belongs to exactly one perturbed state, so w'J is accumulated directly. Zero columns (no z
            # depends on v_i) need no evaluation.
            Method(:fd_dep, [:dep], "finite differences with coloring", prep_fd, () -> begin
                fill!(out_vjp, 0.0)
                for c in cz.colors
                    copyto!(xp, x)
                    for j in c
                        hs[j] = fdstep(x[j])
                        xp[j] += hs[j]
                    end
                    setx!(bb, xp)
                    getz!(bb, zp)
                    for j in c, i in cz.rows[j]
                        out_vjp[j] += w[i] * (zp[i] - z0[i]) / hs[j]
                    end
                end
                out_vjp
            end),
        ], gen!)

    close(bb)
end

foreach(bench, BALL_COUNTS)
finish(exps)
