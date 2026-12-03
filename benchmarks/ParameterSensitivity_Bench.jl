# =================================================================================================================
# 5) Parameter sensitivities (paper Sec. 4.5)
#
# Sensitivity: J = dxdot/dp, the state derivatives xdot (2N) w.r.t. the tunable parameters p (N, set to random values
# once): the restitution coefficients p = e_i, in the coupled model the spring stiffnesses p = c_i. der(v_i) depends on
# e_i only (one color for finite differences with coloring), but on c_j of all its neighbors |j - i| <= K (about 2K+1
# colors, N for dense coupling).
#
# Situation: Continuous-Time Mode, the solver has just set x and evaluated xdot(x, p), which is known and therefore
# not part of the timing.
#
# Best option per FMU capability level:
#   no derivative functions (with or without get/set FMU state): forward finite differences. Tunable parameters may
#       only be changed in Event Mode (FMI 3.0; this FMU enforces it), so every perturbation is a round trip
#       fmi3EnterEventMode -> fmi3SetFloat64 -> fmi3UpdateDiscreteStates -> fmi3EnterContinuousTimeMode, followed by
#       the re-evaluation; the parameters are restored the same way (for the full Jacobian, the restore of p_(j-1) is
#       merged into the perturbation of p_j: N+1 round trips). Get/set FMU state does not make this cheaper: restoring
#       a snapshot costs about as much as a round trip. (For FMUs whose discrete states react to parameter changes,
#       a snapshot would be needed to restore them exactly; here, setting the parameters back is exact.)
#   FMU that declares `dependencies` (ModelStructure, <ContinuousStateDerivative dependencies="...">; parameters are
#       knowns in FMI 3.0): the importer knows that der(v_i) depends only on e_i (of the e) and der(h_i) on none.
#       For the VJP, the full Jacobian is then obtained with finite differences with coloring: all e_i are perturbed
#       in one round trip (plus one to restore), instead of N+1. For the scalar entry and the JVP, a single
#       perturbation is needed anyway: dependencies do not help there.
#   directional / adjoint derivatives (with or without get/set FMU state): plain FMI 3.0 provides derivatives w.r.t.
#       tunable parameters, but only in Event Mode. So: fmi3EnterEventMode, one derivative call,
#       fmi3UpdateDiscreteStates (the event iteration is mandatory before leaving Event Mode),
#       fmi3EnterContinuousTimeMode. No perturbations. (This FMU would also answer in Continuous-Time Mode, that is
#       the LS-SA feature; here it is deliberately called the way a plain FMI 3.0 FMU requires.)
#       In a real simulation, entering Event Mode additionally forces the integrator to restart, which this marginal
#       cost timing does not capture.
#   LS-SA: derivatives w.r.t. tunable parameters in Continuous-Time Mode -> one derivative call, no mode switch.
#
# Products: scalar d der(v1)/dp1, JVP (dxdot/dp) v, VJP w' (dxdot/dp)
# =================================================================================================================

include("common.jl")

const P = COUPLED ? "c" : "e"   # name of the parameter in the titles

const NAME = "5_benchmark_parameter"
exps = Dict(
    :scalar => Experiment("$(NAME)_scalar", "Parameters: single entry d der(v1)/d$(P)1"),
    :JVP => Experiment("$(NAME)_JVP", "Parameters: JVP (dxdot/d$(P)) v"),
    :VJP => Experiment("$(NAME)_VJP", "Parameters: VJP w' (dxdot/d$(P))"),
)

function bench(N)
    bb = BouncingBalls(N)
    n = 2N

    # the parameters: random restitution coefficients e_i or spring stiffnesses c_i (tunable: set in Event Mode)
    p_vr = COUPLED ? bb.c_vr : bb.e_vr
    p0 = COUPLED ? 0.5 .+ rand(Xoshiro(3), N) : 0.5 .+ 0.5 .* rand(Xoshiro(3), N)
    to_event!(bb)
    setf!(bb, p_vr, p0)
    update!(bb)
    to_ct!(bb)

    x = zeros(n)
    dx0 = zeros(n)      # nominal xdot
    dxp = zeros(n)      # xdot with perturbed parameters
    pp = zeros(N)       # perturbed parameters
    J = zeros(n, N)
    v = randn(Xoshiro(1), N)
    w = randn(Xoshiro(2), n)
    out_jvp = zeros(n)
    out_vjp = zeros(N)
    dv1 = bb.der_vr[2:2]  # der(v1)
    e1 = p_vr[1:1]
    seed1 = [1.0]
    out1 = zeros(1)
    vr1 = zeros(UInt32, 1)
    val1 = zeros(1)
    vr2 = zeros(UInt32, 2)
    val2 = zeros(2)
    hs = zeros(N)       # finite-difference steps per parameter (coloring)
    gen!(rng) = gen_air!(rng, x)

    # FMI3 + dependencies: coloring of dxdot/dp from the declared dependencies, computed once (importer, untimed)
    ce = ColumnColoring(declared_dependencies(bb, bb.der_vr), p_vr)
    @info "dxdot/d$(P): $(length(ce.colors)) colors for $(N) parameters (FMI3 + dependencies)"
    COUPLED || @assert length(ce.colors) == 1 "expected one color for dxdot/de (der(v_i) depends on e_i only)"

    # untimed: the solver has set x and, for finite differences, the nominal xdot is known
    prep() = (ensure_ct!(bb); setx!(bb, x); nothing)
    prep_fd() = (ensure_ct!(bb); setx!(bb, x); getdx!(bb, dx0); nothing)

    # change tunable parameters: Continuous-Time Mode -> Event Mode -> Continuous-Time Mode
    roundtrip!(vr, val) = (to_event!(bb); setf!(bb, vr, val); update!(bb); to_ct!(bb); nothing)

    # derivative calls the way plain FMI 3.0 allows them: in Event Mode (enter, call, event iteration, leave)
    deriv_jvp!(out, unknowns, knowns, seed) = (to_event!(bb); jvp!(bb, out, unknowns, knowns, seed); update!(bb); to_ct!(bb); out)
    deriv_vjp!(out, unknowns, knowns, seed) = (to_event!(bb); vjp!(bb, out, unknowns, knowns, seed); update!(bb); to_ct!(bb); out)

    function jacobian_fd!()
        for j in 1:N
            h = fdstep(p0[j])
            if j == 1
                vr1[1] = p_vr[1]; val1[1] = p0[1] + h
                roundtrip!(vr1, val1)
            else  # restore p_(j-1) and perturb p_j in the same round trip
                vr2[1] = p_vr[j-1]; val2[1] = p0[j-1]
                vr2[2] = p_vr[j]; val2[2] = p0[j] + h
                roundtrip!(vr2, val2)
            end
            getdx!(bb, dxp)
            @views @. J[:, j] = (dxp - dx0) / h
        end
        vr1[1] = p_vr[N]; val1[1] = p0[N]
        roundtrip!(vr1, val1)
        return J
    end

    # ---- scalar d der(v1)/de1 -------------------------------------------------------------------------------------
    measure!(exps[:scalar], N, [
            Method(:lssa, [:lssa], "derivative call", prep,
                () -> (jvp!(bb, out1, dv1, e1, seed1); out1[1])),
            Method(:fd, [:none, :dep, :state], "finite differences + Event Mode round trips", prep_fd, () -> begin
                h = fdstep(p0[1])
                val1[1] = p0[1] + h
                roundtrip!(e1, val1)
                getf!(bb, out1, dv1)     # only der(v1) is needed: fmi3GetFloat64, O(1)
                val1[1] = p0[1]
                roundtrip!(e1, val1)
                (out1[1] - dx0[2]) / h
            end),
            Method(:deriv, [:deriv, :both], "Event Mode + derivative call", prep,
                () -> deriv_jvp!(out1, dv1, e1, seed1)[1]),
        ], gen!)

    # ---- JVP (dxdot/de) v -----------------------------------------------------------------------------------------
    measure!(exps[:JVP], N, [
            Method(:lssa, [:lssa], "derivative call", prep,
                () -> (jvp!(bb, out_jvp, bb.der_vr, p_vr, v); out_jvp)),
            # all parameters perturbed along v at once, then restored: two round trips
            Method(:fd, [:none, :dep, :state], "finite differences + Event Mode round trips", prep_fd, () -> begin
                h = fdstep_dir(p0, v)
                @. pp = p0 + h * v
                roundtrip!(p_vr, pp)
                getdx!(bb, dxp)
                roundtrip!(p_vr, p0)
                @. out_jvp = (dxp - dx0) / h
            end),
            Method(:deriv, [:deriv, :both], "Event Mode + derivative call", prep,
                () -> deriv_jvp!(out_jvp, bb.der_vr, p_vr, v)),
        ], gen!)

    # ---- VJP w' (dxdot/de) ----------------------------------------------------------------------------------------
    measure!(exps[:VJP], N, [
            Method(:lssa, [:lssa], "derivative call", prep,
                () -> (vjp!(bb, out_vjp, bb.der_vr, p_vr, w); out_vjp)),
            Method(:fd, [:none, :state], "finite differences + Event Mode round trips", prep_fd,
                () -> mul!(out_vjp, transpose(jacobian_fd!()), w)),
            # FD with coloring: per color, all its parameters are perturbed in one round trip (setting all
            # parameters also restores those of the previous color), then one round trip restores p0
            Method(:fd_dep, [:dep], "finite differences with coloring + Event Mode round trips", prep_fd, () -> begin
                fill!(out_vjp, 0.0)
                for c in ce.colors
                    copyto!(pp, p0)
                    for j in c
                        hs[j] = fdstep(p0[j])
                        pp[j] += hs[j]
                    end
                    roundtrip!(p_vr, pp)
                    getdx!(bb, dxp)
                    for j in c, i in ce.rows[j]
                        out_vjp[j] += w[i] * (dxp[i] - dx0[i]) / hs[j]
                    end
                end
                roundtrip!(p_vr, p0)
                out_vjp
            end),
            Method(:deriv, [:deriv, :both], "Event Mode + derivative call", prep,
                () -> deriv_vjp!(out_vjp, bb.der_vr, p_vr, w)),
        ], gen!)

    close(bb)
end

foreach(bench, BALL_COUNTS)
finish(exps)
