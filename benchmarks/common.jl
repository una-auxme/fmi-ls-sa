# Shared infrastructure for the LS-SA benchmarks: FMU handling, FMI call wrappers, the FMU capability levels
# ("tiers") that are compared, the correctness gate, interleaved timing, result export and plotting.
# See README.md for the methodology.

using FMI, FMIImport, FMICore, FMIZoo
using Plots, Statistics, Random, LinearAlgebra, Printf, Dates, Logging

# ------------------------------------------------------------------------------------------------
# configuration (environment variables override the defaults, e.g. for quick runs)
# ------------------------------------------------------------------------------------------------

envlist(key, default) = haskey(ENV, key) ? parse.(Int, split(ENV[key], ",")) : default

const FMU_VERSION = get(ENV, "LSSA_FMU_VERSION", "0.2.0")
const FMU_DIR = get(ENV, "LSSA_FMU_DIR", "")                    # optional: load FMUs from a directory

# Test model: BENCH_COUPLING = 0 (default): independent balls (NBouncingBalls); K or "dense": coupled balls
# (NCoupledBouncingBalls, springs and impact transfer to the K nearest neighbors on each side, K capped at N - 1;
# dense: K = N - 1). N = 1 has no neighbors and is not part of the coupled runs. Coupled results go to
# results/coupled_<K>/ and img/coupled_<K>/.
const COUPLING = lowercase(get(ENV, "BENCH_COUPLING", "0"))
const COUPLED = COUPLING != "0"
coupling_K(N) = !COUPLED ? 0 : COUPLING == "dense" ? N - 1 : min(parse(Int, COUPLING), N - 1)
const COUPLING_DIR = !COUPLED ? "" : COUPLING == "dense" ? "coupled_dense" : "coupled_K$(COUPLING)"
const COUPLING_TITLE = !COUPLED ? "" : COUPLING == "dense" ? " [coupled, dense: K = N-1]" : " [coupled, K = $(COUPLING)]"

const BALL_COUNTS = envlist("BENCH_COUNTS", COUPLED ? [3, 10, 30, 100, 300, 1000] : [1, 3, 10, 30, 100, 300, 1000])
const SAMPLES = parse(Int, get(ENV, "BENCH_SAMPLES", "500"))     # paired samples per (case, product, N)
const MIN_SAMPLES = 20
const SECONDS = parse(Float64, get(ENV, "BENCH_SECONDS", "10"))  # time budget per (case, product, N)
const MAX_CALL_SECONDS = parse(Float64, get(ENV, "BENCH_MAX_CALL_SECONDS", "5"))  # slower methods: "not feasible"
const TARGET_SAMPLE_TIME = 50e-6  # [s] fast calls are repeated (evals) until one sample takes about this long
const MAX_EVALS = 10_000
const GATE_POINTS = 3             # random points of the correctness gate

const OUT_DIR = get(ENV, "BENCH_OUT_DIR", @__DIR__)                 # quick runs: write somewhere else
const IMG_DIR = joinpath(OUT_DIR, "img", COUPLING_DIR)
const RESULTS_DIR = joinpath(OUT_DIR, "results", COUPLING_DIR)

# Forward finite differences with the common default step sqrt(eps) * max(1, |x|) (e.g. FiniteDiff.jl).
# Forward (not central) differences: the nominal value is known to the simulation anyway, so one additional
# FMU evaluation per perturbation suffices.
const FD_RELSTEP = sqrt(eps(Float64))
fdstep(x::Real) = FD_RELSTEP * max(1.0, abs(x))
fdstep_dir(x::AbstractVector, v::AbstractVector) = FD_RELSTEP * max(1.0, norm(x, Inf)) / norm(v, Inf)

const CT = fmi3InstanceStateContinuousTimeMode
const EV = fmi3InstanceStateEventMode

# explicit Euler step of the simulations that the re-simulation workarounds replay
const DT = 1e-3

# ------------------------------------------------------------------------------------------------
# FMU capability levels ("tiers") that are compared
# ------------------------------------------------------------------------------------------------
#
#   :none   "FMI3"                          FMU without optional features
#   :dep    "FMI3 + dependencies"           + `dependencies` declared in the ModelStructure of modelDescription.xml
#                                             (which unknown depends on which state / input / parameter / time);
#                                             allows finite differences with coloring (several knowns perturbed in
#                                             one evaluation). Optional in FMI 3.0 and not exported by every tool.
#   :state  "FMI3 + FMUState"               + fmi3GetFMUState / fmi3SetFMUState (canGetAndSetFMUState)
#   :deriv  "FMI3 + derivatives"            + fmi3GetDirectionalDerivative / fmi3GetAdjointDerivative
#                                             (providesDirectional/AdjointDerivatives), only for the sensitivities
#                                             that plain FMI 3.0 *guarantees* to be accessible
#   :both   "FMI3 + FMUState + derivatives" both optional features
#   :lssa   "FMI3 + derivatives + LS-SA"    + LS-SA, which builds on the derivative functions (the LS-SA methods
#                                             do not use FMUState)
#
# The name lists the FMI features the FMU offers, so it grows with the features. Every benchmarked method states
# for which tiers it is the best option. Tiers that share their best method share one curve, labelled with the
# lowest of them, i.e. the smallest feature set the method needs: an FMU with additional features that do not
# help uses the same method (e.g. "FMI3: re-simulation" is also what "FMI3 + derivatives" has to do).
# Combinations of :dep with other features are not separate tiers: dependencies only help where neither FMUState
# nor derivatives do (or where derivatives are better anyway), so such a combination equals the better of its parts.

const TIER_ORDER = (:none, :dep, :state, :deriv, :both, :lssa)
const TIER_NAME = Dict(:none => "FMI3", :dep => "FMI3 + dependencies", :state => "FMI3 + FMUState",
    :deriv => "FMI3 + derivatives", :both => "FMI3 + FMUState + derivatives", :lssa => "FMI3 + derivatives + LS-SA")
const ALL_WITHOUT_LSSA = [:none, :dep, :state, :deriv, :both]   # "any FMU without LS-SA"

# One color / marker / line style per approach, identical in every plot. A curve that serves several tiers
# uses the style of the lowest one (:both never has a curve of its own: its best method is always the best
# method of :state or :deriv). Colors: slots 1-5 of the reference categorical palette, assigned such that every
# pair of approaches that can appear in the same plot passes the palette checks (worst OKLab dE: 9.1 under
# color vision deficiency simulation, 22.9 normal vision; magenta (:dep) vs. aqua (:none) 6.1, which is allowed
# with the secondary encoding by marker and line style); orange (:state) and yellow (:deriv) never meet,
# magenta (:dep) meets blue, aqua and yellow only.
const TIER_STYLE = Dict(
    :lssa => (color="#2a78d6", marker=:circle, linestyle=:solid),       # blue
    :none => (color="#1baf7a", marker=:rect, linestyle=:dash),          # aqua
    :dep => (color="#e87ba4", marker=:hexagon, linestyle=:dashdotdot),  # magenta
    :state => (color="#eb6834", marker=:diamond, linestyle=:dot),       # orange
    :deriv => (color="#eda100", marker=:utriangle, linestyle=:dashdot), # yellow
)
lowest_tier(tiers) = first(t for t in TIER_ORDER if t in tiers)
tier_style(tiers) = TIER_STYLE[lowest_tier(tiers)]

tier_label(tiers, desc) = TIER_NAME[lowest_tier(tiers)] * ": " * desc

# ------------------------------------------------------------------------------------------------
# the FMU (N bouncing balls, LS-SA reference FMU from FMIZoo)
# ------------------------------------------------------------------------------------------------

fmu_name(N) = COUPLED ? "NCoupledBouncingBalls_$(N)_K$(coupling_K(N))" : "NBouncingBalls_$(N)"

function fmu_path(N)
    isempty(FMU_DIR) || return joinpath(FMU_DIR, fmu_name(N) * ".fmu")
    return get_model_filename(fmu_name(N), "LSSAReferenceFMUs", FMU_VERSION, "3.0")
end

struct BouncingBalls{F,I}
    N::Int
    fmu::F
    inst::I
    nx::Csize_t
    nz::Csize_t
    roots::Vector{Int32}
    x_vr::Vector{UInt32}      # h1, v1, h2, v2, ... (continuous states, = outputs)
    der_vr::Vector{UInt32}    # der(h1), der(v1), ...
    z_vr::Vector{UInt32}      # event indicators
    pre_vr::Vector{UInt32}    # pre(h1), pre(v1), ...  (LS-SA `previous` variables)
    e_vr::Vector{UInt32}      # restitution coefficients (tunable parameters)
    k_vr::Vector{UInt32}      # d(g)/dt per ball (tunable parameters)
    bounce_vr::Vector{UInt32} # bounce counters (Int32 discrete states)
    c_vr::Vector{UInt32}      # coupled model: spring stiffness per ball (tunable parameters), empty otherwise
    time_vr::UInt32
    Tn_vr::UInt32             # nextEventTime (LS-SA: variable for the next time event)
    P_vr::UInt32              # base_event_period (tunable parameter)
end

vrs(md, names) = UInt32[FMIImport.stringToValueReference(md, n) for n in names]
interleave(a, b) = vec(permutedims(hcat(a, b)))

# Value references are looked up by name (not computed from the FMU's internal layout).
function BouncingBalls(N::Integer)
    fmu = with_logger(SimpleLogger(stderr, Logging.Error)) do  # silence "parsing not implemented" warnings
        loadFMU(fmu_path(N))
    end
    fmu.executionConfig.assertOnError = true    # an FMU error aborts the run: never time an error path
    fmu.executionConfig.assertOnWarning = true
    md = fmu.modelDescription
    @assert providesDirectionalDerivatives(fmu) && providesAdjointDerivatives(fmu) && canGetSetFMUState(fmu)

    inst = FMIImport.fmi3InstantiateModelExchange!(fmu; instanceName="bench_$(N)", loggingOn=false)
    FMICore.fmi3EnterInitializationMode(inst, fmi3False, 0.0, 0.0, fmi3False, 0.0)
    FMICore.fmi3ExitInitializationMode(inst)

    balls = 1:N
    bb = BouncingBalls(N, fmu, inst, Csize_t(2N), Csize_t(N), zeros(Int32, N),
        interleave(vrs(md, ["h$i" for i in balls]), vrs(md, ["v$i" for i in balls])),
        interleave(vrs(md, ["der(h$i)" for i in balls]), vrs(md, ["der(v$i)" for i in balls])),
        vrs(md, ["event_indicator_ground$i" for i in balls]),
        interleave(vrs(md, ["pre(h$i)" for i in balls]), vrs(md, ["pre(v$i)" for i in balls])),
        vrs(md, ["e$i" for i in balls]),
        vrs(md, ["k$i" for i in balls]),
        vrs(md, ["bounce_count$i" for i in balls]),
        COUPLED ? vrs(md, ["spring_stiffness$i" for i in balls]) : UInt32[],
        vrs(md, ["time"])[1], vrs(md, ["nextEventTime"])[1], vrs(md, ["base_event_period"])[1])

    @assert bb.x_vr == md.stateValueReferences
    @assert bb.z_vr == md.eventIndicatorValueReferences

    update!(bb)
    to_ct!(bb)
    return bb
end

function Base.close(bb::BouncingBalls)
    FMIImport.fmi3FreeInstance!(bb.inst)
    with_logger(SimpleLogger(stderr, Logging.Error)) do
        unloadFMU(bb.fmu)
    end
    GC.gc()
end

# ---- mode handling (the Julia-side mode tracking of FMIImport is kept in sync manually where needed) --------

to_event!(bb) = FMICore.fmi3EnterEventMode(bb.inst, fmi3False, fmi3False, bb.roots, bb.nz, fmi3False)
to_ct!(bb) = FMICore.fmi3EnterContinuousTimeMode(bb.inst)
ensure_ct!(bb) = (bb.inst.state == EV && to_ct!(bb); nothing)

# event iteration: fmi3UpdateDiscreteStates until no further update is needed (stays in Event Mode)
function update!(bb)
    inst = bb.inst
    inst.discreteStatesNeedUpdate = fmi3True
    while inst.discreteStatesNeedUpdate == fmi3True
        FMICore.fmi3UpdateDiscreteStates(inst, inst._ptr_discreteStatesNeedUpdate, inst._ptr_terminateSimulation,
            inst._ptr_nominalsOfContinuousStatesChanged, inst._ptr_valuesOfContinuousStatesChanged,
            inst._ptr_nextEventTimeDefined, inst._ptr_nextEventTime)
    end
    return nothing
end
next_event_time(bb) = unsafe_load(bb.inst._ptr_nextEventTime)  # as returned by the last event iteration

# FMU-state snapshots (all snapshots in this suite are taken in Continuous-Time Mode); passing an existing
# snapshot to fmi3GetFMUState lets the FMU reuse its memory (allowed by FMI 3.0)
snapshot!(bb, s::Ref{FMICore.fmi3FMUState}) = (@assert bb.inst.state == CT; FMICore.fmi3GetFMUState!(bb.inst, s); nothing)
function restore!(bb, s::Ref{FMICore.fmi3FMUState})
    FMICore.fmi3SetFMUState(bb.inst, s[])
    bb.inst.state = CT   # fmi3SetFMUState does not update the Julia-side mode tracking
    return nothing
end
free!(bb, s::Ref{FMICore.fmi3FMUState}) = (s[] != C_NULL && FMICore.fmi3FreeFMUState(bb.inst, s); s[] = C_NULL; nothing)

"""
    reinitialize!(bb, x0, pvr, pval)

What an importer *without* get/set FMU state has to do to get back to a known (discrete) state: `fmi3Reset`,
initialization with the initial states `x0` (empty: start values) and the parameters `pvr .=> pval`, the initial
event iteration, and Continuous-Time Mode. `fmi3Reset` is called through FMICore's C wrapper: FMIImport's wrapper
warns unless the instance is terminated, although FMI 3.0 allows the reset in every state.
"""
const NO_X = Float64[]     # reinitialize! without initial states: start values
const NO_VR = UInt32[]     # reinitialize! without parameters
const NO_VAL = Float64[]

function reinitialize!(bb, x0, pvr, pval)
    st = FMICore.fmi3Reset(bb.fmu.cReset, bb.inst.addr)
    st == fmi3StatusOK || error("fmi3Reset failed with status $(st)")
    bb.inst.state = fmi3InstanceStateInstantiated
    FMICore.fmi3EnterInitializationMode(bb.inst, fmi3False, 0.0, 0.0, fmi3False, 0.0)
    isempty(x0) || setf!(bb, bb.x_vr, x0)
    isempty(pvr) || setf!(bb, pvr, pval)
    FMICore.fmi3ExitInitializationMode(bb.inst)
    update!(bb)
    to_ct!(bb)
    return nothing
end

"""
    simulate_to_event!(bb, x, dx, z) -> :state or :time

Explicit Euler with fixed step `DT` from the current FMU state (time 0, after `reinitialize!`) until the first
event: a state event is detected at the end of the step in which a ball is on / below the ground while falling
(the FMU's own condition), time events are hit exactly (the last step is shortened). The FMU is left in
Continuous-Time Mode right before the event, which is *not* handled yet. Deterministic: replaying it from the same
initial state reproduces x- bit by bit (used by the re-simulation workarounds).
"""
function simulate_to_event!(bb, x, dx, z; tmax=100.0)
    t = 0.0
    Tn = next_event_time(bb)
    getx!(bb, x)
    while t < tmax
        getdx!(bb, dx)
        h = Tn - t <= DT ? Tn - t : DT
        @. x += h * dx
        t = h == Tn - t ? Tn : t + h
        settime!(bb, t)
        setx!(bb, x)
        t >= Tn && return :time
        getz!(bb, z)
        for i in eachindex(z)
            (z[i] <= 0.0 && x[2i] < 0.0) && return :state
        end
    end
    error("no event within t = $(tmax)")
end

# ---- allocation free FMI call wrappers ---------------------------------------------------------

csize(a) = Csize_t(length(a))
setx!(bb, x) = FMICore.fmi3SetContinuousStates(bb.inst, x, bb.nx)
getx!(bb, x) = FMICore.fmi3GetContinuousStates!(bb.inst, x, bb.nx)
getdx!(bb, dx) = FMICore.fmi3GetContinuousStateDerivatives!(bb.inst, dx, bb.nx)
getz!(bb, z) = FMICore.fmi3GetEventIndicators!(bb.inst, z, bb.nz)
settime!(bb, t) = FMICore.fmi3SetTime(bb.inst, t)
getf!(bb, out, vr) = FMICore.fmi3GetFloat64!(bb.inst, vr, csize(vr), out, csize(out))
setf!(bb, vr, val) = FMICore.fmi3SetFloat64(bb.inst, vr, csize(vr), val, csize(val))
geti!(bb, out, vr) = FMICore.fmi3GetInt32!(bb.inst, vr, csize(vr), out, csize(out))
seti!(bb, vr, val) = FMICore.fmi3SetInt32(bb.inst, vr, csize(vr), val, csize(val))

# directional derivative J*v and adjoint derivative w'*J, J = d unknowns / d knowns. Plain FMI 3.0 functions
# (optional); LS-SA defines which unknowns / knowns they have to support.
jvp!(bb, out, unknowns, knowns, v) =
    FMICore.fmi3GetDirectionalDerivative!(bb.inst, unknowns, csize(unknowns), knowns, csize(knowns), v, csize(v), out, csize(out))
vjp!(bb, out, unknowns, knowns, w) =
    FMICore.fmi3GetAdjointDerivative!(bb.inst, unknowns, csize(unknowns), knowns, csize(knowns), w, csize(w), out, csize(out))

# ---- finite differences with coloring ("FMI3 + dependencies") ---------------------------------
# An importer that reads the `dependencies` of the ModelStructure knows which partial derivatives are structurally
# zero. Knowns (Jacobian columns) on which no unknown (row) depends in common can be perturbed in the same
# evaluation (Curtis, Powell & Reid 1974): every changed unknown then reacts to exactly one perturbed known.
# The coloring depends only on the FMU and the chosen unknowns / knowns, so an importer computes it once (e.g. when
# loading the FMU); it is not part of the timing.
struct ColumnColoring
    colors::Vector{Vector{Int}}  # knowns (column indices) perturbed together: one FMU evaluation per color
    rows::Vector{Vector{Int}}    # rows[j]: unknowns (row indices) that depend on known j (empty: zero column)
end

# declared dependencies (value references) of the given unknowns, as parsed by FMIImport; `nothing` for an unknown
# without `dependencies` attribute (then it may depend on all knowns)
function declared_dependencies(bb, unknown_vr)
    ms = bb.fmu.modelDescription.modelStructure
    entries = vcat(ms.outputs, ms.continuousStateDerivatives, ms.eventIndicators)
    return map(unknown_vr) do vr
        d = entries[findfirst(e -> e.index == vr, entries)]
        isnothing(d.dependencies) ? nothing : UInt32.(d.dependencies)
    end
end

# greedy column coloring: column j joins the first color none of whose columns shares a row with j
function ColumnColoring(deps, known_vr)
    rows = [[i for (i, d) in enumerate(deps) if isnothing(d) || vr in d] for vr in known_vr]
    colors = Vector{Int}[]
    occupied = BitVector[]   # rows already used by each color
    for j in eachindex(known_vr)
        isempty(rows[j]) && continue
        c = findfirst(o -> !any(view(o, rows[j])), occupied)
        if isnothing(c)
            push!(colors, Int[])
            push!(occupied, falses(length(deps)))
            c = length(colors)
        end
        push!(colors[c], j)
        occupied[c][rows[j]] .= true
    end
    return ColumnColoring(colors, rows)
end

# random continuous states: all balls in the air (no state event)
function gen_air!(rng, x)
    for i in 1:length(x)÷2
        x[2i-1] = 0.2 + 1.8 * rand(rng)
        x[2i] = 3.0 * randn(rng)
    end
    return x
end

# ------------------------------------------------------------------------------------------------
# methods, experiments and measurement
# ------------------------------------------------------------------------------------------------

"""
A way of computing a sensitivity product, and the FMU capability levels (`tiers`) for which it is the best option.
`prepare!()` (untimed) brings the FMU into the situation a running simulation would be in (states / time set,
nominal values known, nominal event handled, ...); `compute!()` (timed) is the *additional* work for the
sensitivity, including restoring what the simulation needs to continue. `observe()` (optional, untimed) returns
the result if `compute!` does not (e.g. a state that was set).
"""
struct Method{P,C,O}
    name::Symbol
    tiers::Vector{Symbol}
    desc::String
    prepare!::P
    compute!::C
    observe::O
end
Method(name, tiers, desc, prepare!, compute!; observe=nothing) = Method(name, tiers, desc, prepare!, compute!, observe)

const NaN3 = (NaN, NaN, NaN)

mutable struct Experiment
    name::String
    title::String
    methods::Vector{Symbol}
    tiers::Dict{Symbol,Vector{Symbol}}
    desc::Dict{Symbol,String}
    Ns::Vector{Int}
    t::Dict{Symbol,Vector{NTuple{3,Float64}}}        # (q25, median, q75) of the time per call [ms]; NaN: not feasible
    speedup::Dict{Symbol,Vector{NTuple{3,Float64}}}  # (q25, median, q75) of t_method / t_lssa (paired samples)
    err::Dict{Symbol,Vector{Float64}}                # max relative deviation from LS-SA in the gate
    evals::Dict{Symbol,Vector{Int}}
    samples::Vector{Int}
end
# the title names the coupled model (not added twice, e.g. when re-plotting from a CSV)
Experiment(name, title) = Experiment(name, endswith(title, COUPLING_TITLE) ? title : title * COUPLING_TITLE, Symbol[], Dict{Symbol,Vector{Symbol}}(), Dict{Symbol,String}(),
    Int[], Dict{Symbol,Vector{NTuple{3,Float64}}}(), Dict{Symbol,Vector{NTuple{3,Float64}}}(),
    Dict{Symbol,Vector{Float64}}(), Dict{Symbol,Vector{Int}}(), Int[])

function register!(exp::Experiment, methods)
    if isempty(exp.methods)
        for m in methods
            push!(exp.methods, m.name)
            exp.tiers[m.name] = m.tiers
            exp.desc[m.name] = m.desc
            exp.t[m.name] = NTuple{3,Float64}[]
            exp.speedup[m.name] = NTuple{3,Float64}[]
            exp.err[m.name] = Float64[]
            exp.evals[m.name] = Int[]
        end
    end
    @assert [m.name for m in methods] == exp.methods
end

result(m::Method) = (m.prepare!(); r = m.compute!(); m.observe === nothing ? copy(r) : copy(m.observe()))

# function barrier: the loop is compiled for the concrete closure type
@noinline function timed(f::F, evals::Int) where {F}
    t0 = time_ns()
    for _ in 1:evals
        f()
    end
    return (time_ns() - t0) / evals
end
@noinline allocated(m::Method) = (m.prepare!(); m.compute!(); m.prepare!(); @allocated m.compute!())

relerr(r, ref) = maximum(abs.(r .- ref)) / max(maximum(abs.(ref)), floatmin())

"""
    measure!(exp, N, methods, gen!; rtol, atol)

1. feasibility: a method needing more than `MAX_CALL_SECONDS` per call is reported as not feasible for this N (and,
   without being called, for all larger N),
2. correctness gate: every method must match LS-SA (`methods[1]`) on `GATE_POINTS` random points, else error,
3. interleaved, paired timing: per round one random scenario (`gen!(rng)`), all methods in shuffled order.
"""
function measure!(exp::Experiment, N, methods::Vector{<:Method}, gen!::Function; rtol=1e-5, atol=1e-6)
    register!(exp, methods)
    @assert :lssa in first(methods).tiers
    rng = Xoshiro(N)
    println(@sprintf("\n-> %s, N = %d", exp.name, N))

    # ---- feasibility (one warm-up call per method) ----------------------------------------------
    # A method that was not feasible at a smaller N is not feasible at this N either (its cost grows with N): its
    # call, which can take hours (e.g. re-simulation of densely coupled balls), is skipped.
    gen!(rng)
    was_infeasible(m) = !isempty(exp.t[m.name]) && isnan(last(exp.t[m.name])[2])
    feasible = map(methods) do m
        !(:lssa in m.tiers) && was_infeasible(m) && return false
        m.prepare!()
        t = @elapsed m.compute!()
        t <= MAX_CALL_SECONDS || :lssa in m.tiers
    end
    active = findall(feasible)

    # ---- correctness gate -----------------------------------------------------------------------
    errs = zeros(length(methods))
    for _ in 1:GATE_POINTS
        gen!(rng)
        ref = result(methods[1])
        for k in active[2:end]
            m = methods[k]
            r = result(m)
            dev = maximum(abs.(r .- ref))
            ok = size(r) == size(ref) && dev <= rtol * maximum(abs.(ref)) + atol
            ok || error("Correctness gate failed for $(exp.name), N = $N, method $(m.name): " *
                        "max deviation $(dev) from LS-SA\n  LS-SA:  $(first(ref, 6))\n  $(m.name): $(first(r, 6))")
            errs[k] = max(errs[k], relerr(r, ref))
        end
    end

    # ---- allocations (Julia side) and evals calibration ------------------------------------------
    evals = ones(Int, length(methods))
    for k in active
        m = methods[k]
        a = allocated(m)
        a == 0 || @warn "$(m.name) allocates $(a) bytes per call"
        m.prepare!()
        t = minimum(timed(m.compute!, 1) for _ in 1:3) * 1e-9
        evals[k] = clamp(ceil(Int, TARGET_SAMPLE_TIME / max(t, 1e-9)), 1, MAX_EVALS)
    end

    # ---- interleaved, paired timing --------------------------------------------------------------
    times = [Float64[] for _ in methods]
    order = copy(active)
    GC.gc()
    deadline = time() + SECONDS
    for s in 1:SAMPLES
        gen!(rng)
        shuffle!(rng, order)
        for k in order
            methods[k].prepare!()
            push!(times[k], timed(methods[k].compute!, evals[k]) * 1e-6)  # [ms]
        end
        (s >= MIN_SAMPLES && time() > deadline) && break
    end

    q(v) = (quantile(v, 0.25), median(v), quantile(v, 0.75))
    push!(exp.Ns, N)
    push!(exp.samples, length(times[1]))
    for (k, m) in enumerate(methods)
        if k in active
            push!(exp.t[m.name], q(times[k]))
            push!(exp.speedup[m.name], q(times[k] ./ times[1]))
        else
            push!(exp.t[m.name], NaN3)
            push!(exp.speedup[m.name], NaN3)
        end
        push!(exp.err[m.name], k in active ? errs[k] : NaN)
        push!(exp.evals[m.name], evals[k])
        tm = exp.t[m.name][end]
        println(k in active ?
                @sprintf("   %-10s %12.3f µs  (IQR %.3f-%.3f)  x%-9.1f max rel. deviation %.1e  [%d evals, %d samples]",
                    m.name, 1e3 * tm[2], 1e3 * tm[1], 1e3 * tm[3], exp.speedup[m.name][end][2], errs[k], evals[k], length(times[k])) :
                @sprintf("   %-10s not feasible (> %.0f s per call)", m.name, MAX_CALL_SECONDS))
    end
    return nothing
end

# ------------------------------------------------------------------------------------------------
# export
# ------------------------------------------------------------------------------------------------

function save_csv(exp::Experiment)
    mkpath(RESULTS_DIR)
    open(joinpath(RESULTS_DIR, "$(exp.name).csv"), "w") do io
        println(io, "# ", exp.title)
        println(io, "# FMU: LSSAReferenceFMUs/NBouncingBalls $(FMU_VERSION)", isempty(FMU_DIR) ? "" : " from $(FMU_DIR)")
        println(io, "# Julia $(VERSION), $(Sys.cpu_info()[1].model), $(Sys.KERNEL), $(now())")
        println(io, "# time per call [ms] (q25, median, q75); speedup = t_method / t_lssa of paired samples; NaN: not feasible")
        println(io, "# tiers: FMU capability levels the method is the best option for (none, dep, state, deriv, both, lssa)")
        println(io, "N,method,tiers,description,t_q25_ms,t_median_ms,t_q75_ms,speedup_q25,speedup_median,speedup_q75,max_rel_deviation,evals,samples")
        for (i, N) in enumerate(exp.Ns), m in exp.methods
            @assert !occursin(',', exp.desc[m])
            println(io, join((N, m, join(exp.tiers[m], "|"), exp.desc[m], exp.t[m][i]..., exp.speedup[m][i]...,
                exp.err[m][i], exp.evals[m][i], exp.samples[i]), ","))
        end
    end
end

const SUPERSCRIPT = Dict(zip("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
function fmt_num(v)
    v >= 1e4 && return "10" * map(c -> SUPERSCRIPT[c], string(round(Int, log10(v))))
    v >= 1 && return string(round(Int, v))
    return string(round(v; sigdigits=1))
end
fmt_time_us(v) = v >= 1000 ? fmt_num(v / 1000) * " ms" : fmt_num(v) * " µs"

# readable ticks for a log axis covering [lo, hi]: 1-2-5 steps for narrow ranges, decades otherwise
function logticks(lo, hi, fmt)
    lo, hi = lo / 1.25, hi * 1.25
    dlo, dhi = floor(Int, log10(lo)), ceil(Int, log10(hi))
    steps = dhi - dlo <= 3 ? (1, 2, 5) : (1,)
    ticks = [m * 10.0^d for d in dlo:dhi for m in steps if lo <= m * 10.0^d <= hi]
    return (lo, hi), (ticks, fmt.(ticks))
end

finite(v) = filter(isfinite, v)

function plot_experiment(exp::Experiment)
    common = (xaxis=:log10, xlabel="N (number of balls)", grid=true, gridalpha=0.15, minorgrid=false,
        framestyle=:box, legendfontsize=8, guidefontsize=10, tickfontsize=8, titlefontsize=10,
        xticks=(exp.Ns, string.(exp.Ns)))
    series = (linewidth=2, markersize=5, markerstrokewidth=0, fillalpha=0.15)
    band(q) = (med = getindex.(q, 2); (med, (med .- getindex.(q, 1), getindex.(q, 3) .- med)))

    # time per call, in µs (stored in ms); not feasible points are NaN (gaps)
    tq = Dict(m => [1e3 .* q for q in exp.t[m]] for m in exp.methods)
    allt = finite(reduce(vcat, [vcat(getindex.(tq[m], 1), getindex.(tq[m], 3)) for m in exp.methods]))
    ylim1, yticks1 = logticks(minimum(allt), maximum(allt), fmt_time_us)
    p1 = plot(; common..., yaxis=:log10, ylims=ylim1, yticks=yticks1, ylabel="time per call",
        title="marginal cost per call (median, IQR band)", legend=:outerbottom, bottom_margin=2Plots.mm)
    # legend sorted by feature set, most features (LS-SA) first, the same order in every plot
    order = sort(exp.methods; by=m -> -findfirst(==(lowest_tier(exp.tiers[m])), TIER_ORDER))
    for m in order
        med, rib = band(tq[m])
        plot!(p1, exp.Ns, med; ribbon=rib, label=tier_label(exp.tiers[m], exp.desc[m]), series..., tier_style(exp.tiers[m])...)
    end

    # paired speedups (one legend for both panels: same curves, same styles)
    wa = filter(!=(:lssa), order)
    alls = finite(reduce(vcat, [vcat(getindex.(exp.speedup[m], 1), getindex.(exp.speedup[m], 3)) for m in wa]))
    ylim2, yticks2 = logticks(min(minimum(alls), 1.0), max(maximum(alls), 1.0), v -> fmt_num(v) * "×")
    p2 = plot(; common..., yaxis=:log10, ylims=ylim2, yticks=yticks2, ylabel="t(method) / t(LS-SA)",
        title="speedup of LS-SA (paired samples; above 1×: LS-SA faster)", legend=false)
    hline!(p2, [1.0]; color=:gray, linewidth=1, linestyle=:dash, label=nothing)
    for m in wa
        med, rib = band(exp.speedup[m])
        plot!(p2, exp.Ns, med; ribbon=rib, label=nothing, series..., tier_style(exp.tiers[m])...)
    end

    p = plot(p1, p2; layout=grid(2, 1; heights=[0.56, 0.44]), size=(760, 1000), plot_title=exp.title,
        plot_titlefontsize=11, background_color=:white, left_margin=5Plots.mm)
    mkpath(IMG_DIR)
    savefig(p, joinpath(IMG_DIR, "$(exp.name).svg"))
    return p
end

finish(exps) = foreach(e -> (save_csv(e); plot_experiment(e)), values(exps))
