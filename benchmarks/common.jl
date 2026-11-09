# TODO Licencing!

using FMI, FMIImport, FMICore, FMIZoo
using Plots, BenchmarkTools, Statistics, Random

const MAX_SAMPLES = 1_000
const MAX_SECONDS = 1_000 # 10

const LOWER_QUANTILE = 0.25
const UPPER_QUANTILE = 0.75

const FD_STEP = 1e-6

const START_VR = 100
const VARS_PER_BALL = 12

const OFF_H = 0
const OFF_V = 2
const OFF_EVENT = 11
const OFF_DER_H = 1
const OFF_DISCRETE = 7 # Bounce Count
const OFF_E = 4 # elastizität
const OFF_PRE_V = 9

const VR_TIME = 0
const VR_NEXT_EVENT_TIME = 5

const ball_counts = [1, 3, 10, 30, 100, 300, 1000] # [1, 10, 100, 1000]

mutable struct Experiment

    name::String

    meds_lssa::Vector{Float64}
    qls_lssa::Vector{Float64}
    qus_lssa::Vector{Float64}

    meds_wa::Vector{Float64}
    qls_wa::Vector{Float64}
    qus_wa::Vector{Float64}

    meds_su::Vector{Float64}
    qls_su::Vector{Float64}
    qus_su::Vector{Float64}

    function Experiment(name::String)
        inst = new()

        inst.name = name

        inst.meds_lssa = Float64[]
        inst.qls_lssa = Float64[]
        inst.qus_lssa = Float64[]

        inst.meds_wa = Float64[]
        inst.qls_wa = Float64[]
        inst.qus_wa = Float64[]

        inst.meds_su = Float64[]
        inst.qls_su = Float64[]
        inst.qus_su = Float64[]

        return inst
    end
end

function run_benchmark(exp::Experiment, f_lssa, f_wa, N)

    # LSSA 

    k = Ref(0)

    println("\n-> Run Benchmark $(exp.name) for $N balls, LS-SA")
    b = @benchmark $f_lssa(x) setup=(x = rand(Xoshiro($k[] += 1), $N*2)) evals=1 samples=MAX_SAMPLES seconds=MAX_SECONDS

    ts_lssa = b.times ./ 1e6
    med_lssa = median(ts_lssa)
    ql_lssa = quantile(ts_lssa, LOWER_QUANTILE)
    qu_lssa = quantile(ts_lssa, UPPER_QUANTILE)

    push!(exp.meds_lssa, med_lssa)
    push!(exp.qls_lssa, ql_lssa)
    push!(exp.qus_lssa, qu_lssa)

    # WorkAround 

    k = Ref(0)

    println("\n-> Run Benchmark $(exp.name) for $N balls, workaround")
    b = @benchmark $f_wa(x) setup=(x = rand(Xoshiro($k[] += 1), $N*2)) evals=1 samples=MAX_SAMPLES seconds=MAX_SECONDS

    ts_wa = b.times ./ 1e6
    med_wa = median(ts_wa)
    ql_wa = quantile(ts_wa, LOWER_QUANTILE)
    qu_wa = quantile(ts_wa, UPPER_QUANTILE)

    push!(exp.meds_wa, med_wa)
    push!(exp.qls_wa, ql_wa)
    push!(exp.qus_wa, qu_wa)

    # Speed up

    len = min(length(ts_wa), length(ts_lssa))
    sas = ts_wa[1:len] ./ ts_lssa[1:len]
    med_su = median(sas)
    ql_su = quantile(sas, LOWER_QUANTILE)
    qu_su = quantile(sas, UPPER_QUANTILE)

    push!(exp.meds_su, med_su)
    push!(exp.qls_su, ql_su)
    push!(exp.qus_su, qu_su)

    return nothing
end

function plot_and_save(exp::Experiment)

    p1 = plot(
        xaxis=:log10, yaxis=:log10,
        #title="Cost of computing a single Sensitivity Value (Section 4.1)",
        xlabel="N (system size)",
        ylabel="computation time [ms]",
        legend=:topleft, grid=true, minorgrid=true, dpi=300
    )

    plot!(p1, ball_counts, exp.meds_wa, ribbon=(exp.meds_wa .- exp.qls_wa, exp.qus_wa .- exp.meds_wa), fillalpha=0.3, marker=:square, linewidth=2, color=:red, label="FMI")
    plot!(p1, ball_counts, exp.meds_lssa, ribbon=(exp.meds_lssa .- exp.qls_lssa, exp.qus_lssa .- exp.meds_lssa), fillalpha=0.3, marker=:circle, linewidth=2, color=:blue, label="FMI LS-SA")

    p2 = plot(
        xaxis=:log10, #yaxis=:log10, 
        #title="Performance Speedup Factor",
        xlabel="N (system size)",
        ylabel="speedup",
        legend=:none, grid=true, minorgrid=true
    )
    plot!(p2, ball_counts, exp.meds_su, ribbon=(exp.meds_su .- exp.qls_su, exp.qus_su .- exp.meds_su), marker=:diamond, linewidth=2, color=:green, label="Speedup Factor (x-times faster)")

    p_final = plot(p1, p2, layout=(2, 1), size=(700, 1100), dpi=300)

    display(p_final)

    savefig(p_final, joinpath(@__DIR__, "img", "$(exp.name).svg"))
end

function setupBouncingBall(N)
    fmu_name = "NBouncingBalls_$(N).fmu" # mit .fmu für test
    # Test Zwecke
    #fmu_folder = "C:/Users/lilli/Documents/Studium/UniJob/Bouncing Ball/Reference-FMUs-main/TestTimeXMLn/fmus_bench" 
    #fmu_path = joinpath(fmu_folder, fmu_name)
    #fmu = loadFMU(fmu_path)

    fmu = loadFMU(fmu_name, "LSSAReferenceFMUs", "0.1.0", "3.0")
    fmu.logLevel = 4
    inst = FMIImport.fmi3InstantiateModelExchange!(fmu; instanceName="Bench_$(N)", loggingOn=false)
    FMICore.fmi3EnterInitializationMode(inst, fmi3False, 0.0, 0.0, fmi3False, 0.0)
    FMICore.fmi3ExitInitializationMode(inst)

    return fmu, inst
end

function setupContinuousTimeMode(inst)
    inst.discreteStatesNeedUpdate = FMICore.fmi3True
    while inst.discreteStatesNeedUpdate == FMICore.fmi3True
        FMICore.fmi3UpdateDiscreteStates(
            inst, inst._ptr_discreteStatesNeedUpdate, inst._ptr_terminateSimulation,
            inst._ptr_nominalsOfContinuousStatesChanged, inst._ptr_valuesOfContinuousStatesChanged,
            inst._ptr_nextEventTimeDefined, inst._ptr_nextEventTime
        )
    end
    FMICore.fmi3EnterContinuousTimeMode(inst; soft=true)
end

function cleanup(fmu, inst)
    FMIImport.fmi3FreeInstance!(inst)
    unloadFMU(fmu)
    GC.gc()

    return nothing
end