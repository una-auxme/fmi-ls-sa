using FMI, FMIImport, FMICore, FMIZoo
using Plots, BenchmarkTools

# 1. Bench LSSA immer langsamer wie Workaround -> "realistischeren Weg simulieren", 
# anstatt gar nichts zu ändern Bounce Count = 7 und mit timen wie lange man braucht diesen state zu erreichen im Workaround

const START_VR = 100
const VARS_PER_BALL = 12

const OFF_H = 0
const OFF_V = 2
const OFF_DISCRETE = 7 # Bounce Count

const TARGET_BOUNCES = Int32(7) 

ball_counts = [1, 10, 100, 1000] 

results_lssa = Float64[]
results_workaround = Float64[]

for N in ball_counts
    fmu_name = "NBouncingBalls_$(N)"
    loadFMU(fmu_name, "LSSAReferenceFMUs", "0.1.0", "3.0")

    println("\n-> Benchmarke Real ML-Initialization: $fmu_name (N=$N)")

    if !isfile(fmu_path)
        println("FEHLER: Datei nicht gefunden: $fmu_path")
        continue
    end

    fmu = loadFMU(fmu_path)
    inst = FMIImport.fmi3InstantiateModelExchange!(fmu; instanceName="Bench_$(N)", loggingOn=false)

    nx = Csize_t(2 * N)
    target_idx = 2 * N 
    d_vrs = UInt32[START_VR + (i - 1) * VARS_PER_BALL + OFF_DISCRETE for i in 1:N]
    
    x_base = zeros(Float64, nx)
    
    d_base_target = fill(TARGET_BOUNCES, N)

    print("1. Workaround (Reset -> Simulate -> GetState): ")

    state_ref = Ref{FMICore.fmi3FMUState}(C_NULL)
    rootsFound = zeros(Int32, N)
    n_events = Csize_t(N)
    x_res = zeros(Float64, nx)

    FMICore.fmi3EnterInitializationMode(inst, FMICore.fmi3False, 0.0, 0.0, FMICore.fmi3False, 0.0)
    FMICore.fmi3ExitInitializationMode(inst)
    FMICore.fmi3EnterContinuousTimeMode(inst; soft=true)
    FMICore.fmi3Terminate(inst) 

    t_workaround = @belapsed begin
        current_time = 0.0
        step_size = 0.05
        current_bounces = zeros(Int32, $N)

        # währenddessen simulieren lassen
        while current_bounces[1] < TARGET_BOUNCES && current_time < 10.0
            current_time += step_size
            FMICore.fmi3SetTime($inst, current_time)
            FMICore.fmi3GetInt32!($inst, $d_vrs, Csize_t($N), current_bounces, Csize_t($N))
        end

        FMICore.fmi3GetContinuousStates!($inst, $x_res, $nx)
        dummy_val = $x_res[$target_idx]

        FMICore.fmi3GetFMUState!($inst, $state_ref)
        FMICore.fmi3FreeFMUState($inst, $state_ref)
        $state_ref[] = C_NULL
        
    # Setup damit das nicht unnötig mit getimed wird    
    end setup=(
        FMICore.fmi3Reset($inst);
        FMICore.fmi3EnterInitializationMode($inst, FMICore.fmi3False, 0.0, 0.0, FMICore.fmi3False, 0.0);
        FMICore.fmi3ExitInitializationMode($inst);
        FMICore.fmi3EnterContinuousTimeMode($inst; soft=true)
    ) teardown=(
        FMICore.fmi3Terminate($inst)
    ) evals=1
    
    push!(results_workaround, t_workaround)
    println("$(round(t_workaround * 1000, digits=6)) ms")


    print("2. LS-SA (Direct Variable Set):      ")

    t_lssa = @belapsed begin
        FMICore.fmi3EnterEventMode($inst, FMICore.fmi3False, FMICore.fmi3False, $rootsFound, $n_events, FMICore.fmi3False; soft=true)
        
        FMICore.fmi3SetInt32($inst, $d_vrs, Csize_t($N), $d_base_target, Csize_t($N))

        $inst.discreteStatesNeedUpdate = FMICore.fmi3True
        while $inst.discreteStatesNeedUpdate == FMICore.fmi3True
            FMICore.fmi3UpdateDiscreteStates(
                $inst, $inst._ptr_discreteStatesNeedUpdate, $inst._ptr_terminateSimulation,
                $inst._ptr_nominalsOfContinuousStatesChanged, $inst._ptr_valuesOfContinuousStatesChanged,
                $inst._ptr_nextEventTimeDefined, $inst._ptr_nextEventTime
            )
        end

        FMICore.fmi3EnterContinuousTimeMode($inst; soft=true)
        FMICore.fmi3SetContinuousStates($inst, $x_base, $nx)

        FMICore.fmi3GetContinuousStates!($inst, $x_res, $nx)
        dummy_val = $x_res[$target_idx]
    end

    push!(results_lssa, t_lssa)
    println("$(round(t_lssa * 1000, digits=6)) ms")

    FMIImport.fmi3FreeInstance!(inst)
    GC.gc()
end


speedup_factors = results_workaround ./ results_lssa

p1 = plot(
    xaxis=:log10, #yaxis=:log10,
    title="Cost of Get/Set Discrete State (Section 4.6)",
    xlabel="System Size (N)",
    ylabel="Computation Time (Seconds)",
    legend=:topleft, grid=true, minorgrid=true, dpi=300
)
plot!(p1, ball_counts, results_workaround, marker=:square, linewidth=2, color=:red, label="Workaround")
plot!(p1, ball_counts, results_lssa, marker=:circle, linewidth=2, color=:blue, label="LS-SA")

p2 = plot(
    xaxis=:log10,
    title="Performance Speedup Factor",
    xlabel="System Size (N)",
    ylabel="Speedup (Workaround / LS-SA)",
    legend=:topleft, grid=true, minorgrid=true
)
plot!(p2, ball_counts, speedup_factors, marker=:diamond, linewidth=2, color=:green, label="Speedup Factor")

p_final = plot(p1, p2, layout=(2, 1), size=(700, 800), dpi=300)
display(p_final)
savefig(p_final, "benchmarks/bench_img/6_benchmark_discrete_state_get_set.png")
