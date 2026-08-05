using FMI, FMIImport, FMICore, FMIZoo
using Plots, BenchmarkTools

const START_VR = 100
const VARS_PER_BALL = 12

const OFF_H = 0
const OFF_V = 2
const OFF_E = 4 # elastizität

ball_counts = [1, 10, 100, 1000] 

results_lssa = Float64[]
results_workaround = Float64[]

for N in ball_counts
    fmu_name = "NBouncingBalls_$(N)"
    loadFMU(fmu_name, "LSSAReferenceFMUs", "0.1.0", "3.0")

    println("\n-> Benchmarke Parameter Sensitivities (Abschnitt 4.5): $fmu_name (N=$N)")

    if !isfile(fmu_path)
        println("FEHLER: Datei nicht gefunden: $fmu_path")
        continue
    end

    fmu = loadFMU(fmu_path)
    inst = FMIImport.fmi3InstantiateModelExchange!(fmu; instanceName="Bench_$(N)", loggingOn=false)

    FMICore.fmi3EnterInitializationMode(inst, fmi3False, 0.0, 0.0, fmi3False, 0.0)
    FMICore.fmi3ExitInitializationMode(inst)

    # In continuous mode wechseln
    inst.discreteStatesNeedUpdate = FMICore.fmi3True
    while inst.discreteStatesNeedUpdate == FMICore.fmi3True
        FMICore.fmi3UpdateDiscreteStates(
            inst,
            inst._ptr_discreteStatesNeedUpdate,
            inst._ptr_terminateSimulation,
            inst._ptr_nominalsOfContinuousStatesChanged,
            inst._ptr_valuesOfContinuousStatesChanged,
            inst._ptr_nextEventTimeDefined,
            inst._ptr_nextEventTime
        )
    end
    FMICore.fmi3EnterContinuousTimeMode(inst; soft=true)

    nx = Csize_t(2 * N)
    target_idx = 2 * N

    unk_vr = zeros(UInt32, 2 * N)
    for i in 1:N
        unk_vr[2*i-1] = START_VR + (i - 1) * VARS_PER_BALL + OFF_H + 1
        unk_vr[2*i] = START_VR + (i - 1) * VARS_PER_BALL + OFF_V + 1
    end

    kn_vr = UInt32[START_VR + (i - 1) * VARS_PER_BALL + OFF_E for i in 1:N]
    dx_base = zeros(Float64, nx)
    FMICore.fmi3GetContinuousStateDerivatives!(inst, dx_base, nx)

    print("1. Workaround (Zentrale Differenzen): ")

    dx_res = zeros(Float64, nx)
    p_val = Float64[0.0]

    rootsFound = zeros(Int32, N)
    n_events = Csize_t(N)

    state_ref = Ref{FMICore.fmi3FMUState}(C_NULL)

    t_workaround = @belapsed begin
        FMICore.fmi3GetFMUState!($inst, $state_ref)

        for j in 1:($N)
            # Zurück
            FMICore.fmi3SetFMUState($inst, $state_ref[])
            FMICore.fmi3GetFloat64!($inst, [$kn_vr[j]], Csize_t(1), $p_val, Csize_t(1))
            FMICore.fmi3EnterEventMode($inst, fmi3True, fmi3False, $rootsFound, $n_events, fmi3False; soft=true)
            
            $p_val[1] -= 1e-8 
            FMICore.fmi3SetFloat64($inst, [$kn_vr[j]], Csize_t(1), $p_val, Csize_t(1))
            
            $inst.discreteStatesNeedUpdate = FMICore.fmi3True
            while $inst.discreteStatesNeedUpdate == FMICore.fmi3True
                FMICore.fmi3UpdateDiscreteStates($inst, $inst._ptr_discreteStatesNeedUpdate, $inst._ptr_terminateSimulation, $inst._ptr_nominalsOfContinuousStatesChanged, $inst._ptr_valuesOfContinuousStatesChanged, $inst._ptr_nextEventTimeDefined, $inst._ptr_nextEventTime)
            end
            FMICore.fmi3EnterContinuousTimeMode($inst; soft=true)
            FMICore.fmi3GetContinuousStateDerivatives!($inst, $dx_res, $nx)
            
            val_back = $dx_res[$target_idx]
            
            # Vor
            FMICore.fmi3SetFMUState($inst, $state_ref[])
            FMICore.fmi3GetFloat64!($inst, [$kn_vr[j]], Csize_t(1), $p_val, Csize_t(1))
            FMICore.fmi3EnterEventMode($inst, fmi3True, fmi3False, $rootsFound, $n_events, fmi3False; soft=true)
            
            $p_val[1] += 1e-8 
            FMICore.fmi3SetFloat64($inst, [$kn_vr[j]], Csize_t(1), $p_val, Csize_t(1))
            
            $inst.discreteStatesNeedUpdate = FMICore.fmi3True
            while $inst.discreteStatesNeedUpdate == FMICore.fmi3True
                FMICore.fmi3UpdateDiscreteStates($inst, $inst._ptr_discreteStatesNeedUpdate, $inst._ptr_terminateSimulation, $inst._ptr_nominalsOfContinuousStatesChanged, $inst._ptr_valuesOfContinuousStatesChanged, $inst._ptr_nextEventTimeDefined, $inst._ptr_nextEventTime)
            end
            FMICore.fmi3EnterContinuousTimeMode($inst; soft=true)
            FMICore.fmi3GetContinuousStateDerivatives!($inst, $dx_res, $nx)
            
            val_for = $dx_res[$target_idx]

            dummy_val = (val_for - val_back) / 2e-8

            FMICore.fmi3SetFMUState($inst, $state_ref[])
        end

        FMICore.fmi3FreeFMUState($inst, $state_ref)
        $state_ref[] = C_NULL
    end

    push!(results_workaround, t_workaround)
    println("$(round(t_workaround * 1000, digits=6)) ms")

    # Wert für Plot ausrechnen
    j_target = N
    FMICore.fmi3GetFMUState!(inst, state_ref)
    p_val_exact = Float64[0.0]
    
    # Zurück
    FMICore.fmi3SetFMUState(inst, state_ref[])
    FMICore.fmi3GetFloat64!(inst, [kn_vr[j_target]], Csize_t(1), p_val_exact, Csize_t(1))
    FMICore.fmi3EnterEventMode(inst, fmi3True, fmi3False, rootsFound, n_events, fmi3False; soft=true)
    p_val_exact[1] -= 1e-8
    FMICore.fmi3SetFloat64(inst, [kn_vr[j_target]], Csize_t(1), p_val_exact, Csize_t(1))
    inst.discreteStatesNeedUpdate = FMICore.fmi3True
    while inst.discreteStatesNeedUpdate == FMICore.fmi3True
        FMICore.fmi3UpdateDiscreteStates(inst, inst._ptr_discreteStatesNeedUpdate, inst._ptr_terminateSimulation, inst._ptr_nominalsOfContinuousStatesChanged, inst._ptr_valuesOfContinuousStatesChanged, inst._ptr_nextEventTimeDefined, inst._ptr_nextEventTime)
    end
    FMICore.fmi3EnterContinuousTimeMode(inst; soft=true)
    FMICore.fmi3GetContinuousStateDerivatives!(inst, dx_res, nx)
    val_back_fd = dx_res[target_idx]

    # Vor
    FMICore.fmi3SetFMUState(inst, state_ref[])
    FMICore.fmi3GetFloat64!(inst, [kn_vr[j_target]], Csize_t(1), p_val_exact, Csize_t(1))
    FMICore.fmi3EnterEventMode(inst, fmi3True, fmi3False, rootsFound, n_events, fmi3False; soft=true)
    p_val_exact[1] += 1e-8
    FMICore.fmi3SetFloat64(inst, [kn_vr[j_target]], Csize_t(1), p_val_exact, Csize_t(1))
    inst.discreteStatesNeedUpdate = FMICore.fmi3True
    while inst.discreteStatesNeedUpdate == FMICore.fmi3True
        FMICore.fmi3UpdateDiscreteStates(inst, inst._ptr_discreteStatesNeedUpdate, inst._ptr_terminateSimulation, inst._ptr_nominalsOfContinuousStatesChanged, inst._ptr_valuesOfContinuousStatesChanged, inst._ptr_nextEventTimeDefined, inst._ptr_nextEventTime)
    end
    FMICore.fmi3EnterContinuousTimeMode(inst; soft=true)
    FMICore.fmi3GetContinuousStateDerivatives!(inst, dx_res, nx)
    val_for_fd = dx_res[target_idx]

    val_fd = (val_for_fd - val_back_fd) / 2e-8

    FMICore.fmi3FreeFMUState(inst, state_ref)
    state_ref[] = C_NULL

    # lssa benchmark
    print("2. LS-SA:")

    seed_arr = Float64[1.0]
    sens_arr = zeros(Float64, nx)
    kn_arr = UInt32[0]

    t_lssa = @belapsed begin
        for j in 1:($N)
            $kn_arr[1] = $kn_vr[j]
            FMICore.fmi3GetDirectionalDerivative!($inst, $unk_vr, $nx, $kn_arr, Csize_t(1), $seed_arr, Csize_t(1), $sens_arr, $nx)
            dummy_val = $sens_arr[$target_idx]
        end
    end

    kn_arr[1] = kn_vr[j_target]
    FMICore.fmi3GetDirectionalDerivative!(inst, unk_vr, nx, kn_arr, Csize_t(1), seed_arr, Csize_t(1), sens_arr, nx)
    val_lssa = sens_arr[target_idx]

    push!(results_lssa, t_lssa)
    println("$(round(t_lssa * 1000, digits=6)) ms")

    FMIImport.fmi3FreeInstance!(inst)
    GC.gc()
end

speedup_factors = results_workaround ./ results_lssa

p1 = plot(
    xaxis=:log10, #yaxis=:log10,
    title="Cost of Parameter Sensitivities (Section 4.5)",
    xlabel="System Size (N)",
    ylabel="Computation Time (Seconds)",
    legend=:topleft, grid=true, minorgrid=true, dpi=300
)

plot!(p1, ball_counts, results_workaround, marker=:square, linewidth=2, color=:red, label="Workaround")
plot!(p1, ball_counts, results_lssa, marker=:circle, linewidth=2, color=:blue, label="LS-SA")

p2 = plot(
    xaxis=:log10, #yaxis=:log10,
    title="Performance Speedup Factor",
    xlabel="System Size (N)",
    ylabel="Speedup (Workaround / LS-SA)",
    legend=:topleft, grid=true, minorgrid=true
)
plot!(p2, ball_counts, speedup_factors, marker=:diamond, linewidth=2, color=:green, label="Speedup Factor")

p_final = plot(p1, p2, layout=(2, 1), size=(700, 1100), dpi=300)
display(p_final)
savefig(p_final, "benchmarks/bench_img/5_benchmark_parameter.png")
