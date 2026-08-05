using FMI, FMIImport, FMICore, FMIZoo
using Plots, BenchmarkTools

const START_VR = 100
const VARS_PER_BALL = 12
const OFF_H = 0
const OFF_V = 2
const VR_NEXT_EVENT_TIME = 5

ball_counts = [1, 10, 100, 1000] 

results_lssa = Float64[]
results_workaround = Float64[]

for N in ball_counts
    fmu_name = "NBouncingBalls_$(N)"
    loadFMU(fmu_name, "LSSAReferenceFMUs", "0.1.0", "3.0")

    println("\n-> Benchmarke Event Time (Abschnitt 4.4): $fmu_name (N=$N)")

    if !isfile(fmu_path)
        println("FEHLER: Datei nicht gefunden: $fmu_path")
        continue
    end

    fmu = loadFMU(fmu_path)
    inst = FMIImport.fmi3InstantiateModelExchange!(fmu; instanceName="Bench_$(N)", loggingOn=false)

    nx = Csize_t(2 * N)

    FMICore.fmi3EnterInitializationMode(inst, fmi3False, 0.0, 0.0, fmi3False, 0.0)
    FMICore.fmi3ExitInitializationMode(inst)

    # In continuous mode wechseln
    inst.discreteStatesNeedUpdate = FMICore.fmi3True
    while inst.discreteStatesNeedUpdate == FMICore.fmi3True
        FMICore.fmi3UpdateDiscreteStates(
            inst, inst._ptr_discreteStatesNeedUpdate, inst._ptr_terminateSimulation,
            inst._ptr_nominalsOfContinuousStatesChanged, inst._ptr_valuesOfContinuousStatesChanged,
            inst._ptr_nextEventTimeDefined, inst._ptr_nextEventTime
        )
    end
    FMICore.fmi3EnterContinuousTimeMode(inst; soft=true)

    t_next_base = 0.0
    if unsafe_load(inst._ptr_nextEventTimeDefined) == FMICore.fmi3True
        t_next_base = unsafe_load(inst._ptr_nextEventTime)
    end

    # workaround benchmark
    print("1. Workaround (Zentrale Differenzen): ")

    x_base = zeros(Float64, nx)
    x_pert = zeros(Float64, nx)
    FMICore.fmi3GetContinuousStates!(inst, x_base, nx)

    state_ref = Ref{FMICore.fmi3FMUState}(C_NULL)
    rootsFound = zeros(Int32, N)
    n_events = Csize_t(N)

    t_workaround = @belapsed begin
        FMICore.fmi3GetFMUState!($inst, $state_ref)
        copyto!($x_pert, $x_base)

        # über alle zustände
        for j in 1:$nx
            # Zurück
            FMICore.fmi3SetFMUState($inst, $state_ref[])
            $x_pert[j] -= 1e-8
            FMICore.fmi3SetContinuousStates($inst, $x_pert, $nx)
            FMICore.fmi3EnterEventMode($inst, FMICore.fmi3False, FMICore.fmi3False, $rootsFound, $n_events, FMICore.fmi3False; soft=true)

            $inst.discreteStatesNeedUpdate = FMICore.fmi3True
            while $inst.discreteStatesNeedUpdate == FMICore.fmi3True
                FMICore.fmi3UpdateDiscreteStates($inst, $inst._ptr_discreteStatesNeedUpdate, $inst._ptr_terminateSimulation, $inst._ptr_nominalsOfContinuousStatesChanged, $inst._ptr_valuesOfContinuousStatesChanged, $inst._ptr_nextEventTimeDefined, $inst._ptr_nextEventTime)
            end

            t_next_back = 0.0
            if unsafe_load($inst._ptr_nextEventTimeDefined) == FMICore.fmi3True
                t_next_back = unsafe_load($inst._ptr_nextEventTime)
            else
                error("No new event time defined!")
            end
            FMICore.fmi3EnterContinuousTimeMode($inst; soft=true)

            # Vor
            FMICore.fmi3SetFMUState($inst, $state_ref[])
            $x_pert[j] += 2e-8 
            FMICore.fmi3SetContinuousStates($inst, $x_pert, $nx)
            FMICore.fmi3EnterEventMode($inst, FMICore.fmi3False, FMICore.fmi3False, $rootsFound, $n_events, FMICore.fmi3False; soft=true)

            $inst.discreteStatesNeedUpdate = FMICore.fmi3True
            while $inst.discreteStatesNeedUpdate == FMICore.fmi3True
                FMICore.fmi3UpdateDiscreteStates($inst, $inst._ptr_discreteStatesNeedUpdate, $inst._ptr_terminateSimulation, $inst._ptr_nominalsOfContinuousStatesChanged, $inst._ptr_valuesOfContinuousStatesChanged, $inst._ptr_nextEventTimeDefined, $inst._ptr_nextEventTime)
            end

            t_next_for = 0.0
            if unsafe_load($inst._ptr_nextEventTimeDefined) == FMICore.fmi3True
                t_next_for = unsafe_load($inst._ptr_nextEventTime)
            else
                error("No new event time defined!")
            end
            FMICore.fmi3EnterContinuousTimeMode($inst; soft=true)

            dummy_val = (t_next_for - t_next_back) / 2e-8

            $x_pert[j] -= 1e-8 
        end

        FMICore.fmi3FreeFMUState($inst, $state_ref)
        $state_ref[] = C_NULL
    end
    push!(results_workaround, t_workaround)

    # Nochmal für plot ausrechnen
    j_target = 2 * N - 1
    FMICore.fmi3GetFMUState!(inst, state_ref)
    
    # Zurück
    x_pert_exact = copy(x_base)
    x_pert_exact[j_target] -= 1e-8
    FMICore.fmi3SetFMUState(inst, state_ref[])
    FMICore.fmi3SetContinuousStates(inst, x_pert_exact, nx)
    FMICore.fmi3EnterEventMode(inst, FMICore.fmi3False, FMICore.fmi3False, rootsFound, n_events, FMICore.fmi3False; soft=true)
    inst.discreteStatesNeedUpdate = FMICore.fmi3True
    while inst.discreteStatesNeedUpdate == FMICore.fmi3True
        FMICore.fmi3UpdateDiscreteStates(inst, inst._ptr_discreteStatesNeedUpdate, inst._ptr_terminateSimulation, inst._ptr_nominalsOfContinuousStatesChanged, inst._ptr_valuesOfContinuousStatesChanged, inst._ptr_nextEventTimeDefined, inst._ptr_nextEventTime)
    end
    t_next_back = unsafe_load(inst._ptr_nextEventTime)
    FMICore.fmi3EnterContinuousTimeMode(inst; soft=true)

    # Vor 
    x_pert_exact[j_target] += 2e-8
    FMICore.fmi3SetFMUState(inst, state_ref[])
    FMICore.fmi3SetContinuousStates(inst, x_pert_exact, nx)
    FMICore.fmi3EnterEventMode(inst, FMICore.fmi3False, FMICore.fmi3False, rootsFound, n_events, FMICore.fmi3False; soft=true)
    inst.discreteStatesNeedUpdate = FMICore.fmi3True
    while inst.discreteStatesNeedUpdate == FMICore.fmi3True
        FMICore.fmi3UpdateDiscreteStates(inst, inst._ptr_discreteStatesNeedUpdate, inst._ptr_terminateSimulation, inst._ptr_nominalsOfContinuousStatesChanged, inst._ptr_valuesOfContinuousStatesChanged, inst._ptr_nextEventTimeDefined, inst._ptr_nextEventTime)
    end
    t_next_for = unsafe_load(inst._ptr_nextEventTime)
    FMICore.fmi3EnterContinuousTimeMode(inst; soft=true)

    val_fd = (t_next_for - t_next_back) / 2e-8

    FMICore.fmi3FreeFMUState(inst, state_ref)
    state_ref[] = C_NULL

    println("$(round(t_workaround * 1000, digits=6)) ms | Wert: $val_fd")


    # lssa benchmark
    print("2. LS-SA:")

    kn_vr = zeros(UInt32, 2 * N)
    for i in 1:N
        kn_vr[2*i-1] = START_VR + (i - 1) * VARS_PER_BALL + OFF_H
        kn_vr[2*i] = START_VR + (i - 1) * VARS_PER_BALL + OFF_V
    end

    unk_vr = UInt32[VR_NEXT_EVENT_TIME]

    seed_arr = Float64[1.0]
    sens_arr = Float64[0.0]
    kn_arr = UInt32[0]

    t_lssa = @belapsed begin
        for j in 1:$nx
            $kn_arr[1] = $kn_vr[j]
            FMICore.fmi3GetDirectionalDerivative!($inst, $unk_vr, Csize_t(1), $kn_arr, Csize_t(1), $seed_arr, Csize_t(1), $sens_arr, Csize_t(1))
            dummy_val = $sens_arr[1]
        end
    end

    # nochmal wert für plot berechnen
    kn_arr[1] = kn_vr[j_target]
    FMICore.fmi3GetDirectionalDerivative!(
        inst, unk_vr, Csize_t(1), kn_arr, Csize_t(1), seed_arr, Csize_t(1), sens_arr, Csize_t(1)
    )
    val_lssa = sens_arr[1]

    push!(results_lssa, t_lssa)
    println("$(round(t_lssa * 1000, digits=6)) ms | Wert: $val_lssa")

    FMIImport.fmi3FreeInstance!(inst)
    GC.gc()
end

# plot
speedup_factors = results_workaround ./ results_lssa

p1 = plot(
    xaxis=:log10, #yaxis=:log10,
    title="Cost of Event Time Sensitivity (Section 4.4)",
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
savefig(p_final, "benchmarks/bench_img/4_benchmark_event_time_accuracy.png")
