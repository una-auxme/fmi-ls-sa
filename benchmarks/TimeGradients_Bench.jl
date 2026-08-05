using FMI, FMIImport, FMICore, FMIZoo
using Plots, BenchmarkTools

const START_VR = 100
const VARS_PER_BALL = 12
const OFF_DER_H = 1

const VR_TIME = 0

ball_counts = [1, 10, 100, 1000] 

results_lssa = Float64[]
results_workaround = Float64[]

for N in ball_counts
    fmu_name = "NBouncingBalls_$(N)"
    loadFMU(fmu_name, "LSSAReferenceFMUs", "0.1.0", "3.0")

    println("\n-> Benchmarke Time Gradients (Abschnitt 4.3): $fmu_name (N=$N)")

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
            inst, inst._ptr_discreteStatesNeedUpdate, inst._ptr_terminateSimulation,
            inst._ptr_nominalsOfContinuousStatesChanged, inst._ptr_valuesOfContinuousStatesChanged,
            inst._ptr_nextEventTimeDefined, inst._ptr_nextEventTime
        )
    end
    FMICore.fmi3EnterContinuousTimeMode(inst; soft=true)

    unk_vr = [UInt32(START_VR + (i-1)*VARS_PER_BALL + OFF_DER_H) for i in 1:N]
    val_res = zeros(Float64, N)
    val_base = zeros(Float64, N)

    kn_vr = UInt32[VR_TIME]

    FMICore.fmi3GetFloat64!(inst, unk_vr, Csize_t(N), val_base, Csize_t(N))

    # workaround benchmark
    print("1. Workaround (Zentrale Differenzen): ")

    val_back = zeros(Float64, N)
    val_for = zeros(Float64, N)

    # schritt zurück, dann vor und / 2 * 1e-8 (zentrale Differenzen)
    t_workaround = @belapsed begin
        # Schritt ZURÜCK
        FMICore.fmi3SetTime($inst, -1e-8)
        FMICore.fmi3GetFloat64!($inst, $unk_vr, Csize_t($N), $val_back, Csize_t($N))

        # Schritt VOR
        FMICore.fmi3SetTime($inst, 1e-8)
        FMICore.fmi3GetFloat64!($inst, $unk_vr, Csize_t($N), $val_for, Csize_t($N))

        dummy_val = ($val_for[$N] - $val_back[$N]) / 2e-8

        FMICore.fmi3SetTime($inst, 0.0)
    end

    push!(results_workaround, t_workaround)

    # Zurück
    FMICore.fmi3SetTime(inst, -1e-8)
    FMICore.fmi3GetFloat64!(inst, unk_vr, Csize_t(N), val_back, Csize_t(N))

    # Vor
    FMICore.fmi3SetTime(inst, 1e-8)
    FMICore.fmi3GetFloat64!(inst, unk_vr, Csize_t(N), val_for, Csize_t(N))

    val_fd = (val_for[N] - val_back[N]) / 2e-8

    FMICore.fmi3SetTime(inst, 0.0)

    println("$(round(t_workaround * 1000, digits=6)) ms | Wert: $val_fd")

    # lssa benchmark
    print("2. LS-SA: ")

    seed_arr = Float64[1.0]
    sens_arr = zeros(Float64, N)

    t_lssa = @belapsed begin
        FMICore.fmi3GetDirectionalDerivative!($inst, $unk_vr, Csize_t($N), $kn_vr, Csize_t(1), $seed_arr, Csize_t(1), $sens_arr, Csize_t($N))
        dummy_val = $sens_arr[$N]
    end

    # wert für plot nochmal berechnen
    FMICore.fmi3GetDirectionalDerivative!(inst, unk_vr, Csize_t(N), kn_vr, Csize_t(1), seed_arr, Csize_t(1), sens_arr, Csize_t(N))
    val_lssa = sens_arr[N]

    push!(results_lssa, t_lssa)
    println("$(round(t_lssa * 1000, digits=6)) ms | Wert: $val_lssa")

    FMIImport.fmi3FreeInstance!(inst)
    GC.gc()
end

# plot
speedup_factors = results_workaround ./ results_lssa

p1 = plot(
    xaxis=:log10, #yaxis=:log10, 
    title="Cost of Time Gradients (Section 4.3)",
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

p_final = plot(p1, p2, layout=(2, 1), size=(700, 1100), dpi=300)
display(p_final)
savefig(p_final, "benchmarks/bench_img/3_benchmark_time_gradients.png")
