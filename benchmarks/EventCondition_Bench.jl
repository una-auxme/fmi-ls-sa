using FMI, FMIImport, FMICore, FMIZoo
using Plots, BenchmarkTools

const START_VR = 100
const VARS_PER_BALL = 12
const OFF_H = 0          
const OFF_EVENT = 11     

ball_counts = [1, 10, 100, 1000] 

results_lssa = Float64[]
results_workaround = Float64[]

for N in ball_counts
    fmu_name = "NBouncingBalls_$(N)"
    loadFMU(fmu_name, "LSSAReferenceFMUs", "0.1.0", "3.0")
    println("\n-> Benchmarke Event Indicators (Abschnitt 4.1): $fmu_name (N=$N)")
    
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

    # Adressen
    unk_vr = UInt32[START_VR + (N-1)*VARS_PER_BALL + OFF_EVENT] 
    kn_vr  = UInt32[START_VR + (N-1)*VARS_PER_BALL + OFF_H]     
    
    seed_arr = Float64[1.0]
    sens_arr = Float64[0.0]

    print("1. LS-SA: ")
    t_lssa = @belapsed begin
        FMICore.fmi3GetDirectionalDerivative!($inst, $unk_vr, Csize_t(1), $kn_vr, Csize_t(1), $seed_arr, Csize_t(1), $sens_arr, Csize_t(1))
        dummy_val = $sens_arr[1]
    end
    
    # Wert für Plot
    FMICore.fmi3GetDirectionalDerivative!(inst, unk_vr, Csize_t(1), kn_vr, Csize_t(1), seed_arr, Csize_t(1), sens_arr, Csize_t(1))
    val_lssa = sens_arr[1]
    
    push!(results_lssa, t_lssa)
    println("$(round(t_lssa * 1000, digits=6)) ms | Wert: $val_lssa")

    nx = Csize_t(2 * N) 
    nz = Csize_t(N)     
    
    x_base = zeros(Float64, nx)
    FMICore.fmi3GetContinuousStates!(inst, x_base, nx)
    
    x_pert_back = copy(x_base)
    x_pert_back[2*N - 1] -= 1e-8  # Schritt zurück 
    
    x_pert_for = copy(x_base)
    x_pert_for[2*N - 1] += 1e-8   # Schritt vor
    
    z_pert_back = zeros(Float64, nz)
    z_pert_for  = zeros(Float64, nz)

    print("2. Workaround (Zentrale Differenzen): ")
    t_fd = @belapsed begin
        # Schritt ZURÜCK
        FMICore.fmi3SetContinuousStates($inst, $x_pert_back, $nx)
        FMICore.fmi3GetEventIndicators!($inst, $z_pert_back, $nz)
        
        # Schritt VOR
        FMICore.fmi3SetContinuousStates($inst, $x_pert_for, $nx)
        FMICore.fmi3GetEventIndicators!($inst, $z_pert_for, $nz)
        
        dummy_val = ($z_pert_for[$N] - $z_pert_back[$N]) / 2e-8
        
        FMICore.fmi3SetContinuousStates($inst, $x_base, $nx)
    end

    # Wert für Plot berechnen
    FMICore.fmi3SetContinuousStates(inst, x_pert_back, nx)
    FMICore.fmi3GetEventIndicators!(inst, z_pert_back, nz)
    
    FMICore.fmi3SetContinuousStates(inst, x_pert_for, nx)
    FMICore.fmi3GetEventIndicators!(inst, z_pert_for, nz)
    
    val_fd = (z_pert_for[N] - z_pert_back[N]) / 2e-8
    
    FMICore.fmi3SetContinuousStates(inst, x_base, nx)

    push!(results_workaround, t_fd)
    println("$(round(t_fd * 1000, digits=6)) ms | Wert: $val_fd")

    FMIImport.fmi3FreeInstance!(inst)
    GC.gc() 
end

speedup_factors = results_workaround ./ results_lssa

p1 = plot(
    xaxis=:log10, #yaxis=:log10, 
    title="Cost of computing a single Sensitivity Value (Section 4.1)",
    xlabel="System Size / Number of Coupled Equations (N)",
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
plot!(p2, ball_counts, speedup_factors, marker=:diamond, linewidth=2, color=:green, label="Speedup Factor (x-times faster)")

p_final = plot(p1, p2, layout=(2, 1), size=(700, 1100), dpi=300)

display(p_final)
savefig(p_final, "benchmarks/bench_img/1_benchmark_event_indicators.png")
