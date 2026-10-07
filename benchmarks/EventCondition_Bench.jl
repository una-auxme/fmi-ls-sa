include("common.jl")

# CASE A: Scalar Performance

exp = Experiment("1_benchmark_event_indicators_scalar")

for N in ball_counts

    println("\n-> Benchmarke Event Indicators (Section 4.1): Number of Balls (N=$N)")

    # prepare
    fmu, inst = setupBouncingBall(N)
    setupContinuousTimeMode(inst)

    # value references
    unk_vr = UInt32[START_VR+(N-1)*VARS_PER_BALL+OFF_EVENT]
    kn_vr = UInt32[START_VR+(N-1)*VARS_PER_BALL+OFF_H]

    nx = Csize_t(2 * N)
    nz = Csize_t(N)

    ### LS-SA ###

    # buffers
    seed_arr = Float64[1.0]
    sens_arr = Float64[0.0]

    print("1. LS-SA: ")

    f_lssa = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetDirectionalDerivative!(inst, unk_vr, Csize_t(1), kn_vr, Csize_t(1), seed_arr, Csize_t(1), sens_arr, Csize_t(1))

        # revert step to continue simualtion
        # FMICore.fmi3SetContinuousStates(inst, x_pert_back, nx)
        return sens_arr[1]
    end
    val_lssa = f_lssa(zeros(N*2))

    ### Workaround ###

    x_buf = zeros(nx)
    z_back = zeros(Float64, nz)
    z_for = zeros(Float64, nz)

    print("2. Workaround (central differences): ")

    f_wa = function (x)

        # step back
        x_buf[:] = x
        x_buf[:] .-= FD_STEP
        FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
        FMICore.fmi3GetEventIndicators!(inst, z_back, nz)

        # step fore
        x_buf[:] = x
        x_buf[:] .+= FD_STEP
        FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
        FMICore.fmi3GetEventIndicators!(inst, z_for, nz)

        # compute derivative
        der_val = (z_for[N] - z_back[N]) / (FD_STEP*2)

        # revert step to continue simualtion
        # FMICore.fmi3SetContinuousStates(inst, x, nx)

        return der_val
    end
    val_wa = f_wa(zeros(N*2))

    run_benchmark(exp, f_lssa, f_wa, N)

    cleanup(fmu, inst)
end

plot_and_save(exp)
