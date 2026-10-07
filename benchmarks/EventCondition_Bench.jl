include("common.jl")

# CASE A: Scalar Performance

exps = Dict{Symbol,Experiment}()
exps[:JVP] = Experiment("1_benchmark_event_indicators_JVP")

for N in ball_counts

    # prepare
    fmu, inst = setupBouncingBall(N)
    setupContinuousTimeMode(inst)
    x0 = collect(i for i in 1.0:1.0:(N*2))

    # value references
    z_vr = fmu.modelDescription.eventIndicatorValueReferences
    z_vr_scalar = z_vr[1:1]
    x_vr = fmu.modelDescription.stateValueReferences
    nx = Csize_t(2 * N)
    nz = Csize_t(N)
    nz_scalar = Csize_t(1)

    ### LS-SA ###

    # buffers
    JVP_seed = ones(nx)
    JVP = zeros(nz)
    VJP = zeros(nx)

    print("1. LS-SA: ")

    f_lssa_JVP = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetDirectionalDerivative!(inst, z_vr, nz, x_vr, nx, JVP_seed, nx, JVP, nx)

        # revert step to continue simualtion
        # FMICore.fmi3SetContinuousStates(inst, x_pert_back, nx)

        return JVP
        #return nothing
    end
    f_lssa_JVP(x0)

    ### Workaround ###

    # buffers
    J_buf = zeros(nz, nx)
    x_buf = zeros(nx)
    z_back = zeros(Float64, nz)
    z_for = zeros(Float64, nz)

    f_wa_JVP = function (x)

        for i in 1:nx
            # step back
            x_buf[:] = x
            x_buf[i] -= FD_STEP
            FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
            FMICore.fmi3GetEventIndicators!(inst, z_back, nz)

            # step fore
            x_buf[:] = x
            x_buf[i] += FD_STEP
            FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
            FMICore.fmi3GetEventIndicators!(inst, z_for, nz)

            # compute derivative
            J_buf[:, i] = (z_for .- z_back) ./ (FD_STEP*2)
        end

        # revert step to continue simualtion
        # FMICore.fmi3SetContinuousStates(inst, x, nx)

        return J_buf * JVP_seed
        #return nothing
    end
    f_wa_JVP(x0)

    run_benchmark(exps[:JVP], f_lssa_JVP, f_wa_JVP, N)

    cleanup(fmu, inst)
end

for exp in values(exps)
    plot_and_save(exp)
end
