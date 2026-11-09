include("common.jl")

exps = Dict{Symbol,Experiment}()
exps[:scalar] = Experiment("2_benchmark_previous_state_scalar")
exps[:JVP] = Experiment("2_benchmark_previous_state_JVP")
exps[:VJP] = Experiment("2_benchmark_previous_state_VJP")

for N in ball_counts

    # prepare
    fmu, inst = setupBouncingBall(N)
    setupContinuousTimeMode(inst)
    x0 = collect(i for i in 1.0:1.0:(N*2))

    # value references
    unk_vr = UInt32[START_VR + (i - 1) * VARS_PER_BALL + OFF_PRE_V for i in 1:N]
    unk_vr_scalar = unk_vr[N:N]
    x_vr = fmu.modelDescription.stateValueReferences
    kn_vr_scalar = UInt32[START_VR + (N - 1) * VARS_PER_BALL + OFF_H]

    nx = Csize_t(2 * N)
    nz = Csize_t(N)
    n_unk = Csize_t(N)
    n_scalar = Csize_t(1)

    # CASE A: Scalar Performance

    ### LS-SA (Scalar) ###

    # buffers
    seed_scalar = ones(n_scalar)
    sens_scalar = zeros(n_scalar)

    f_lssa_scalar = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetDirectionalDerivative!(
            inst, unk_vr_scalar, n_scalar, kn_vr_scalar, n_scalar, seed_scalar, n_scalar, sens_scalar, n_scalar
        )

        return sens_scalar[1]
    end
    f_lssa_scalar(x0)

    ### Workaround (Scalar) ###

    # buffers
    x_buf = zeros(nx)
    pre_v_back_scalar = zeros(Float64, n_scalar)
    pre_v_for_scalar = zeros(Float64, n_scalar)
    roots_found = zeros(Int32, nz)
    state_ref = Ref{FMICore.fmi3FMUState}(C_NULL)

    f_wa_scalar = function (x)
        FMICore.fmi3GetFMUState!(inst, state_ref)
        val_fd = 0.0

        for i in 1:nx
            # step back
            x_buf[:] = x
            x_buf[i] -= FD_STEP
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
            FMICore.fmi3EnterEventMode(inst, FMICore.fmi3False, FMICore.fmi3False, roots_found, nz, FMICore.fmi3False; soft=true)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetFloat64!(inst, unk_vr_scalar, n_scalar, pre_v_back_scalar, n_scalar)

            # step fore
            x_buf[:] = x
            x_buf[i] += FD_STEP
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
            FMICore.fmi3EnterEventMode(inst, FMICore.fmi3False, FMICore.fmi3False, roots_found, nz, FMICore.fmi3False; soft=true)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetFloat64!(inst, unk_vr_scalar, n_scalar, pre_v_for_scalar, n_scalar)

            # compute derivative
            val_fd = (pre_v_for_scalar[1] - pre_v_back_scalar[1]) / (FD_STEP * 2)
        end

        FMICore.fmi3FreeFMUState(inst, state_ref)
        state_ref[] = C_NULL

        return val_fd
    end
    f_wa_scalar(x0)

    run_benchmark(exps[:scalar], f_lssa_scalar, f_wa_scalar, N)

    # CASE B: JVP Performance

    ### LS-SA (JVP) ###

    # buffers
    JVP_seed = ones(nx)
    JVP = zeros(n_unk)

    f_lssa_JVP = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetDirectionalDerivative!(
            inst, unk_vr, n_unk, x_vr, nx, JVP_seed, nx, JVP, n_unk
        )

        return JVP
    end
    f_lssa_JVP(x0)

    ### Workaround (JVP) ###

    # buffers
    J_buf = zeros(n_unk, nx)
    pre_v_back = zeros(Float64, n_unk)
    pre_v_for = zeros(Float64, n_unk)

    f_wa_JVP = function (x)
        FMICore.fmi3GetFMUState!(inst, state_ref)

        for i in 1:nx
            # step back
            x_buf[:] = x
            x_buf[i] -= FD_STEP
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
            FMICore.fmi3EnterEventMode(inst, FMICore.fmi3False, FMICore.fmi3False, roots_found, nz, FMICore.fmi3False; soft=true)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetFloat64!(inst, unk_vr, n_unk, pre_v_back, n_unk)

            # step fore
            x_buf[:] = x
            x_buf[i] += FD_STEP
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
            FMICore.fmi3EnterEventMode(inst, FMICore.fmi3False, FMICore.fmi3False, roots_found, nz, FMICore.fmi3False; soft=true)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetFloat64!(inst, unk_vr, n_unk, pre_v_for, n_unk)

            # compute derivative
            J_buf[:, i] = (pre_v_for .- pre_v_back) ./ (FD_STEP * 2)
        end

        FMICore.fmi3FreeFMUState(inst, state_ref)
        state_ref[] = C_NULL

        return J_buf * JVP_seed
    end
    f_wa_JVP(x0)

    run_benchmark(exps[:JVP], f_lssa_JVP, f_wa_JVP, N)

    # CASE C: VJP Performance
    
    ### LS-SA (VJP) ###

    # buffers
    VJP_seed = ones(n_unk)
    VJP = zeros(nx)

    f_lssa_VJP = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetAdjointDerivative!(
            inst, unk_vr, n_unk, x_vr, nx, VJP_seed, n_unk, VJP, nx
        )

        return VJP
    end
    f_lssa_VJP(x0)

    ### Workaround (VJP) ###

    f_wa_VJP = function (x)
        FMICore.fmi3GetFMUState!(inst, state_ref)

        for i in 1:nx
            # step back
            x_buf[:] = x
            x_buf[i] -= FD_STEP
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
            FMICore.fmi3EnterEventMode(inst, FMICore.fmi3False, FMICore.fmi3False, roots_found, nz, FMICore.fmi3False; soft=true)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetFloat64!(inst, unk_vr, n_unk, pre_v_back, n_unk)

            # step fore
            x_buf[:] = x
            x_buf[i] += FD_STEP
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
            FMICore.fmi3EnterEventMode(inst, FMICore.fmi3False, FMICore.fmi3False, roots_found, nz, FMICore.fmi3False; soft=true)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetFloat64!(inst, unk_vr, n_unk, pre_v_for, n_unk)

            # compute derivate
            J_buf[:, i] = (pre_v_for .- pre_v_back) ./ (FD_STEP * 2)
        end

        FMICore.fmi3FreeFMUState(inst, state_ref)
        state_ref[] = C_NULL

        return J_buf' * VJP_seed
    end
    f_wa_VJP(x0)

    run_benchmark(exps[:VJP], f_lssa_VJP, f_wa_VJP, N)

    cleanup(fmu, inst)
end

for exp in values(exps)
    plot_and_save(exp)
end