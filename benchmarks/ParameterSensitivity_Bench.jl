include("common.jl")

exps = Dict{Symbol,Experiment}()
exps[:scalar] = Experiment("5_benchmark_parameter_scalar")
exps[:JVP] = Experiment("5_benchmark_parameter_JVP")
exps[:VJP] = Experiment("5_benchmark_parameter_VJP")

for N in ball_counts

    # prepare
    fmu, inst = setupBouncingBall(N)
    setupContinuousTimeMode(inst)
    x0 = collect(i for i in 1.0:1.0:(N*2))

    # value references
    dx_vr = zeros(UInt32, 2 * N)
    for i in 1:N
        dx_vr[2*i-1] = START_VR + (i - 1) * VARS_PER_BALL + OFF_H + 1
        dx_vr[2*i] = START_VR + (i - 1) * VARS_PER_BALL + OFF_V + 1
    end
    dx_vr_scalar = dx_vr[(2*N):(2*N)]

    p_vr = UInt32[START_VR + (i - 1) * VARS_PER_BALL + OFF_E for i in 1:N]
    p_vr_scalar = zeros(UInt32, 1)

    nx = Csize_t(2 * N)
    np = Csize_t(N)
    nz = Csize_t(N)
    n_scalar = Csize_t(1)
    target_idx = 2 * N

    # CASE A: Scalar Performance

    ### LS-SA (Scalar) ###

    # buffers
    seed_scalar = ones(n_scalar)
    sens_scalar = zeros(n_scalar)

    f_lssa_scalar = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        val_lssa = 0.0

        for i in 1:np
            p_vr_scalar[1] = p_vr[i]
            FMICore.fmi3GetDirectionalDerivative!(
                inst, dx_vr_scalar, n_scalar, p_vr_scalar, n_scalar, seed_scalar, n_scalar, sens_scalar, n_scalar
            )
            val_lssa = sens_scalar[1]
        end

        return val_lssa
    end
    f_lssa_scalar(x0)

    ### Workaround (Scalar) ###

    # buffers
    p_buf = zeros(Float64, n_scalar)
    dx_back = zeros(Float64, nx)
    dx_for = zeros(Float64, nx)
    roots_found = zeros(Int32, nz)
    state_ref = Ref{FMICore.fmi3FMUState}(C_NULL)

    f_wa_scalar = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetFMUState!(inst, state_ref)
        val_fd = 0.0

        for i in 1:np
            p_vr_scalar[1] = p_vr[i]

            # step back
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3GetFloat64!(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            FMICore.fmi3EnterEventMode(inst, fmi3True, fmi3False, roots_found, nz, fmi3False; soft=true)
            p_buf[1] -= FD_STEP
            FMICore.fmi3SetFloat64(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetContinuousStateDerivatives!(inst, dx_back, nx)
            val_back = dx_back[target_idx]

            # step fore
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3GetFloat64!(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            FMICore.fmi3EnterEventMode(inst, fmi3True, fmi3False, roots_found, nz, fmi3False; soft=true)
            p_buf[1] += FD_STEP
            FMICore.fmi3SetFloat64(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetContinuousStateDerivatives!(inst, dx_for, nx)
            val_for = dx_for[target_idx]

            # compute derivative
            val_fd = (val_for - val_back) / (FD_STEP * 2)

            FMICore.fmi3SetFMUState(inst, state_ref[])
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
    JVP_seed = ones(np)
    JVP = zeros(nx)

    f_lssa_JVP = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetDirectionalDerivative!(
            inst, dx_vr, nx, p_vr, np, JVP_seed, np, JVP, nx
        )

        return JVP
    end
    f_lssa_JVP(x0)

    ### Workaround (JVP) ###

    # buffers
    J_buf = zeros(nx, np)

    f_wa_JVP = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetFMUState!(inst, state_ref)

        for i in 1:np
            p_vr_scalar[1] = p_vr[i]

            # step back
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3GetFloat64!(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            FMICore.fmi3EnterEventMode(inst, fmi3True, fmi3False, roots_found, nz, fmi3False; soft=true)
            p_buf[1] -= FD_STEP
            FMICore.fmi3SetFloat64(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetContinuousStateDerivatives!(inst, dx_back, nx)

            # step fore
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3GetFloat64!(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            FMICore.fmi3EnterEventMode(inst, fmi3True, fmi3False, roots_found, nz, fmi3False; soft=true)
            p_buf[1] += FD_STEP
            FMICore.fmi3SetFloat64(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetContinuousStateDerivatives!(inst, dx_for, nx)

            # compute derivative
            J_buf[:, i] = (dx_for .- dx_back) ./ (FD_STEP * 2)

            FMICore.fmi3SetFMUState(inst, state_ref[])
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
    VJP_seed = ones(nx)
    VJP = zeros(np)

    f_lssa_VJP = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetAdjointDerivative!(
            inst, dx_vr, nx, p_vr, np, VJP_seed, nx, VJP, np
        )

        return VJP
    end
    f_lssa_VJP(x0)

    ### Workaround (VJP) ###

    f_wa_VJP = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetFMUState!(inst, state_ref)

        for i in 1:np
            p_vr_scalar[1] = p_vr[i]

            # step back
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3GetFloat64!(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            FMICore.fmi3EnterEventMode(inst, fmi3True, fmi3False, roots_found, nz, fmi3False; soft=true)
            p_buf[1] -= FD_STEP
            FMICore.fmi3SetFloat64(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetContinuousStateDerivatives!(inst, dx_back, nx)

            # step fore
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3GetFloat64!(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            FMICore.fmi3EnterEventMode(inst, fmi3True, fmi3False, roots_found, nz, fmi3False; soft=true)
            p_buf[1] += FD_STEP
            FMICore.fmi3SetFloat64(inst, p_vr_scalar, n_scalar, p_buf, n_scalar)
            setupContinuousTimeMode(inst)
            FMICore.fmi3GetContinuousStateDerivatives!(inst, dx_for, nx)

            # compute derivative
            J_buf[:, i] = (dx_for .- dx_back) ./ (FD_STEP * 2)

            FMICore.fmi3SetFMUState(inst, state_ref[])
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