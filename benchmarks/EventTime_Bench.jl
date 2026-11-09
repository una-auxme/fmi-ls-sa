include("common.jl")

exps = Dict{Symbol,Experiment}()
exps[:scalar] = Experiment("4_benchmark_event_time_scalar")
exps[:JVP] = Experiment("4_benchmark_event_time_JVP")
exps[:VJP] = Experiment("4_benchmark_event_time_VJP")

for N in ball_counts

    # prepare
    fmu, inst = setupBouncingBall(N)
    setupContinuousTimeMode(inst)
    x0 = collect(i for i in 1.0:1.0:(N*2))

    # value references
    unk_vr_scalar = UInt32[VR_NEXT_EVENT_TIME]
    x_vr = fmu.modelDescription.stateValueReferences
    x_vr_scalar = zeros(UInt32, 1)

    nx = Csize_t(2 * N)
    nz = Csize_t(N)
    n_scalar = Csize_t(1)

    # CASE A: Scalar Performance

    ### LS-SA (Scalar) ###

    # buffers
    seed_scalar = ones(n_scalar)
    sens_scalar = zeros(n_scalar)

    f_lssa_scalar = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        val_lssa = 0.0

        for i in 1:nx
            x_vr_scalar[1] = x_vr[i]
            FMICore.fmi3GetDirectionalDerivative!(
                inst, unk_vr_scalar, n_scalar, x_vr_scalar, n_scalar, seed_scalar, n_scalar, sens_scalar, n_scalar
            )
            val_lssa = sens_scalar[1]
        end

        return val_lssa
    end
    f_lssa_scalar(x0)

    ### Workaround (Scalar) ###

    # buffers
    x_buf = zeros(nx)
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

            t_next_back = 0.0
            if unsafe_load(inst._ptr_nextEventTimeDefined) == FMICore.fmi3True
                t_next_back = unsafe_load(inst._ptr_nextEventTime)
            else
                error("No new event time defined!")
            end

            # step fore
            x_buf[:] = x
            x_buf[i] += FD_STEP
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
            FMICore.fmi3EnterEventMode(inst, FMICore.fmi3False, FMICore.fmi3False, roots_found, nz, FMICore.fmi3False; soft=true)
            setupContinuousTimeMode(inst)

            t_next_for = 0.0
            if unsafe_load(inst._ptr_nextEventTimeDefined) == FMICore.fmi3True
                t_next_for = unsafe_load(inst._ptr_nextEventTime)
            else
                error("No new event time defined!")
            end

            # compute derivative
            val_fd = (t_next_for - t_next_back) / (FD_STEP * 2)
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
    JVP = zeros(n_scalar)

    f_lssa_JVP = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetDirectionalDerivative!(
            inst, unk_vr_scalar, n_scalar, x_vr, nx, JVP_seed, nx, JVP, n_scalar
        )

        return JVP
    end
    f_lssa_JVP(x0)

    ### Workaround (JVP) ###

    # buffers
    J_buf = zeros(n_scalar, nx)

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

            t_next_back = 0.0
            if unsafe_load(inst._ptr_nextEventTimeDefined) == FMICore.fmi3True
                t_next_back = unsafe_load(inst._ptr_nextEventTime)
            else
                error("No new event time defined!")
            end

            # step fore
            x_buf[:] = x
            x_buf[i] += FD_STEP
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
            FMICore.fmi3EnterEventMode(inst, FMICore.fmi3False, FMICore.fmi3False, roots_found, nz, FMICore.fmi3False; soft=true)
            setupContinuousTimeMode(inst)

            t_next_for = 0.0
            if unsafe_load(inst._ptr_nextEventTimeDefined) == FMICore.fmi3True
                t_next_for = unsafe_load(inst._ptr_nextEventTime)
            else
                error("No new event time defined!")
            end

            # compute derivative
            J_buf[1, i] = (t_next_for - t_next_back) / (FD_STEP * 2)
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
    VJP_seed = ones(n_scalar)
    VJP = zeros(nx)

    f_lssa_VJP = function (x)
        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetAdjointDerivative!(
            inst, unk_vr_scalar, n_scalar, x_vr, nx, VJP_seed, n_scalar, VJP, nx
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

            t_next_back = 0.0
            if unsafe_load(inst._ptr_nextEventTimeDefined) == FMICore.fmi3True
                t_next_back = unsafe_load(inst._ptr_nextEventTime)
            else
                error("No new event time defined!")
            end

            # step fore
            x_buf[:] = x
            x_buf[i] += FD_STEP
            FMICore.fmi3SetFMUState(inst, state_ref[])
            FMICore.fmi3SetContinuousStates(inst, x_buf, nx)
            FMICore.fmi3EnterEventMode(inst, FMICore.fmi3False, FMICore.fmi3False, roots_found, nz, FMICore.fmi3False; soft=true)
            setupContinuousTimeMode(inst)

            t_next_for = 0.0
            if unsafe_load(inst._ptr_nextEventTimeDefined) == FMICore.fmi3True
                t_next_for = unsafe_load(inst._ptr_nextEventTime)
            else
                error("No new event time defined!")
            end

            # compute derivative
            J_buf[1, i] = (t_next_for - t_next_back) / (FD_STEP * 2)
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