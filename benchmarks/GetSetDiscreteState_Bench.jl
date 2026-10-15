include("common.jl")

const TARGET_BOUNCES = Int32(7)

exps = Dict{Symbol,Experiment}()
exps[:scalar] = Experiment("6_benchmark_discrete_state_get_set_scalar")
exps[:JVP] = Experiment("6_benchmark_discrete_state_get_set_JVP")

for N in ball_counts

    # prepare
    fmu, inst = setupBouncingBall(N)
    setupContinuousTimeMode(inst)
    x0 = collect(i for i in 1.0:1.0:(N*2))

    init_state_ref = Ref{FMICore.fmi3FMUState}(C_NULL)
    FMICore.fmi3GetFMUState!(inst, init_state_ref)

    # value references
    d_vr = UInt32[START_VR + (i - 1) * VARS_PER_BALL + OFF_DISCRETE for i in 1:N]
    d_vr_scalar = d_vr[1:1]

    nx = Csize_t(2 * N)
    nz = Csize_t(N)
    nd = Csize_t(N)
    n_scalar = Csize_t(1)
    target_idx = 2 * N

    # CASE A: Scalar Performance

    ### LS-SA (Scalar) ###

    # buffers
    d_target_scalar = fill(TARGET_BOUNCES, 1)
    x_buf = zeros(Float64, nx)
    roots_found = zeros(Int32, nz)

    f_lssa_scalar = function (x)
        FMICore.fmi3EnterEventMode(
            inst, FMICore.fmi3False, FMICore.fmi3False, roots_found, nz, FMICore.fmi3False; soft=true
        )
        FMICore.fmi3SetInt32(inst, d_vr_scalar, n_scalar, d_target_scalar, n_scalar)
        setupContinuousTimeMode(inst)

        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetContinuousStates!(inst, x_buf, nx)

        return x_buf[target_idx]
    end
    f_lssa_scalar(x0)

    ### Workaround (Scalar) ###

    # buffers
    d_buf_scalar = zeros(Int32, n_scalar)
    state_ref = Ref{FMICore.fmi3FMUState}(C_NULL)

    f_wa_scalar = function (x)
        FMICore.fmi3SetFMUState(inst, init_state_ref[])

        current_time = 0.0
        step_size = 0.05
        d_buf_scalar[1] = 0

        while d_buf_scalar[1] < TARGET_BOUNCES && current_time < 10.0
            current_time += step_size
            FMICore.fmi3SetTime(inst, current_time)
            FMICore.fmi3GetInt32!(inst, d_vr_scalar, n_scalar, d_buf_scalar, n_scalar)
        end

        FMICore.fmi3GetContinuousStates!(inst, x_buf, nx)
        val_res = x_buf[target_idx]

        FMICore.fmi3GetFMUState!(inst, state_ref)
        FMICore.fmi3FreeFMUState(inst, state_ref)
        state_ref[] = C_NULL

        return val_res
    end
    f_wa_scalar(x0)

    run_benchmark(exps[:scalar], f_lssa_scalar, f_wa_scalar, N)

    # CASE B: Vector / JVP Performance

    ### LS-SA (Vector) ###

    # buffers
    d_target = fill(TARGET_BOUNCES, N)

    f_lssa_JVP = function (x)
        FMICore.fmi3EnterEventMode(
            inst, FMICore.fmi3False, FMICore.fmi3False, roots_found, nz, FMICore.fmi3False; soft=true
        )
        FMICore.fmi3SetInt32(inst, d_vr, nd, d_target, nd)
        setupContinuousTimeMode(inst)

        FMICore.fmi3SetContinuousStates(inst, x, nx)
        FMICore.fmi3GetContinuousStates!(inst, x_buf, nx)

        return x_buf
    end
    f_lssa_JVP(x0)

    ### Workaround (Vector) ###

    # buffers
    d_buf = zeros(Int32, nd)

    f_wa_JVP = function (x)
        FMICore.fmi3SetFMUState(inst, init_state_ref[])

        current_time = 0.0
        step_size = 0.05
        fill!(d_buf, 0)

        while d_buf[1] < TARGET_BOUNCES && current_time < 10.0
            current_time += step_size
            FMICore.fmi3SetTime(inst, current_time)
            FMICore.fmi3GetInt32!(inst, d_vr, nd, d_buf, nd)
        end

        FMICore.fmi3GetContinuousStates!(inst, x_buf, nx)

        FMICore.fmi3GetFMUState!(inst, state_ref)
        FMICore.fmi3FreeFMUState(inst, state_ref)
        state_ref[] = C_NULL

        return x_buf
    end
    f_wa_JVP(x0)

    run_benchmark(exps[:JVP], f_lssa_JVP, f_wa_JVP, N)

    FMICore.fmi3FreeFMUState(inst, init_state_ref)
    init_state_ref[] = C_NULL

    cleanup(fmu, inst)
end

for exp in values(exps)
    plot_and_save(exp)
end