include("common.jl")

exps = Dict{Symbol,Experiment}()
exps[:scalar] = Experiment("3_benchmark_time_gradients_scalar")
exps[:JVP] = Experiment("3_benchmark_time_gradients_JVP")
exps[:VJP] = Experiment("3_benchmark_time_gradients_VJP")

for N in ball_counts

    # prepare
    fmu, inst = setupBouncingBall(N)
    setupContinuousTimeMode(inst)
    x0 = collect(i for i in 1.0:1.0:(N*2))

    # value references
    unk_vr = UInt32[START_VR + (i - 1) * VARS_PER_BALL + OFF_DER_H for i in 1:N] 
    unk_vr_scalar = unk_vr[N:N]
    kn_vr = UInt32[VR_TIME]

    nx = Csize_t(2 * N)
    n_unk = Csize_t(N)
    n_kn = Csize_t(1)
    n_scalar = Csize_t(1)

    # CASE A: Scalar Performance

    ### LS-SA (Scalar) ###

    # buffers
    seed_scalar = ones(n_scalar)
    sens_scalar = zeros(n_scalar)

    f_lssa_scalar = function (x)
        FMICore.fmi3GetDirectionalDerivative!(
            inst, unk_vr_scalar, n_scalar, kn_vr, n_kn, seed_scalar, n_scalar, sens_scalar, n_scalar
        )

        return sens_scalar[1]
    end
    f_lssa_scalar(x0)

    ### Workaround (Scalar) ###

    # buffers
    val_back_scalar = zeros(Float64, n_scalar)
    val_for_scalar = zeros(Float64, n_scalar)

    f_wa_scalar = function (x)
        # step back
        FMICore.fmi3SetTime(inst, -FD_STEP)
        FMICore.fmi3GetFloat64!(inst, unk_vr_scalar, n_scalar, val_back_scalar, n_scalar)

        # step fore
        FMICore.fmi3SetTime(inst, FD_STEP)
        FMICore.fmi3GetFloat64!(inst, unk_vr_scalar, n_scalar, val_for_scalar, n_scalar)

        # compute derivative
        val_fd = (val_for_scalar[1] - val_back_scalar[1]) / (FD_STEP * 2)

        # revert step
        FMICore.fmi3SetTime(inst, 0.0)

        return val_fd
    end
    f_wa_scalar(x0)

    run_benchmark(exps[:scalar], f_lssa_scalar, f_wa_scalar, N)

    # CASE B: JVP Performance

    ### LS-SA (JVP) ###

    # buffers
    JVP_seed = ones(n_kn)
    JVP = zeros(n_unk)

    f_lssa_JVP = function (x)
        FMICore.fmi3GetDirectionalDerivative!(
            inst, unk_vr, n_unk, kn_vr, n_kn, JVP_seed, n_kn, JVP, n_unk
        )

        return JVP
    end
    f_lssa_JVP(x0)

    ### Workaround (JVP) ###

    # buffers
    J_buf = zeros(n_unk, n_kn)
    val_back = zeros(Float64, n_unk)
    val_for = zeros(Float64, n_unk)

    f_wa_JVP = function (x)
        # step back
        FMICore.fmi3SetTime(inst, -FD_STEP)
        FMICore.fmi3GetFloat64!(inst, unk_vr, n_unk, val_back, n_unk)

        # step fore
        FMICore.fmi3SetTime(inst, FD_STEP)
        FMICore.fmi3GetFloat64!(inst, unk_vr, n_unk, val_for, n_unk)

        # compute derivative
        J_buf[:, 1] = (val_for .- val_back) ./ (FD_STEP * 2)

        # revert step
        FMICore.fmi3SetTime(inst, 0.0)

        return J_buf * JVP_seed
    end
    f_wa_JVP(x0)

    run_benchmark(exps[:JVP], f_lssa_JVP, f_wa_JVP, N)

    # CASE C: VJP Performance

    ### LS-SA (VJP) ###

    # buffers
    VJP_seed = ones(n_unk)
    VJP = zeros(n_kn)

    f_lssa_VJP = function (x)
        FMICore.fmi3GetAdjointDerivative!(
            inst, unk_vr, n_unk, kn_vr, n_kn, VJP_seed, n_unk, VJP, n_kn
        )

        return VJP
    end
    f_lssa_VJP(x0)

    ### Workaround (VJP) ###

    f_wa_VJP = function (x)
        # step back
        FMICore.fmi3SetTime(inst, -FD_STEP)
        FMICore.fmi3GetFloat64!(inst, unk_vr, n_unk, val_back, n_unk)

        # step fore
        FMICore.fmi3SetTime(inst, FD_STEP)
        FMICore.fmi3GetFloat64!(inst, unk_vr, n_unk, val_for, n_unk)

        # compute derivative
        J_buf[:, 1] = (val_for .- val_back) ./ (FD_STEP * 2)

        # revert step
        FMICore.fmi3SetTime(inst, 0.0)

        return J_buf' * VJP_seed
    end
    f_wa_VJP(x0)

    run_benchmark(exps[:VJP], f_lssa_VJP, f_wa_VJP, N)

    cleanup(fmu, inst)
end

for exp in values(exps)
    plot_and_save(exp)
end