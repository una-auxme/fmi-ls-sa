#
# Redraws the plots in img/ from the CSVs in results/ without measuring again, e.g. after a change of the plot
# style or the legend labels in common.jl. The curves are labelled and styled with the current common.jl, from
# the "tiers" and "description" columns of the CSVs.
#
#   julia --project=. replot.jl [names...]     default: every results/*.csv (not results/nocache/)
#

include("common.jl")

# rebuilds an Experiment from a CSV written by save_csv (rows ordered by N, then method)
function load_experiment(path)
    lines = readlines(path)
    title = chopprefix(lines[1], "# ")
    data = filter(l -> !isempty(l) && !startswith(l, "#"), lines)
    header = split(data[1], ',')
    @assert header == ["N", "method", "tiers", "description", "t_q25_ms", "t_median_ms", "t_q75_ms", "speedup_q25",
        "speedup_median", "speedup_q75", "max_rel_deviation", "evals", "samples"] "unexpected CSV header in $(path)"
    exp = Experiment(splitext(basename(path))[1], title)
    for l in data[2:end]
        f = split(l, ',')
        N, m = parse(Int, f[1]), Symbol(f[2])
        num(i) = parse(Float64, f[i])
        if !(m in exp.methods)
            push!(exp.methods, m)
            exp.tiers[m] = Symbol.(split(f[3], '|'))
            exp.desc[m] = f[4]
            exp.t[m], exp.speedup[m] = NTuple{3,Float64}[], NTuple{3,Float64}[]
            exp.err[m], exp.evals[m] = Float64[], Int[]
        end
        if isempty(exp.Ns) || last(exp.Ns) != N
            push!(exp.Ns, N)
            push!(exp.samples, parse(Int, f[13]))
        end
        push!(exp.t[m], (num(5), num(6), num(7)))
        push!(exp.speedup[m], (num(8), num(9), num(10)))
        push!(exp.err[m], num(11))
        push!(exp.evals[m], parse(Int, f[12]))
    end
    @assert first(exp.methods) == :lssa "plot_experiment expects LS-SA as the first method"
    @assert all(length(exp.t[m]) == length(exp.Ns) for m in exp.methods) "incomplete CSV $(path)"
    return exp
end

names = isempty(ARGS) ? [splitext(f)[1] for f in readdir(RESULTS_DIR) if endswith(f, ".csv")] : ARGS
for name in names
    plot_experiment(load_experiment(joinpath(RESULTS_DIR, name * ".csv")))
    println("redrawn ", joinpath(IMG_DIR, name * ".svg"))
end
