#
# Writes the results table ("Results at N = 1000" in README.md) from the CSVs in results/ (with derivative plan
# cache) and results/nocache/ (cold calls, shown in parentheses if present): as LaTeX, or as Markdown if the output
# file ends with .md.
#
#   julia latex_table.jl [N] [output]        defaults: N = 1000, output = results/results_N<N>.tex
#   julia latex_table.jl 1000 ../README.md   Markdown table into a README, between the results-table markers
#
# An existing .md file is only updated between the markers (see MD_BEGIN / MD_END); without markers it is not
# overwritten.
#
# Reads from $BENCH_OUT_DIR/results (default: results/ next to this script), like the benchmarks write.
#
# A column (FMU feature set) shows a speedup where the feature set has a run of its own, i.e. where it is the smallest
# feature set of the best method; otherwise "= <feature set>" names the column whose run applies (the additional
# feature does not help).
#
# The LaTeX table needs \usepackage{booktabs} in the document. No packages beyond the standard library are used here.
#

using Printf

# test model as in common.jl: BENCH_COUPLING = 0 (independent balls), K or "dense" (coupled balls)
const COUPLING = lowercase(get(ENV, "BENCH_COUPLING", "0"))
const COUPLING_DIR = COUPLING == "0" ? "" : COUPLING == "dense" ? "coupled_dense" : "coupled_K$(COUPLING)"
const MODEL_TEXT = COUPLING == "0" ? "independent balls" :
                   COUPLING == "dense" ? "coupled balls, dense (\$K = N-1\$)" : "coupled balls, \$K = $(COUPLING)\$"
const RESULTS_DIR = joinpath(get(ENV, "BENCH_OUT_DIR", @__DIR__), "results", COUPLING_DIR)   # same as common.jl
const N = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 1000
const OUT = length(ARGS) >= 2 ? ARGS[2] : joinpath(RESULTS_DIR, "results_N$(N).tex")

# (label, file base name, products) in the order of the README / the paper's use cases
const CASES = (
    ("Event indicators (4.1)", "1_benchmark_event_indicators", ("scalar", "JVP", "VJP")),
    ("Event map (4.2)", "2_benchmark_previous_state", ("scalar", "JVP", "VJP")),
    ("Time gradient (4.3)", "3_benchmark_time_gradients", ("scalar", "JVP", "VJP")),
    ("Next event time (4.4)", "4_benchmark_event_time", ("scalar", "JVP", "VJP")),
    ("Parameters (4.5)", "5_benchmark_parameter", ("scalar", "JVP", "VJP")),
    ("Discrete state (4.6)", "6_benchmark_discrete_state_get_set", ("scalar", "vector")),
)

# FMU feature sets shown as columns (same order and names as common.jl). Not shown: FMI3 + FMUState + derivatives
# and the combinations with dependencies, which always equal the better of their parts.
const TIER_ORDER = (:none, :dep, :state, :deriv, :both, :lssa)
const LEVELS = (:none, :dep, :state, :deriv)
const LEVEL_NAME = Dict(:none => "FMI3", :dep => "FMI3 + dependencies", :state => "FMI3 + FMUState",
    :deriv => "FMI3 + derivatives")

const COLUMNS = ("N", "method", "tiers", "t_median_ms", "speedup_median", "max_rel_deviation")

struct Row
    tiers::Vector{Symbol}
    t_ms::Float64
    speedup::Float64
    dev::Float64
end

lowest_tier(tiers) = first(t for t in TIER_ORDER if t in tiers)

# rows of one CSV at N, keyed by method name; empty if the file does not exist
function load(path)
    rows = Dict{String,Row}()
    isfile(path) || return rows
    lines = filter(l -> !isempty(l) && !startswith(l, "#"), readlines(path))
    header = split(lines[1], ',')
    col = Dict(c => findfirst(==(c), header) for c in COLUMNS)
    @assert all(!isnothing, values(col)) "unexpected CSV header in $(path)"
    for l in lines[2:end]
        f = split(l, ',')
        parse(Int, f[col["N"]]) == N || continue
        rows[f[col["method"]]] = Row(Symbol.(split(f[col["tiers"]], '|')), parse(Float64, f[col["t_median_ms"]]),
            parse(Float64, f[col["speedup_median"]]), parse(Float64, f[col["max_rel_deviation"]]))
    end
    return rows
end

# a table cell: a speedup (with cache, without cache or NaN) or a reference to the column whose run applies
struct Cell
    speedup::Float64
    speedup_nocache::Float64
    same_as::Symbol   # :self or the feature set whose run applies
end

# one table row per case and product
function table_rows()
    rows = []
    for (label, base, prods) in CASES, (pi, p) in enumerate(prods)
        c = load(joinpath(RESULTS_DIR, "$(base)_$(p).csv"))
        n = load(joinpath(RESULTS_DIR, "nocache", "$(base)_$(p).csv"))
        haskey(c, "lssa") || error("no LS-SA result at N = $(N) for $(base)_$(p)")
        cells = map(LEVELS) do lvl
            m = findfirst(r -> lvl in r.tiers, c)
            isnothing(m) && error("no method for $(lvl) in $(base)_$(p)")
            low = lowest_tier(c[m].tiers)
            low == lvl || return Cell(NaN, NaN, low)
            return Cell(c[m].speedup, haskey(n, m) ? n[m].speedup : NaN, :self)
        end
        devs = [r.dev for (k, r) in c if k != "lssa" && !isnan(r.dev)]
        push!(rows, (label=pi == 1 ? label : "", product=p, t_us=c["lssa"].t_ms * 1e3,
            t_us_nocache=haskey(n, "lssa") ? n["lssa"].t_ms * 1e3 : NaN, cells=cells,
            dev=isempty(devs) ? NaN : maximum(devs), first=pi == 1))
    end
    return rows
end

fmt_speedup(x, sep) = x >= 100 ? replace(string(round(Int, x)), r"(?<=\d)(?=(\d{3})+$)" => sep) :
                      x >= 10 ? @sprintf("%.0f", x) : @sprintf("%.1f", x)

# "Julia 1.12.4, Intel Core Ultra 7 165U" from the CSV header written by common.jl
function machine()
    for (_, base, prods) in CASES
        path = joinpath(RESULTS_DIR, "$(base)_$(first(prods)).csv")
        isfile(path) || continue
        m = match(r"^# Julia ([^,]+), ([^,]+),", readlines(path)[3])
        isnothing(m) && continue
        cpu = strip(replace(m[2], "(R)" => "", "(TM)" => "", r"\s+" => " "))
        return "Julia $(m[1]), $(cpu)"
    end
    return ""
end

# ---- LaTeX ----------------------------------------------------------------------------------------------------------

# two-line, right-aligned header cell (keeps the speedup columns as narrow as their numbers)
stacked(a, b) = "\\begin{tabular}[b]{@{}r@{}}$(a)\\\\ $(b)\\end{tabular}"

function tex_cell(c::Cell)
    c.same_as == :self || return "= $(LEVEL_NAME[c.same_as])"
    isnan(c.speedup) && return "n/f"
    s = fmt_speedup(c.speedup, "\\,")
    isnan(c.speedup_nocache) || (s *= " (" * fmt_speedup(c.speedup_nocache, "\\,") * ")")
    return s
end

function tex_dev(d)
    isnan(d) && return "--"
    d == 0 && return "exact"
    m, e = split(@sprintf("%.0e", d), 'e')
    return "\$$(m)\\cdot 10^{$(parse(Int, e))}\$"
end

function latex(rows)
    any_nf = any(c -> c.same_as == :self && isnan(c.speedup), (c for r in rows for c in r.cells))
    lines = String[]
    for (k, r) in enumerate(rows)
        r.first && k > 1 && push!(lines, "    \\midrule")
        t = @sprintf("%.2f", r.t_us) * (isnan(r.t_us_nocache) ? "" : @sprintf(" (%.2f)", r.t_us_nocache))
        push!(lines, "    " * join((r.label, r.product, t, tex_cell.(r.cells)..., tex_dev(r.dev)), " & ") * " \\\\")
    end
    m = machine()
    caption = "Time per call of LS-SA and median of the paired speedups of LS-SA over the best method available " *
              "to an FMU with the given features, $(MODEL_TEXT), \$N = $(N)\$ (speedup: time of the method divided by the time of LS-SA). " *
              "Values in parentheses: without the derivative plan cache (cold calls). " *
              "``= FMI3'': the additional feature does not help, the run of FMI3 applies. " *
              "Not shown: FMI3 + FMUState + derivatives and combinations with dependencies, which equal the better of their parts. " *
              "Max.\\ rel.\\ dev.: largest relative deviation of a method without LS-SA from the exact LS-SA result." *
              (any_nf ? " n/f: not feasible within the time budget per call." : "") *
              (isempty(m) ? "" : " Measured with $(m).")
    return """
    % Generated by benchmarks/latex_table.jl from benchmarks/results/*.csv (N = $(N)); regenerate instead of editing.
    % Requires \\usepackage{booktabs}.
    \\begin{table*}[t]
      \\centering
      \\small
      \\setlength{\\tabcolsep}{4pt}
      \\caption{$(caption)}
      \\label{tab:lssa-benchmark-results$(isempty(COUPLING_DIR) ? "" : "-" * COUPLING_DIR)}
      \\begin{tabular}{llrrrrrr}
        \\toprule
        & & & \\multicolumn{4}{c}{Speedup of LS-SA over} & \\\\
        \\cmidrule(lr){4-7}
        Case & Product & LS-SA [\$\\mu\$s] & FMI3 & $(stacked("FMI3 +", "dependencies")) & $(stacked("FMI3 +", "FMUState")) & $(stacked("FMI3 +", "derivatives")) & Max.\\ rel.\\ dev. \\\\
        \\midrule
    $(join(lines, "\n"))
        \\bottomrule
      \\end{tabular}
    \\end{table*}
    """
end

# ---- Markdown -------------------------------------------------------------------------------------------------------

function md_cell(c::Cell)
    c.same_as == :self || return "= $(LEVEL_NAME[c.same_as])"
    isnan(c.speedup) && return "n/f"
    s = fmt_speedup(c.speedup, " ") * "×"
    isnan(c.speedup_nocache) || (s *= " (" * fmt_speedup(c.speedup_nocache, " ") * "×)")
    return s
end

md_dev(d) = isnan(d) ? "-" : d == 0 ? "exact" : @sprintf("%.0e", d)

function markdown(rows)
    lines = ["| case | product | LS-SA time | " * join(("vs. $(LEVEL_NAME[l])" for l in LEVELS), " | ") * " | FD deviation |",
        "|---|---|---:|" * "---:|"^length(LEVELS) * "---:|"]
    label = ""
    for r in rows
        r.first && (label = r.label)
        t = @sprintf("%.2f µs", r.t_us) * (isnan(r.t_us_nocache) ? "" : @sprintf(" (%.2f µs)", r.t_us_nocache))
        push!(lines, "| " * join((lowercase(label[1:1]) * label[2:end], r.product, t, md_cell.(r.cells)..., md_dev(r.dev)), " | ") * " |")
    end
    return join(lines, "\n") * "\n"
end

# Markdown into an existing file (e.g. a README): only between these markers, the rest of the file is kept
const MD_BEGIN = "<!-- results-table:begin (generated by benchmarks/latex_table.jl, do not edit) -->"
const MD_END = "<!-- results-table:end -->"

function write_markdown(path, table)
    if isfile(path)
        s = read(path, String)
        i, j = findfirst(MD_BEGIN, s), findfirst(MD_END, s)
        (isnothing(i) || isnothing(j)) && error("$(path) exists but has no results-table markers ($(MD_BEGIN) ... $(MD_END))")
        occursin("\r\n", s) && (table = replace(table, "\n" => "\r\n"))
        nl = occursin("\r\n", s) ? "\r\n" : "\n"
        write(path, s[1:last(i)] * nl * table * s[first(j):end])
    else
        write(path, table)
    end
end

function main()
    rows = table_rows()
    mkpath(dirname(abspath(OUT)))
    endswith(OUT, ".md") ? write_markdown(OUT, markdown(rows)) : write(OUT, latex(rows))
    println("wrote ", OUT)
end

main()
