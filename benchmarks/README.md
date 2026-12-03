# LS-SA benchmarks: FMI 3.0 vs. FMI 3.0 + LS-SA

These benchmarks quantify the sensitivities proposed in the LS-SA position paper
(Thummerer et al., *LS-SA: Developing an FMI layered standard for holistic & efficient sensitivity analysis of FMUs*,
Modelica Conference 2025, [doi:10.3384/ecp218681](https://doi.org/10.3384/ecp218681)). For every sensitivity of the
paper (Sec. 4.1-4.6), the LS-SA way of obtaining it is compared against the best workarounds available in plain FMI 3.0.

## Test model

`NBouncingBalls_<N>` from FMIZoo.jl (`LSSAReferenceFMUs`, version **0.2.0**): N independent bouncing balls
(2N continuous states, N event indicators, N discrete states, 3N tunable parameters, a state dependent time event).
Model equations and the LS-SA semantics are documented in `FMIZoo.jl/models/src/LSSAReferenceFMUs/README.md`.

The independent balls are the best case for every method that exploits sparsity: every Jacobian is block diagonal.
To show how the results change with the density of a system, all cases are also run on **coupled balls**,
`NCoupledBouncingBalls_<N>_K<K>` (same FMU sources, built with `NUM_NEIGHBORS = K`): every ball is connected to its
K nearest neighbors on each side by a hardening spring with damper (stiffness `c_i`, tunable), and passes a share of
its velocity change at an impact to them. The springs are nonlinear (`h + h³`), so the coupling costs O(N·K) per
evaluation for every method, like the number of nonzeros of the Jacobian. Coupled runs: K = 1 (chain), K = 8 (wide
band) and K = N-1 (dense, every ball coupled to every other ball), N = 3 ... 1000 (N = 1 has no neighbors), results
in `results/coupled_K1/`, `results/coupled_K8/`, `results/coupled_dense/` (plots in `img/coupled_*/`). In the
parameter case (4.5), the coupled runs use the spring stiffnesses `c_i` instead of the restitution coefficients:
der(v_i) depends on the `c_j` of all neighbors, so finite differences with coloring need about 2K+1 colors (N for
dense coupling) instead of one.

`test_fmu.jl` checks the FMU before anything is benchmarked: all analytic partial derivatives against finite
differences of the actual FMU functions (including real state and time events), transpose consistency of
`fmi3GetDirectionalDerivative` / `fmi3GetAdjointDerivative`, equality of the optimized and the generic code paths,
and spec strictness, for every N.

### The FMU is optimized on both sides

A comparison "FMI 3.0 vs. FMI 3.0 + LS-SA" is only meaningful if neither side is handicapped by a naive
implementation. The test FMU is therefore a **highly optimized implementation as a whole**: the standard FMI 3.0
functions that the workarounds depend on received the same care as the LS-SA functions, everything of a platform is
built with the same compiler and flags (Windows: MSVC 2022, `/O2`; Linux: GCC, `-O3`), and per-call costs of both
sides are documented (FMU README,
section *Performance: optimized on both sides*). In short:

* **Standard FMI 3.0 functions** (used by the workarounds): state / derivative / event indicator access are single
  O(N) loops without allocation or caching; value references are decoded arithmetically (O(1), no lookup);
  `fmi3GetFMUState` reuses the importer's state memory, `fmi3SetFMUState` copies only model data; the FMU state is
  lean (64 bytes per ball), and LS-SA data lives outside of it, so snapshots are not inflated by LS-SA.
* **LS-SA functions**: analytic and sparse partial derivatives, cached derivative plans per (unknowns, knowns)
  pattern, type-major streaming kernels for structured value reference lists, a struct-of-arrays path for arbitrary
  lists, and a lazy event map (event handling records one byte per ball, partials are evaluated on request).
* **Cold calls**: the plan cache is the only optimization that relies on an importer repeating its call pattern.
  It can be switched off at build time (`LSSA_PLAN_CACHE=OFF`); the cost of LS-SA calls without it is reported
  below, so no result depends on caching silently.

Results obtained with version 0.1.0 of the FMU (dense derivative evaluation, O(nUnknowns · nKnowns), MinGW build)
are not comparable to the current ones.

## Cases

| file | paper | sensitivity | situation (untimed, the same for all methods) |
|---|---|---|---|
| `EventCondition_Bench.jl` | 4.1 | dz/dx: event indicators w.r.t. states | Continuous-Time Mode, random states |
| `previousState_Bench.jl` | 4.2 | dx+/dx-: event map at a state event (LS-SA: w.r.t. `pre(x)`) | simulation from a random initial state to the first state event |
| `TimeGradients_Bench.jl` | 4.3 | dxdot/dt: state derivatives w.r.t. time | Continuous-Time Mode, random states |
| `EventTime_Bench.jl` | 4.4 | dT/dx-: next event time w.r.t. the state at a time event (LS-SA: w.r.t. `pre(x)`) | simulation from a random initial state to the first time event |
| `ParameterSensitivity_Bench.jl` | 4.5 | dxdot/dp: state derivatives w.r.t. tunable parameters | Continuous-Time Mode, random states |
| `GetSetDiscreteState_Bench.jl` | 4.6 | (no Jacobian) bring the FMU into a given discrete + continuous state | random targets |

Each case is measured for three products: a **scalar** (one Jacobian entry), a **JVP** (J·v) and a **VJP** (wᵀ·J),
for N = 1, 3, 10, 30, 100, 300, 1000. Every script documents in its header which FMI functions each method calls
and why.

## What is compared: FMU capability levels

The comparison is methodological: which sensitivities can an importer obtain, and at what cost, depending on the
features the FMU offers. Six capability levels are distinguished; a level's name lists the features the FMU
offers, so it grows with them:

| level | features the importer may use |
|---|---|
| FMI3 | the mandatory FMI 3.0 API (including `fmi3Reset`), no optional features |
| FMI3 + dependencies | + `dependencies` declared in the `ModelStructure` (which output / state derivative / event indicator depends on which state, parameter or time): allows finite differences with coloring. Optional in FMI 3.0 and not exported by every tool |
| FMI3 + FMUState | + `fmi3GetFMUState` / `fmi3SetFMUState` (`canGetAndSetFMUState`) |
| FMI3 + derivatives | + `fmi3GetDirectionalDerivative` / `fmi3GetAdjointDerivative`, for the sensitivities that FMI 3.0 *guarantees* to be accessible |
| FMI3 + FMUState + derivatives | both optional features |
| FMI3 + derivatives + LS-SA | + LS-SA, which builds on the derivative functions (the FMU also offers FMUState, but the LS-SA methods do not use it) |

For every level the best method available to it is benchmarked:

| case | FMI3 | FMI3 + dependencies | FMI3 + FMUState | FMI3 + derivatives | FMI3 + FMUState + derivatives | FMI3 + derivatives + LS-SA |
|---|---|---|---|---|---|---|
| 4.1 event indicators | finite differences | VJP: FD with coloring⁴ (scalar, JVP: as FMI3) | finite differences | finite differences¹ | finite differences¹ | 1 derivative call |
| 4.2 event map | re-simulation | re-simulation⁵ | snapshot + FD | re-simulation | snapshot + FD | 1 derivative call |
| 4.3 time gradient | finite differences | finite differences⁶ | finite differences | finite differences² | finite differences² | 1 derivative call |
| 4.4 next event time | re-simulation | re-simulation⁵ | snapshot + FD | re-simulation³ | snapshot + FD³ | 1 derivative call |
| 4.5 parameters | FD + Event Mode round trips | VJP: FD with coloring + Event Mode round trips⁴ (scalar, JVP: as FMI3) | FD + Event Mode round trips | Event Mode + 1 derivative call | Event Mode + 1 derivative call | 1 derivative call (no mode switch) |
| 4.6 discrete state | reset + drive there | reset + drive there | snapshot + drive there | reset + drive there | snapshot + drive there | `fmi3SetInt32` |

¹ FMI 3.0 permits derivatives of event indicators but does not require them, so an importer cannot rely on them. An
FMU that provides them voluntarily reaches the LS-SA curve. ² No derivatives w.r.t. the independent variable in
FMI 3.0. ³ The next event time is not a variable and x- is not addressable after the event in FMI 3.0.
⁴ Here z_i depends only on h_i and der(v_i) only on e_i: one evaluation (round trip) for the whole Jacobian. For a
scalar entry or a JVP, one evaluation is needed anyway. ⁵ FMI 3.0 cannot express a dependency of x+ or of the next
event time on x-. ⁶ A single known (the time): nothing to compress.
Combinations of dependencies with other features are not benchmarked separately: they equal the better of their parts.

**Legends** read `<level>: <method>`. Levels that share their best method share one curve, named after the lowest of
them, i.e. the smallest feature set the method needs: an FMU with additional features that do not help uses the
same method. For example, "FMI3: re-simulation + finite differences" in the event-map plots is also what an
"FMI3 + derivatives" FMU has to do, and "FMI3 + FMUState: snapshot + finite differences" also applies to
"FMI3 + FMUState + derivatives" (which never has a method of its own). Legends list the curves by feature set, most
features first.

**Colors are fixed per level in all plots**: blue = FMI3 + derivatives + LS-SA, aqua = FMI3, magenta = FMI3 +
dependencies, orange = FMI3 + FMUState, yellow = FMI3 + derivatives. The colors are slots 1-5 of the reference
categorical palette, assigned so that every pair that can appear in one plot stays distinguishable, also under color
vision deficiency; each level has its own marker and line style as well (magenta vs. aqua relies on them under color
vision deficiency).

The methods:

* **Finite differences**: forward differences with the step `sqrt(eps) * max(1, |x|)` (the common default, e.g. of
  FiniteDiff.jl). Scalar entry and JVP: one perturbation (along v for a JVP). VJP: one perturbation per known (the
  full Jacobian), since perturbations only yield columns J·e_j; without knowing the sparsity there is no cheaper
  finite-difference scheme for wᵀJ.
* **Finite differences with coloring** (FMI3 + dependencies): from the declared `dependencies`, knowns that no
  unknown depends on in common are grouped (greedy column coloring, Curtis, Powell & Reid 1974) and perturbed in one
  evaluation; knowns nothing depends on are skipped. The coloring is computed once per FMU (like an importer at load
  time) and not timed. It pays off for VJPs (the full Jacobian), not for scalar entries or JVPs (one evaluation
  anyway).
* **Snapshot + FD** (event map, next event time): `fmi3GetFMUState` before the event; per perturbation restore,
  perturb x-, handle the event; finally restore for the nominal event. The workaround described in the paper.
* **Re-simulation** (event map, next event time, without get/set state): after handling a perturbed event, the
  discrete state of the FMU has changed and cannot be set back, so a generic importer has to replay the simulation
  (`fmi3Reset`, re-initialization, simulate to x- again) for every further perturbation and once more to continue
  with the nominal event. The replay is deterministic (checked bit by bit). Its cost depends on how long the replayed
  simulation is; here it is the time to the first event. Calls slower than 5 s are reported as not feasible (gaps in
  the plots).
* **Event Mode + derivative call** (parameters): plain FMI 3.0 provides derivatives w.r.t. tunable parameters only in
  Event Mode, so the importer switches to Event Mode, calls the derivative function, runs the mandatory event
  iteration and switches back.
* **Drive there** (discrete state): from a known discrete state (snapshot of the initial state, or reset +
  initialization), place every ball that needs more bounces on the ground and run one event iteration per bounce.
  Model specific but the cheapest way; a generic importer would have to simulate until the state is reached.
* **LS-SA**: one `fmi3GetDirectionalDerivative` (scalar, JVP) or `fmi3GetAdjointDerivative` (VJP) call; for the
  discrete state `fmi3SetInt32` in Event Mode.

## What is timed

The **marginal cost of the sensitivity** inside a running simulation. An untimed `prepare` step brings the FMU into
the situation the simulation is in anyway (states and time set, nominal values known; for the event cases: simulated
to the event, nominal event handled); only the additional work for the sensitivity is timed. Workarounds pay for their
perturbed evaluations, snapshots / restores, replays and mode switches, including restoring the nominal situation;
LS-SA pays for its derivative call.

Measurement protocol (`common.jl`):

1. **Feasibility**: a method needing more than 5 s per call (`BENCH_MAX_CALL_SECONDS`) is reported as not feasible;
   for all larger N it is reported as not feasible without being called (its cost grows with N; a single call of
   re-simulation with dense coupling at N = 1000 would take about an hour).
2. **Correctness gate**: on several random scenarios every method must agree with LS-SA (finite-difference
   tolerance); FMU errors abort the run (`assertOnError`). Nothing is timed otherwise. The observed deviation of the
   finite differences from the exact LS-SA result is reported (`max_rel_deviation` in the CSV).
3. **No Julia allocations** in any timed function (checked, warns otherwise).
4. **Interleaved, paired samples**: in each round one random scenario is drawn and all methods are run on it in
   shuffled order. Speedups are computed per pair (`t_method / t_LS-SA`), so machine drift affects both alike.
5. Calls far below the timer resolution are repeated within one sample (`evals`, target ~50 µs per sample).

## Reading the results

### Summary: all speedups

Median of the paired speedups of LS-SA over every benchmarked method without LS-SA at N = 1000, for the independent
balls and the coupled ones (K = 1, 8, dense). Every method is listed with the smallest feature set it needs (it is
also the best method of every larger feature set that does not help). Parameters (4.5): restitution coefficients for
the independent balls, spring stiffnesses for the coupled ones. n/f: not feasible within 5 s per call. Generated by
`summary_table.jl` (also as LaTeX: `results/summary_N1000.tex`).

<!-- summary-table:begin (generated by benchmarks/summary_table.jl, do not edit) -->
| case | product | LS-SA vs. | independent | K = 1 | K = 8 | dense |
|---|---|---|---:|---:|---:|---:|
| event indicators (4.1) | scalar | FMI3: finite differences | 12× | 8.9× | 8.9× | 12× |
|  | JVP | FMI3: finite differences | 5.4× | 5.5× | 5.5× | 3.1× |
|  | VJP | FMI3: finite differences | 3 324× | 4 045× | 4 029× | 3 814× |
|  |  | FMI3 + dependencies: finite differences with coloring | 4.8× | 4.1× | 4.4× | 4.1× |
| event map (4.2) | scalar | FMI3: re-simulation + finite differences | 2 141× | 2 339× | 6 494× | 376 099× |
|  |  | FMI3 + FMUState: snapshot + finite differences | 54× | 44× | 45× | 53× |
|  | JVP | FMI3: re-simulation + finite differences | 128× | 191× | 482× | 24 335× |
|  |  | FMI3 + FMUState: snapshot + finite differences | 4.1× | 4.9× | 5.7× | 7.3× |
|  | VJP | FMI3: re-simulation + finite differences | 249 625× | 469 857× | 1 044 545× | n/f |
|  |  | FMI3 + FMUState: snapshot + finite differences | 5 427× | 8 204× | 6 827× | 6 187× |
| time gradient (4.3) | scalar | FMI3: finite differences | 1.4× | 1.4× | 1.5× | 7.3× |
|  | JVP | FMI3: finite differences | 0.9× | 2.4× | 6.1× | 360× |
|  | VJP | FMI3: finite differences | 1.7× | 3.9× | 14× | 932× |
| next event time (4.4) | scalar | FMI3: re-simulation + finite differences | 8 383× | 9 294× | 24 762× | 1 755 681× |
|  |  | FMI3 + FMUState: snapshot + finite differences | 59× | 48× | 51× | 57× |
|  | JVP | FMI3: re-simulation + finite differences | 1 203× | 1 501× | 3 946× | 301 447× |
|  |  | FMI3 + FMUState: snapshot + finite differences | 9.8× | 11× | 10× | 17× |
|  | VJP | FMI3: re-simulation + finite differences | 1 223 772× | 2 032 907× | n/f | n/f |
|  |  | FMI3 + FMUState: snapshot + finite differences | 4 937× | 5 427× | 5 274× | 5 654× |
| parameters (4.5) | scalar | FMI3: finite differences + Event Mode round trips | 20× | 16× | 15× | 2.4× |
|  |  | FMI3 + derivatives: Event Mode + derivative call | 9.9× | 8.2× | 7.4× | 1.7× |
|  | JVP | FMI3: finite differences + Event Mode round trips | 3.4× | 1.9× | 1.1× | 1.0× |
|  |  | FMI3 + derivatives: Event Mode + derivative call | 1.4× | 1.2× | 1.1× | 1.0× |
|  | VJP | FMI3: finite differences + Event Mode round trips | 2 844× | 1 413× | 984× | 1 057× |
|  |  | FMI3 + dependencies: finite differences with coloring + Event Mode round trips | 9.4× | 6.4× | 19× | 1 070× |
|  |  | FMI3 + derivatives: Event Mode + derivative call | 2.1× | 1.3× | 1.1× | 0.9× |
| discrete state (4.6) | scalar | FMI3: reset + drive there via events | 8.2× | 8.0× | 8.2× | 9.3× |
|  |  | FMI3 + FMUState: snapshot + drive there via events | 6.0× | 6.2× | 5.8× | 7.5× |
|  | vector | FMI3: reset + drive there via events | 11× | 13× | 21× | 620× |
|  |  | FMI3 + FMUState: snapshot + drive there via events | 10× | 13× | 20× | 622× |
<!-- summary-table:end -->

Dependence on the coupling width K (expected from the model, and shown by the numbers):

* **Event indicators (4.1): independent of K.** z_i still depends on h_i only, and evaluating the event indicators
  needs no coupling forces. The differences between the columns are timing noise (see the JVP note below).
* **Re-simulation (4.2, 4.4) and time gradient (4.3): the speedups grow with K.** Every replayed integration step and
  every finite-difference evaluation of the state derivatives computes all coupling forces, O(N·K), while the LS-SA
  derivatives do not involve them (the time gradient does not depend on the springs, the event map only on the
  impact transfer of the bouncing balls). Re-simulation VJPs take seconds per call and exceed the 5 s limit for the
  next event time from K = 8 on (K = 1: 5.0 s, right at the limit) and for the event map when dense.
* **Snapshot + FD (4.2, 4.4): about independent of K.** Restoring a snapshot and handling the event involves the
  coupling only through the impact transfer, O(K) per bouncing ball, like the LS-SA derivative.
* **Discrete state (4.6):** a single counter costs about the same for every K; for all counters (vector) the
  speedup grows with K: driving the FMU there runs event iterations in which every bounce passes velocity on to 2K
  neighbors, while LS-SA sets the counters directly (`fmi3SetInt32`).
* **Parameters (4.5): the speedups shrink with K, except for the VJP over FMI3.** Here LS-SA saves the Event Mode
  round trip, a fixed cost per call. With growing K, evaluating the springs (O(K) for one der(v_i), O(N·K) for all)
  dominates for every method, so the speedups approach the ratio of the evaluation counts: parity with
  "Event Mode + derivative call" when dense (0.9-1.0×, the same kernel in both). The VJP over FMI3 stays near N (one
  evaluation per parameter). Coloring needs 2K+1 colors (3, 17, N), so
  "FMI3 + dependencies" loses its advantage over "FMI3" with growing K and needs as many evaluations when dense.

* `img/*.svg`: time per call (median, IQR) and the paired speedup of LS-SA over each capability level, vs. N. Not
  in the repository: written by every benchmark run, or redrawn from the CSVs by `replot.jl`.
* `results/*.csv`: the same numbers plus capability levels, deviation, evals and samples, with the machine / Julia /
  FMU version; `results/nocache/*.csv`: the same with an FMU built without the derivative plan cache (cold calls).

### Results at N = 1000

Median of the paired speedups of LS-SA over the best method of each capability level, with the derivative plan
cache, in parentheses without it (cold calls, `results/nocache/`). "= FMI3": the additional feature does not help,
the run of FMI3 applies. Not shown: "FMI3 + FMUState + derivatives" and the combinations with dependencies, which
equal the better of their parts. Measured on an Intel Core Ultra 7 165U, Julia 1.12.4, 2026-11-26 (cases 4.1 and
4.5: 2026-11-27); the current numbers are in `results/`. The table is generated from them by `latex_table.jl` (also as LaTeX:
`results/results_N1000.tex`; the same table is in the repository's top-level README).

<!-- results-table:begin (generated by benchmarks/latex_table.jl, do not edit) -->
| case | product | LS-SA time | vs. FMI3 | vs. FMI3 + dependencies | vs. FMI3 + FMUState | vs. FMI3 + derivatives | FD deviation |
|---|---|---:|---:|---:|---:|---:|---:|
| event indicators (4.1) | scalar | 0.12 µs (0.13 µs) | 12× (11×) | = FMI3 | = FMI3 | = FMI3 | 6e-09 |
| event indicators (4.1) | JVP | 1.72 µs (2.27 µs) | 5.4× (1.6×) | = FMI3 | = FMI3 | = FMI3 | 2e-09 |
| event indicators (4.1) | VJP | 2.61 µs (3.16 µs) | 3 324× (1 836×) | 4.8× (2.5×) | = FMI3 | = FMI3 | 8e-09 |
| event map (4.2) | scalar | 0.15 µs (0.26 µs) | 2 141× (1 665×) | = FMI3 | 54× (43×) | = FMI3 | 3e-09 |
| event map (4.2) | JVP | 2.45 µs (6.68 µs) | 128× (68×) | = FMI3 | 4.1× (2.8×) | = FMI3 | 5e-09 |
| event map (4.2) | VJP | 3.06 µs (6.28 µs) | 249 625× (126 647×) | = FMI3 | 5 427× (3 271×) | = FMI3 | 6e-09 |
| time gradient (4.3) | scalar | 0.17 µs (0.18 µs) | 1.4× (1.4×) | = FMI3 | = FMI3 | = FMI3 | 7e-08 |
| time gradient (4.3) | JVP | 2.94 µs (5.19 µs) | 0.9× (1.1×) | = FMI3 | = FMI3 | = FMI3 | 7e-08 |
| time gradient (4.3) | VJP | 1.11 µs (2.89 µs) | 1.7× (0.9×) | = FMI3 | = FMI3 | = FMI3 | 3e-07 |
| next event time (4.4) | scalar | 0.12 µs (0.23 µs) | 8 383× (6 424×) | = FMI3 | 59× (51×) | = FMI3 | 7e-05 |
| next event time (4.4) | JVP | 0.83 µs (2.93 µs) | 1 203× (505×) | = FMI3 | 9.8× (5.3×) | = FMI3 | 1e-05 |
| next event time (4.4) | VJP | 1.90 µs (4.29 µs) | 1 223 772× (649 991×) | = FMI3 | 4 937× (2 984×) | = FMI3 | 4e-04 |
| parameters (4.5) | scalar | 0.14 µs (0.14 µs) | 20× (19×) | = FMI3 | = FMI3 | 9.9× (9.6×) | 3e-07 |
| parameters (4.5) | JVP | 2.54 µs (3.64 µs) | 3.4× (2.4×) | = FMI3 | = FMI3 | 1.4× (1.3×) | 3e-08 |
| parameters (4.5) | VJP | 1.44 µs (2.66 µs) | 2 844× (1 495×) | 9.4× (5.1×) | = FMI3 | 2.1× (1.6×) | 3e-08 |
| discrete state (4.6) | scalar | 3.92 µs | 8.2× | = FMI3 | 6.0× | = FMI3 | exact |
| discrete state (4.6) | vector | 7.07 µs | 11× | = FMI3 | 10× | = FMI3 | exact |
<!-- results-table:end -->

How to read these numbers:

* **What LS-SA adds depends on the case.** For event indicators, the event map, the next event time and the time
  gradient, plain FMI 3.0 offers no derivative access at all, so the optional derivative functions do not help
  ("= FMI3"). For parameters, plain FMI 3.0 derivatives are available in Event Mode; there LS-SA mainly removes the
  mode switch (1.4-10× here, plus the integrator restart a real simulation pays). For the discrete state, LS-SA is
  the only direct way.
* **Declared dependencies remove the VJP penalty of finite differences where FMI 3.0 can express the sparsity**:
  event indicators 3 324× → 4.8×, parameters 2 844× → 9.4× (where "Event Mode + derivative call", 2.1×, is better
  still). This model is the best case for coloring (one color for the whole Jacobian, see Caveats). For the event map
  and the next event time, FMI 3.0 cannot express the dependencies, and for scalar entries and JVPs there is nothing
  to save.
* **FMUState (get/set FMU state) is decisive for event sensitivities without LS-SA.** Without it, every perturbation
  needs a replay of the simulation: a VJP of the event map / next event time costs 0.7 s / 2.3 s per call at
  N = 1000 (250 000× / 1 200 000× slower than LS-SA), with snapshots 14 ms / 9 ms (5 400× / 4 900×).
* **VJPs** without dependencies need one finite-difference evaluation per known, LS-SA a single call: the advantage
  grows linearly with N.
* **JVPs**: one *directional* finite-difference evaluation suffices, so the advantage stays roughly constant in N:
  3-5× for continuous-time quantities, 4-10× (with snapshots) for event related ones; for the time gradient (a single
  known) LS-SA is at parity (0.9×). The event-indicator JVP shows how noisy single numbers on this hybrid CPU are:
  the same finite-difference code took 3.7 µs and 9.3 µs per call in two runs on the same day (5.4× vs. 1.6× above;
  3.0× in an earlier run).
* **Cold calls** (no derivative plan cache) cost LS-SA up to ~4 µs more per call at N = 1000; the conclusions above
  do not change, the time gradient stays around parity (0.9-1.7×, cached or cold).
* **Accuracy**: the finite differences deviate from the exact LS-SA result by 2e-9 to 4e-4 (largest for the next
  event time, whose derivatives are small: 0.02 / N per entry).

Caveats:

* This model is very cheap per ball. For expensive models the cost per FMU evaluation grows for all methods;
  the *number* of evaluations (and of mode switches, snapshots, replays) is what LS-SA reduces.
* Entering Event Mode during a simulation also forces the integrator to restart (relevant for the parameter case,
  "Event Mode + derivative call"); the marginal-cost timing does not capture this.
* Sparsity: this model is extremely sparse (every event indicator and state derivative depends on the variables of
  one ball only), the best case for finite differences with coloring (FMI3 + dependencies): one evaluation for a whole
  Jacobian. Real models have denser Jacobians and need more colors, so their VJP speedups over an FMU with
  dependencies lie between the "FMI3 + dependencies" and the "FMI3" columns; the coupled balls show this for the
  parameters (see the summary table: 2K+1 colors, up to N when dense). The FMU declares its dependencies
  exactly (checked by `test_fmu.jl` against the analytic Jacobian); FMUs without the attribute have to be treated
  as dense ("FMI3").
* Timing noise: on hybrid CPUs (performance / efficiency cores) single-threaded timings depend on the core the OS
  picks; shared CI runners are noisy as well. Publishable numbers should come from a quiet machine with uniform cores
  (or with the process pinned to performance cores). Paired, interleaved samples keep the *ratios* robust.

## Reference results and CI

* **Reference results** (`results/`, `results/nocache/`, the tables above, `results/results_N1000.tex` and
  `results/summary_N1000.tex`) come from one run on a controlled machine (Windows binaries of the FMUs). They are only
  updated by hand, after a deliberate complete re-run; machine, OS, Julia version and date are in every CSV header.
  The plots (`img/`) are not committed: `replot.jl` draws them from these CSVs.
* **CI** (`.github/workflows/benchmarks.yml`) runs the FMU tests and the full suite on every push to the `benchmarks`
  branch, one job per test model (independent, K = 1, K = 8, dense) in parallel plus a job for the summary table,
  on GitHub-hosted Linux runners (Linux binaries of the FMUs, GCC), each benchmark pinned to one core. It
  writes to `BENCH_OUT_DIR` outside the repository and uploads the CSVs, plots and LaTeX table as the workflow
  artifact `benchmark-results-<commit>`; nothing is committed. The runners are shared virtual machines whose CPU model
  can change between runs, so the CI timings check that everything works and allow rough comparisons between runs on
  the same CPU model; they are not comparable to the reference results.

## Running

```
julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmarks benchmarks/test_fmu.jl
julia --project=benchmarks benchmarks/EventCondition_Bench.jl   # ... and the other *_Bench.jl files
julia --project=benchmarks benchmarks/latex_table.jl             # results table as LaTeX: results/results_N1000.tex
julia --project=benchmarks benchmarks/latex_table.jl 1000 benchmarks/README.md   # ... as Markdown into this README
julia --project=benchmarks benchmarks/summary_table.jl 1000 benchmarks/README.md  # summary of all models into this README
julia --project=benchmarks benchmarks/summary_table.jl 1000 README.md             # ... and into the top-level README
julia --project=benchmarks benchmarks/replot.jl                  # redraw img/ from results/*.csv (e.g. after label changes)
```

Test model: `BENCH_COUPLING=0` (default, independent balls), `BENCH_COUPLING=1` / `8` / `dense` (coupled balls,
results in `results/coupled_*/`), e.g. `BENCH_COUPLING=8 julia --project=benchmarks benchmarks/EventCondition_Bench.jl`.
The same variable selects the model for `test_fmu.jl`, `latex_table.jl` and `replot.jl`. The summary over all
models: `julia --project=benchmarks benchmarks/summary_table.jl 1000 benchmarks/README.md` (and `README.md` for the
top-level README, `results/summary_N1000.tex` without file argument).

Environment variables for quick runs: `BENCH_COUNTS=1,10,100`, `BENCH_SAMPLES=100`, `BENCH_SECONDS=1`,
`BENCH_MAX_CALL_SECONDS=5` (slower methods are reported as not feasible), `BENCH_OUT_DIR=<dir>` (write plots / CSVs
elsewhere, also read from there by `latex_table.jl` and `replot.jl`; use it for every run that should not replace the
reference results), `LSSA_FMU_DIR=<dir>` (load `NBouncingBalls_<N>.fmu` from a directory instead of FMIZoo, e.g. a build
with `LSSA_PLAN_CACHE=OFF` for the cold-call results), `LSSA_FMU_VERSION`.

Until the FMUs are part of a registered FMIZoo.jl release, `Manifest.toml` develops FMIZoo.jl from
`../../FMIZoo.jl` (a checkout next to this repository, branch `lssa-fmu-v0.2`).
