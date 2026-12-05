# Development log

A record of what was asked for and what was built, written at the end of the session that produced this package.

Frozen at v0.1.0 (2026-10-23): it covers the code up to that release and is no longer updated. Later work is recorded in the commit history, the documentation site and the other notes here.

## The request

> Rewrite Hydro.jl into a complete, usable 3D radiation hydrodynamics code. Write the new code in a new folder hydro3d.jl
>
> Use the best practice Julia code to redesign the code structure.
>
> Use the quokka code as a reference:
> - Hydro: use HLLC
> - Radiation: two-moment radiation transport with M1 closure; HLL; IMEX for time stepping.
> - method of lines split of time and space
> - Support piecewise constant, piecewise linear, and piecewise parabolic.

Two follow-ups arrived mid-session: *"Commit your changes to track the progress"* and *"don't forget to include README.md and CLAUDE.md"*. Both were done.

## Starting point

`Hydro.jl` was a 1D/2D pure-hydrodynamics teaching code: about 2100 lines, a mutable `Grid`/`Grid2d` pair carrying every work array as a field, hand-written HLL and a partly broken HLLC, minmod-only reconstruction, and `Plots.jl` in the dependency list. There was no radiation, no third dimension, and no threading. Rather than extend it, the whole thing was rewritten; only the problem set-ups (Sod, Kelvin-Helmholtz) and the idea of a Shu-Osher coefficient table survived in spirit.

`quokka/` (C++/AMReX) served as the algorithmic reference. The files that mattered were `src/hydro/HLLC.hpp`, `src/hyperbolic_system.hpp` (PLM/PPM), `src/radiation/radiation_system.hpp` (M1 closure, HLL, wave speeds), `src/radiation/source_terms_single_group.hpp` (the implicit coupling) and `src/QuokkaSimulation.hpp` (the IMEX PD-ARS stage structure and the radiation subcycle).

## Constraint discovered early: no dependencies

The machine had no Julia package registry and an empty depot (`~/.julia/packages` did not exist). Any `Pkg.add` would have made the package unrunnable. So `Hydro3D` depends on `Printf` and nothing else. (A registry appeared later in the session; see the follow-up section below. The core stayed dependency-free by choice rather than necessity.) Two things that would normally be a dependency are written in-tree instead:

- `src/staticvec.jl` -- a 58-line `SVec{N,T}`, deliberately *not* an `AbstractArray` so a stray broadcast cannot silently heap-allocate in a hot loop. It exists so the Riemann solvers can be written in the vector form the papers use.
- `src/output.jl` -- a VTK ImageData writer emitting raw appended binary. Validated by parsing the XML header and unpacking every binary block from Python.

## What was built

23 source files totalling about 3500 lines, plus a 126-line plotting extension, 1050 lines of tests, 6 examples and 2 figure scripts.

### Physics

| | |
|:---|:---|
| Hydrodynamics | 3D compressible Euler, ideal gas, 5 conserved variables |
| Radiation | grey two-moment (M1), 4 conserved variables, Levermore (1984) closure |
| Coupling | absorption/emission, radiation force, $\mathbf{v}\cdot\mathbf{F}$ work term to $O(v/c)$ |
| Opacity | Planck, energy and flux means distinguished; constant, power-law and user-supplied laws |

### Numerics

| Component | Choice |
|:---|:---|
| Reconstruction | `PCM`, `PLM` (MinMod / MC / VanLeer / Sweby), `PPM` (Colella-Woodward with the Mignone/Athena++ interface constraint) |
| Hydro Riemann solver | `HLLC` with Batten wave speeds, Rider's nonlinear correction, and Minoshima & Miyoshi's carbuncle cure and low-dissipation pressure |
| Radiation Riemann solver | `HLL` on the M1 system, frozen-Eddington-tensor wave speeds (Skinner & Ostriker 2013; Balsara 1999) |
| Hydro integration | SSP-RK, orders 1-3, in Shu-Osher form |
| Radiation integration | IMEX PD-ARS, three stages, second order, asymptotic-preserving |
| Coupling solve | $2\times2$ Newton-Raphson per cell in $(E_{\rm int}, R)$, analytic flux/momentum update, lagged outer iteration for the work term |

Space and time are separated by the method of lines throughout: a spatial operator $L(U) = -(F_{i+1/2}-F_{i-1/2})/\Delta x$ is assembled once per stage and the stages are pure ODE updates. Radiation subcycles inside each hydro step at the reduced speed of light, as in Quokka.

## Design decisions

**Array layout `(nvar, i, j, k)`.** Variable index first, so a cell's components are contiguous in Julia's column-major order, which is what the Riemann solvers want. This follows Trixi.jl rather than AMReX's `(i,j,k,n)`.

**Degenerate directions are free.** A direction with `n[d] == 1` carries zero ghost cells, is skipped by the sweeps, and needs no boundary condition. A 1D problem is `n = (nx, 1, 1)` and costs what a 1D problem should. This is why `hydro_fluxes!` guards its transverse stencil accesses on `grid.active[d]`.

**Directional sweeps take `Val(D)`** so the offsets fold at compile time, and are dispatched from an explicit `active[1] && sweep!(..., Val(1))` chain rather than `for D in 1:3`, which would create a runtime `Val`.

**Interface convention follows Quokka**: face `f` along direction `D` is the *low-side* face of cell `f`, so `qL[f]` comes from cell `f-1` and `qR[f]` from cell `f`. Minimum ghost width is 2 even for PCM, so the reconstruction sweep can write `qL` at cell `hi+1` without leaving the array.

**One ghost-fill implementation serves both systems.** The momentum component for direction `d` sits at index `d+1` in both the hydro and the radiation state vector, so reflecting boundaries flip the same slot in both.

**Closure-based initial conditions** rather than an `AbstractProblem` hierarchy: `set_initial_conditions!(sim) do x, y, z; (rho=..., p=...); end`, with a `NamedTuple` whose optional keys have physical defaults. Extension happens through the small dispatch interfaces (`AbstractEOS`, `AbstractOpacity`, `AbstractLimiter`, `AbstractReconstruction`, `AbstractIntegrator`, `BoundaryCondition`) instead.

**Unit-agnostic.** $c$, $a_r$, $c_v$ and the opacities are all supplied by the caller. `Hydro3D.CGS` holds constants for those who want them; the built-in radiation problems set $c = a_r = c_v = 1$.

## Two bugs found and fixed

**1. The HLLC star pressure went negative.** On Toro's "123" problem (two strong rarefactions opening a near vacuum) the linearised star-pressure estimate evaluates to $-1.096$ where the exact answer is $+0.0019$, because the Batten wave-speed estimates stop being valid there. Quokka carries the same formula. The fix is a clamp at zero, which is inactive for any well-resolved state. Verified that all five of Toro's shock tubes now run with strictly positive density and pressure and zero floor repairs.

**2. An inner closure boxed the Newton-loop variables.** An `ntuple(Val(3)) do a ... end` block in `radiation_source_step!` captured `kP`, `kE`, `kF`, `B`, `Erad` and friends. Because those are assigned in several places, Julia boxed them, so *every* assignment in the Newton iteration heap-allocated -- and the boxing is a lowering-time decision, so it applied even on the `beta_order = 0` branch where the closure never executes.

The cost was 406 MB and 200 ms per source step at $32^3$. Found with `Profile.Allocs`, which pointed at eleven separate lines all allocating bare `Float64`s -- the signature of `Core.Box`. Rewriting the block component by component made it allocation-free and 29x faster; radiation-hydrodynamics throughput went from 0.1 to 6.2 Mcell-updates/s at $64^3$ on 8 threads.

A second, related trap was avoided by construction: `reduce_max_jk` writes partial results to distinct slots keyed by the loop index rather than using `threadid()`, which is not stable under `Threads.@threads`'s default dynamic scheduling.

## Verification

The suite is 405 tests, about 8 s: `julia --project=. -t 4 test/runtests.jl`.

Measured against exact solutions:

| Test | Result |
|:---|:---|
| Convergence order, smooth advection | PCM 1.0, PLM 2.0, PPM 2.3 |
| Sod vs exact Riemann solution | $L_1(\rho) = 7.9\times10^{-4}$ at $n_x = 512$ |
| Toro's five shock tubes | all positive, `nrepaired == 0` |
| Sedov 3D | shock radius identical along $x$, $y$, $z$; mass to $3\times10^{-15}$ |
| Conservation, periodic | mass and energy to $10^{-14}$ relative |
| Free streaming | front at $\hat{c}t$ to 2%, $\lvert F\rvert \le cE$ everywhere |
| Static diffusion vs analytic Gaussian | 0.6%, 0.13%, 0.06% relative $L_1$ at 64, 128, 256 |
| Stiff coupling, $\kappa$ up to $10^9$ | equilibrium reached in one step; energy conserved to $10^{-13}$ |
| Radiation force vs analytic drag law | 1%, converging at second order |
| Shadow | $10^{12}$ contrast behind the clump, 66x at the far boundary |

PPM stopping at 2.3 rather than 3 is expected: the Colella-Woodward monotonicity constraint drops to a limited line at the two extrema of the sine wave. The same limiter behaves the same way in Athena++ and Quokka, which is why Quokka also ships an extremum-preserving variant.

Performance on Apple silicon, `Float64`, $64^3$:

| | 1 thread | 8 threads |
|:---|---:|---:|
| Hydrodynamics | 2.3 Mcell/s | 12.1 Mcell/s |
| Radiation-hydrodynamics | 1.1 Mcell/s | 6.2 Mcell/s |

## Issues flagged

**The first 3D CGS example was unphysical.** Its "radiative equilibrium" initial condition put $a_rT^4 = 7.6\times10^5$ against a gas internal energy of $2.1\times10^{-3}$ -- radiation-dominated by $3.6\times10^8$. The radiation force then accelerated the gas towards $c$, which these non-relativistic equations cannot represent, and the run collapsed onto the floors. The ratio scales as $T^3/\rho$, so a hot tenuous medium hits it easily: gas domination at $10^5$ K needs $\rho \gtrsim 4\times10^{-8}\ \mathrm{g\,cm^{-3}}$.

The example was rebuilt gas-dominated, it now prints both governing ratios before it starts, and the README gained a section on choosing radiation parameters. To confirm the collapse was the set-up and not the solver, the same problem was run in a closed reflecting box: mass conserved to $3\times10^{-13}$ and $E_{\rm gas} + (c/\hat{c})E_{\rm rad}$ to $1.7\times10^{-7}$, the latter being the per-cell Newton tolerance accumulating over 3000 source applications.

**A reduced speed of light rescales the diffusion coefficient** by $\hat{c}/c$. Free streaming and the equilibrium state are untouched, but the static diffusion limit is not, so `radiation_diffusion` is set up with $\hat{c} = c$ and the caveat is documented on `RadiationPhysics`.

**Floor hits are reported, not warned about.** A handful is normal wherever the solution genuinely reaches vacuum -- the deep shadow hits 8 in 88 million cell updates. A count comparable to the number of updates means the run is unphysical, and the message says so.

## Deliberately not included

No mesh refinement, MPI or GPU. Grey radiation only -- no multigroup, dust, chemistry or self-gravity. No dual-energy formalism (Quokka carries `Eint` as a separate conserved variable; here it is recovered as $E_{\rm tot} - E_{\rm kin}$, which is enough without AMR). (LLF was added later, in the review follow-up below.)

## Follow-up: plotting, figures and benchmarks

After the first pass the user installed a Julia registry and Plots, and asked what could be improved now that packages were available. Four things were agreed and implemented.

**Plotting as a package extension, not a hard dependency.** `Plots` is a `[weakdeps]` entry and the methods live in `ext/Hydro3DPlotsExt.jl`. `src/plotting.jl` holds `field` / `available_fields` / `coordinates` (which need nothing external and are useful on their own), the three function stubs with their docstrings, and fallbacks that raise "run `using Plots` first" rather than a bare `MethodError`. `plotstate` picks its representation from the dimensionality -- line in 1D, heat map in 2D, mid-plane slice in 3D -- and a `@recipe` makes plain `plot(sim)` work. The point of the extension is that solving still pulls in nothing: the ~100-package plotting stack stays out of the way on a compute node.

**Verification figures.** `docs/make_figures.jl` regenerates seven panels now embedded in the README: Sod against the exact Riemann solution, the convergence plot with measured slopes against reference lines, static diffusion against the analytic Gaussian, the Marshak wave at three times showing $T_{\rm rad}$ ahead of $T_{\rm gas}$, the shadow with the clump outlined and a log cut through it, Kelvin-Helmholtz at three times, and Sedov with every cell in the box collapsed onto one radial profile. The README previously asserted these numbers with nothing to look at.

**Animations.** `docs/make_animations.jl` writes `kh.gif`, `shadow.gif` and `sedov.gif`. Sizes were tuned down to about 3 MB, 0.8 MB and 0.8 MB; the GIF structure was verified by parsing the headers and counting frames, because the FFMPEG artifact on this machine is broken (`libatomic.1.dylib` missing) and cannot be used to inspect them.

**BenchmarkTools, as a test extra.** `test/benchmarks.jl` prints the per-step and per-kernel timing table that now backs the README's performance section, replacing hand-rolled timing loops. It shows the implicit coupling at 21.9 ns/cell dominating a radiation step, against 2.78 for the HLLC sweep and 2.71 for PPM reconstruction.

The more valuable addition was `test/test_performance.jl`, which is not about speed but about allocation. It asserts that every hot kernel stays under 8 bytes per interior cell and that allocation per step does not grow with the grid. Those two checks would have caught the boxing bug directly -- it was 12416 B/cell, against the 0.25 B/cell the implicit source term measures now -- and nothing in the physics suite noticed it, because the answers were right and only the run time was destroyed.

Three packages were considered and declined, for reasons recorded in `CLAUDE.md`: `StaticArrays` would replace 58 lines of already allocation-free `SVec`; `HDF5`/`WriteVTK` would replace a validated 200-line writer; a generic nonlinear solver would be slower than a hand-written $2\times2$ Newton whose Jacobian inverts analytically.

## Follow-up: figures from the examples and the tests

The user ran `julia examples/sod_1d.jl` and got no figure. The script was writing only text tables -- the plotting work above had gone into the package and the README, not into the examples. Fixed by making figures the default output rather than something to add afterwards.

`examples/common.jl` now carries the shared set-up: it parses `--no-plot` and `--outdir=DIR`, leaves positional arguments in `OPTS`, sets `GKSwstype` so GR renders off-screen, tries to load Plots, and exposes `PLOTTING`, `outpath`, `saveplot` and `plotting_note`. All six examples were rewritten around it. Each now writes one figure by default: Sod against the exact solution, Kelvin-Helmholtz at three times, Sedov as a slice plus every cell collapsed onto one radial profile, the Marshak wave at three times, the shadow as a log map plus a cut, and the 3D blast as a six-panel overview. Where possible they are built from `plotstate` and `plotpanels`, which keeps them short and doubles as documentation for the plotting API. With Plots absent the examples still run, still write their data, and print one line saying how to get the figures.

The defaults differ deliberately between the two halves of the request. Examples plot by default, because an example you have to post-process by hand is not much of an example. The test suite does not, because re-running every problem at production resolution takes a couple of minutes and writes files into the repository -- neither belongs in a default `Pkg.test()`. `test/runtests.jl --figures` (or `HYDRO3D_FIGURES=1`) turns them on, and rather than duplicating two hundred lines of plotting it runs `docs/make_figures.jl` in a subprocess, so the figure script's globals cannot collide with the test session's. When figures are off, the suite prints one line pointing at the flag, which is what makes the feature discoverable.

Two cosmetic bugs surfaced while checking the output and were fixed at the source rather than per-call: long colour-bar titles collided with the tick labels, so `plotstate` now sets a right margin (as a default that user keyword arguments still override), and multi-panel figures had their subplot titles run into the overall title, fixed with `plot_titlevspan`.

## Follow-up: the Lowrie & Edwards radiative shock

Added Quokka's `RadhydroShock` -- the Mach 3 radiative shock of Lowrie & Edwards (2008) -- on request, as the most stringent one-dimensional radiation-hydrodynamics test available.

Reproducing it faithfully needed one feature the code did not have. Quokka overrides `ComputeEddingtonFactor` to return `1/3` for this problem, because the semi-analytic solution is derived under the Eddington (P1) approximation; comparing an M1 run against it would be measuring the closure difference rather than the scheme. So `RadiationPhysics` now carries a `closure`: `LevermoreClosure()` by default, `EddingtonClosure()` for this problem. The change threads a type parameter through the flux sweep and the source term, and the single-argument `eddington_factor` / `eddington_tensor` still mean Levermore, so nothing else moved.

The reference table is vendored at `src/problems/data/lowrie_edwards_shock.txt`, subsampled from Quokka's `extern/LowrieEdwards/shock.txt` -- every sixth point, but every point across the Zel'dovich spike, where the gradients are. `radhydro_shock_exact()` reads it and `interpolate_to` puts a numerical profile on its abscissae, which is how Quokka computes its error norm.

Results, using Quokka's own metric (relative $L_1$ in the radiation temperature, interpolated onto the exact abscissae):

| cells | rel $L_1$ in $T_{\rm rad}$ | Zel'dovich spike | wall time |
|---:|---:|---:|---:|
| 64 | 0.62% | 4.017 | 0.1 s |
| 128 | 0.41% | 4.134 | 0.5 s |
| 256 | 0.19% | 4.206 | 2.0 s |

against an exact spike of 4.262 and Quokka's pass threshold of 1% at 256 cells. No positivity floors were triggered at any resolution.

The test asserts more than the error norm, because the norm alone would pass on a solution with no spike at all: the upstream and downstream Rankine-Hugoniot states, conservation of the mass flux across the shock, a radiative precursor preheating the gas ahead of the front, a matter temperature that exceeds both its own downstream value and the local radiation temperature at the spike, and convergence of both the error and the spike height with resolution. The closure itself gained a test too -- a beam under P1 must spread and travel at $c/\sqrt{3}$, while under M1 it stays collimated at $\hat{c}$.

The suite is now 454 tests in about 12 s.

## Follow-up: architecture review, and the bench it turned this into

The user had a second agent review the code for usability and extensibility under a stated premise: *this exists to prototype algorithms and test problems for Quokka.* Its five findings were verified one at a time against the source before anything was changed. All five held; three of its supporting claims did not.

The premise mattered more than the findings. Since AMReX abstracts away the parallel, AMR and GPU work, a scheme prototyped here transliterates to Quokka almost line by line — which makes **structural fidelity to Quokka a design goal**, not a nicety. Every decision below was checked against `../quokka` first.

| Step | Change |
|:---|:---|
| 1 | `test/test_extensions.jl`: a toy subtype of all eight `AbstractX`, asserting *equivalence* (matches a built-in) and *sensitivity* (a different setting gives a different answer). The second half is what catches a dead extension point |
| 2 | Split flooring out of the conversion kernels, as Quokka splits `EnforceLimits` from its `const ComputePrimVars`. Reading a field used to repair the state being read, uncounted |
| 3 | `Diagnostics` on the simulation: Newton statistics and floor counts, previously computed and discarded |
| 4 | `closure`, `beta_order`, `chat_factor` as named keywords on the radiation problems |
| 5 | `relative_l1` and `default_metrics(problem)` — the error was hand-written in three places |
| 6 | `compare(problem, variants; sizes)` → a provenance-stamped table on disk → `plotcompare` redraws from the file |
| 7 | `Simulation(; riemann = HLLC())`, plus `LLF` transliterated from `LLF.hpp` |
| 8 | `radiation_reconstruction`, `FunctionBC(f)`, and the first-order operator split documented |
| 9 | `strang_sources`, the transliteration of `addStrangSplitSources` |

**Where the review was wrong.** Its "prerequisite refactor" of ~150 duplicated lines is ~64 across all six definitions, and they are not interchangeable — so it was skipped. Its warning that a state struct would break the allocation bound is false in Julia: 0.1713 B/cell, bitwise-identical results. And gating `du`/`dw` on a solver trait would *diverge* from Quokka, which computes them unconditionally and reuses them.

**Two bugs found by surfacing things.** Reporting the Newton statistics immediately showed a mean of 4.95 against a max of 3 — they had been counted per outer iteration and per cell respectively. And a regenerated `shadow.png` caught a reciprocal-multiply I had introduced in `rad_cons2prim!`, which had grown to $2.5\times10^{-7}$ in the total radiation energy over 2800 steps.

The whole branch is a **bitwise no-op on the physics** except where a change was intended, verified by hashing `U` and `R` against the previous code on Sod, Kelvin-Helmholtz, the radiative shock, Marshak, diffusion and the shadow. Cost of the read-only split is ~3% of a step.

The experiment this was all for, now one line:

```julia
compare(P.radhydro_shock, (P1 = (closure = EddingtonClosure(),),
                           M1 = (closure = LevermoreClosure(),)); sizes = (64, 128, 256))
```

| cells | P1 rel $L_1$ | M1 rel $L_1$ |
|---:|---:|---:|
| 64 | 0.0062 | 0.0167 |
| 128 | 0.0041 | 0.0056 |
| 256 | 0.0019 | 0.0108 |

M1 is non-monotone, correctly: refinement converges to the M1 answer while the reference is P1-derived. `plotcompare` declines to quote a convergence rate for a metric that does not fall monotonically, and puts non-error metrics such as the spike height on a linear axis.

Deferred deliberately: gravity itself, self-gravity, a subsystem protocol, multigroup, a pluggable radiation solver (Quokka has none either), and Strang splitting of hydro against radiation.

The suite is now 644 tests in about 20 s.

## Comparison ergonomics

> Write an example script to test various schemes. For example, compare HLLC and Lax-Friedrichs with one of the test problems, using the architecture you wrote. In the process, refine the architecture to make this comparison process more user-friendly.

Writing `examples/compare_schemes.jl` surfaced five things wrong with `compare`, four of them only visible from the outside:

- **`wall_s` was measuring the Julia compiler.** Each variant has its own concrete `Simulation` type, so the first run of each paid ~290 ms of compilation out of a 291 ms measurement — reporting a 64-cell run as 550× slower than it is, and slower than the same variant at 512 cells. Each variant now gets a discarded one-step warm-up first.
- **Naming the scheme three times.** `(HLLC = (riemann = HLLC(),), ...)` became `compare(problem, :riemann, (HLLC(), LLF()))`, with the value labelling its own rows.
- **Two sweeps of one problem overwrote each other's table**, silently. The one-keyword form names the key in the file.
- **Duplicate labels merged silently** when the table was sliced, and the merged rows were then fitted as if they were a size sweep. Refused now.
- **The convergence rate had to be fitted by hand** after reading the table, and four all-zero Newton and floor columns crowded out the metric. `show` prints the rates and collapses the zeros to one line.

`plotcompare` takes several tables now, and the rule for *is this metric an error* moved out of the plotting extension into `compare.jl`, where `show` and the plot can share one definition. Ordering by size moved in with it — the old rule read the rows unsorted.

What the example finds: HLLC's $L_1$ density error is 75–80 % of LLF's at every resolution on the Sod tube, but 77 % → 89 % and closing on smooth advection. The extra dissipation is spent on the contact discontinuity, which refinement cannot recover; in smooth flow the reconstruction error dominates and the solver stops mattering. One problem gives a ranking, two say whether it means anything.

665 tests, about 25 s.

## Inverting the comparison harness

> Reflect on this compare scheme design: is it really good design, or is it over-engineering? Many times we want to compare things that are not named, or not passed to the simulation class, or perhaps just represent a difference in a runtime parameter.

A fair challenge, and mostly right. The concept was not over-engineered — it deduplicates a loop that had been written by hand in three places — but one assumption in the interface was: *a variant is a set of keyword arguments to a problem factory*. That assumption was load-bearing for about sixty lines of scaffolding, most visibly `_size_key`, which guessed whether a factory spelled resolution `nx` or `n` by introspecting `Base.kwarg_decl`, a Julia internal, inside a try/catch. It also excluded exactly the cases named above: a different initial condition lives inside the factory's closure and no keyword can reach it.

The proposed fix — compare two `Simulation` instances — hits a wall. Every configuration field of `Simulation` is `const`, including `grid`, so an instance pins its resolution and cannot be swept. And single-resolution rankings mislead: this session's own example has HLLC's error at 77 % of LLF's on smooth advection at 64 cells, drifting to 89 % by 512. At 64 cells alone you would conclude the solver matters there. It does not.

So the layering was inverted rather than the API replaced. A variant is now a **builder**, `size -> (sim, tmax)` — the contract the problem factories already satisfy — and the keyword forms are sugar over it. A builder is arbitrary code, so a variant can differ in anything at all. Prebuilt simulations are accepted too, as the degenerate no-sweep case.

The introspection was removed by fixing its cause instead of routing around it: every problem now takes `n` for resolution, `nx` surviving as a human-facing alias. That exposed two factories the guess had been getting wrong anyway — `matter_coupling` had no size keyword at all, and `radiation_shadow`'s `n` is a *pair*, so a scalar would have silently produced a square grid on a 1 × 0.4 domain. Both are fixed; the shadow now takes a scalar as its x resolution and derives `ny = 2nx/5`, which makes it refinable for the first time.

Two things that fell out of the change:

- Warming up a prebuilt simulation would *consume* the run being measured, so it warms a throwaway `deepcopy`. Without that the first instance variant carried its type's compilation and showed 0.33 s against 0.006 s — the same distortion the builder path already guards against.
- A one-resolution table has nothing to put on a log-log axis, so `plotcompare` draws a bar chart rather than a lone marker per series on an axis implying a trend nobody measured.

All ten figures in `docs/figures/` regenerate bit-identically, so the factory standardisation is a no-op on the physics. 688 tests.

## Commits

```
git -C hydro3d.jl log --oneline
```

(The list is deliberately not pinned here; it went stale twice.)

The repository was initialised in this session and has no remote, so there is no pull request; the work is on `main` in this directory. Development happened in a git worktree under `.claude/worktrees/` (background-session isolation) and was fast-forwarded onto `main` at the end.

## Follow-up: the package is renamed Honghu (2026-10-17)

> Rename the package from Hydro3D to Honghu (Honghu.jl), and give it the new logo.

The name is 鸿鹄 (hóng hú), a great swan-like bird that flies high and far, and in classical Chinese an image of lofty ambition. The logo is that bird rising, in blue with an orange wing tip: the flowing wings stand for hydrodynamics, the orange for radiation.

What changed: the module, the name in `Project.toml` (the UUID is kept), `src/Honghu.jl`, the plotting extension `HonghuPlotsExt`, every `Hydro3D.` qualification, the run banner, the default GIF name, the environment variable `HONGHU_FIGURES`, the documentation bundle `honghu-docs.md`, the figure legends, and the repository and site URLs, which now name `chongchonghe/Honghu.jl`. The file formats carry the new name too: a checkpoint is a `.honghu` file that starts with the magic `HONGHU\x00\x01`, and a comparison table starts with `# honghu comparison`. Files written under the old name still load: `load_checkpoint!` accepts the magic `HYDRO3D\x01` of the old `.h3d` files, whose layout is otherwise the same, and `read_comparison` skips the old header. `test_io.jl` and `test_compare.jl` build one of each old file and read it back. The README and the home page show the logo, the site's navbar shows the bird alone, and the site has a favicon cut from it.

What did not change: the sections above are history and keep the old name, and so do the dated reviews in `docs/superpowers/reviews/`. Hydro.jl, the predecessor, keeps its name. The new URLs assume that the GitHub repository is renamed to `Honghu.jl`, which is done on GitHub rather than in the code.

1468 tests, about 80 s.

## Follow-up: `ZBrent` retired for the library's `Brent` (2026-10-17)

> Retire ZBrent and use the library's Brent. My fix was merged into the library's Brent.

SciML/NonlinearSolve.jl#1340 put Brent's method, with the minimum step and one evaluation per iteration, into BracketingNonlinearSolve's `Brent`, released in 1.12.8. Measured first with the `rootfind` section of `coupling_study.jl`, the library's `Brent` matched `ZBrent` everywhere: the same evaluation counts, re-solves and answers over the 240-cell sweep, the same time per cell to 1%, 0 bytes at every group count, and the same results on the four test problems. On $x^2 - 2$ and $x^4 - 2$ at positive tolerances the two visit the same points and return the same root to the last bit.

So `BracketedCoupling(root_finder = Brent())` is the default, BracketingNonlinearSolve moved from `[extras]` to `[deps]` with compat 1.12.8, and `src/rootfind.jl` is deleted. `test/test_rootfind.jl` now checks the two properties on the library's `Brent`, and `docs/coupling-new-method.md` §5.6 records the switch.

1442 tests, about 75 s.

## Follow-up: v0.1.0, released and archived on Zenodo (2026-10-23)

> Prepare the code for publication to Zenodo, go as far as possible, and publish v0.1.0.

What a release now needs is in the repository. `CHANGELOG.md` follows Keep a Changelog. `RELEASING.md` holds the one-time Zenodo setup, the steps of each release and what to do after the first. `test/test_metadata.jl` fails if `Project.toml` and `CITATION.cff` disagree on the version, or if the changelog has no section for it. Zenodo's GitHub integration reads its metadata from `CITATION.cff` (title, author, description, keywords, license), checked before the release with `cffconvert --validate` and previewed with `cffconvert -f zenodo`; no `.zenodo.json` is needed until there is funding or a Zenodo community to record. The author's ORCID, 0000-0002-2332-8178, went into `CITATION.cff` once Zenodo was linked to GitHub and the repository enabled there, which only the maintainer can do.

The release itself: the changelog section was dated 2026-10-23 with a new `Unreleased` section above it, committed as `a2ec09e` ("chore: release v0.1.0"), and published as https://github.com/chongchonghe/Honghu.jl/releases/tag/v0.1.0 once CI passed on that commit (the test suite on Julia 1.10 and 1.12, and the documentation build). The first `gh release create` failed with HTTP 422, because `--target` had been given an abbreviated commit hash; GitHub takes a branch name or the full hash, and `RELEASING.md` uses `--target main`.

Zenodo archived it within minutes as https://zenodo.org/records/23569082, with version DOI `10.5281/zenodo.23569082` and concept DOI `10.5281/zenodo.23569081`, and with the title, the author's ANU affiliation and ORCID, the description, the keywords and the MIT license as `CITATION.cff` gives them. Two things differ from what was expected. The record's version is `v0.1.0`, the tag name, and not the `0.1.0` written in `CITATION.cff`, so the version Zenodo shows comes from the tag; `test/test_metadata.jl` and `RELEASING.md` say it comes from `CITATION.cff`, which this record contradicts. And its publication date is 2026-10-22, the UTC date of the release.

Afterwards (`3dc9a8f`) the concept DOI went into `CITATION.cff` as `doi`, which GitHub's "Cite this repository" reads and Zenodo ignores, so it cannot clash with the next version's DOI; and into a badge and a citing sentence at the top of the README, which is also the front page of the documentation site. Not done yet: registration in Julia's General registry, and the TagBot and CompatHelper workflows that go with it.
