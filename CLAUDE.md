# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## Overview

Honghu is a 3D radiation-magnetohydrodynamics code in pure Julia. It solves the Euler equations, or ideal MHD with constrained transport (HLLD or LLF, Quokka's Q26 EMF and LD04 averaging), with a method-of-lines scheme (HLLC or LLF) and two-moment (M1) radiation — grey, or in `NG` frequency groups — with an HLL solver and an IMEX PD-ARS integrator. It exists as a bench for prototyping algorithms and test problems destined for Quokka, so structural fidelity to Quokka is a design goal: a kernel written here should transliterate across, and back. The algorithms follow [Quokka](https://github.com/quokka-astro/quokka), whose source sits at `/Users/u1149259/softwares/quokka/quokka-local` and is the reference to check against when a numerical detail is in doubt. [pyro2](https://github.com/python-hydro/pyro2), the Python teaching code whose style of short kernels, built-in problems and one-call runs Honghu follows (README, "Why Honghu"), is cloned at `/Users/u1149259/softwares/pyro2`.

## Commands

```bash
julia --project=test/ka -e 'using Pkg; Pkg.instantiate()'  # once: KernelAbstractions and FFTW for the suite
julia --project=. -t 4 test/runtests.jl             # full suite, ~2.5 min
julia --project=. -t auto test/runtests.jl --figures # ... and redraw docs/figures/
julia --project=. -t auto examples/sod_1d.jl        # run an example (writes a figure)
julia --project=. -t 4 examples/irsla_paper.jl --outdir=DIR [section ...]  # every number of the ARSA paper's Sec. 5
julia --project=. -t 8 examples/stromgren_sphere.jl [1|2] [n] [octant]  # Iliev et al. (2006) Test 1 or 2, centred 64^3 by default
julia --project=. -t 8 docs/photoionization-experiments/measure.jl  # the tables of docs/photoionization-findings.md, parts 1 to 3 (writes measure.txt)
julia --project=. -t auto docs/make_figures.jl      # regenerate README and guide figures (names select some; `mhd` the MHD guide's)
julia --project=. examples/mhd_shock_tubes.jl       # Brio-Wu and Ryu-Jones 2a against Quokka's runs in test/data/quokka
julia --project=. -t auto examples/orszag_tang.jl [n]  # the Orszag-Tang vortex to t = 0.5
julia --project=. -t auto examples/spherical_collapse.jl [n]  # Quokka's SphericalCollapse, 32^3 to t = 0.05
networks/regenerate.sh --jaff-path ~/softwares/quokka/jaff  # regenerate the chemical networks with JAFF
julia --project=. -t auto docs/make_animations.jl   # regenerate README GIFs
julia --project=. docs/make.jl                      # build the docs site into docs/_site (needs quarto)
julia --project=. -t 1 test/benchmarks.jl           # README's per-CPU cost table at 128^3 (n as an argument)
julia --project=. -t 32 test/benchmarks_parallel.jl [n] [--passes] [--tile=a,b,c|none]  # Sedov thread scaling
julia --project=test/gpu -t 8 test/gpu/gpu_sweep.jl [n]  # the hydro sweep on a CUDA GPU against the CPU (instantiate test/gpu first)
julia --project=. -e 'include("src/Honghu.jl")'     # syntax check without precompiling
```

## Scripts and figures

Examples share `examples/common.jl`, which handles the flags (`--no-plot`, `--outdir=DIR`), leaves positional arguments in `OPTS`, sets `GKSwstype` for headless GR, and exposes `PLOTTING`, `outpath`, `saveplot` and `plotting_note`. A new example should `include` it, guard its plotting block with `PLOTTING`, route every output path through `outpath`, and end with `plotting_note()`.

Figures are **on by default** in examples: an example you have to post-process by hand is not much of an example. They are **off by default** in the test suite, because re-running every problem at production resolution costs a couple of minutes and writes files into the repo; `--figures` (or `HONGHU_FIGURES=1`) turns them on, and runs `docs/make_figures.jl` in a subprocess so its globals cannot collide with the test session.

Prefer building example figures out of `plotstate` / `plotpanels` rather than raw Plots calls. It keeps the examples short and doubles as documentation for the plotting API.

## Documentation site

`notes/` holds development records that stay in the repository but are not on the site, such as `notes/performance-findings.md` with its scripts in `notes/performance-experiments/`. A record meant for the site goes in `docs/` and in `NOTES`.

`docs/make.jl` writes one reference page per group of source files (its `PAGES` table) from the docstrings, uses the README as the front page and the hand-written pages in `docs/` listed in its `NOTES` as further pages, renders them with Quarto, and publishes every page twice: as HTML and as its own source, `<page>.md`, with `honghu-docs.md` bundling them all. CI deploys it to GitHub Pages from `main`. The build is strict, and three things fail it: a `[`name`](@ref)` whose target has no docstring, a file in `src/` with a docstring but no entry in `PAGES`, and any relative link or anchor in the output that does not resolve. So a new source file needs a line in `PAGES`, and a cross-reference to an undocumented name needs the docstring, not the brackets removed. `docs/documentation.md` (also a page on the site) explains how the system works and how to update each kind of page.

**After every edit to `README.md`, run `julia --project=. docs/make.jl --generate-only`.** The site's front page, `docs/index.qmd`, is a git-ignored copy of the README that this command rewrites, together with the reference pages; without it, `quarto preview docs` and the next render show the old README.

Each physics module gets a **physics guide**, a hand-written page in the site's Physics menu that starts with the governing equations and then gives the numerical method at the level of techniques (operator splitting, the method of lines, error-controlled integrators), and links into the module's generated reference page rather than repeating the docstrings. Which file or type does what, and implementation details, belong to the reference, not to the guide. `docs/photochemistry.md` is the first and the model for the rest. Its Test problems section documents each problem with the template in `docs/documentation.md` ("A test problem": a setup table of physics, domain, initial and boundary conditions, source, evolution, reference and how to run it, then a figure and an error table), and every figure and number there is made by a function in `docs/make_figures.jl`. When a module's physics or algorithm changes, its guide changes in the same commit.

## Branches and worktrees

Never edit `main` directly. Implement every feature on its own branch, in its own worktree under `.claude/worktrees/`, and leave the main checkout on `main`:

```bash
git worktree add .claude/worktrees/<name> -b feat/<name>
```

The feature lands on `main` as one squash commit once the suite passes.

## Releases

`RELEASING.md` is the procedure. Zenodo archives every published GitHub release, takes its metadata from `CITATION.cff` and its version from the tag, so the version is written in `Project.toml`, `CITATION.cff` and the tag alike, and `CHANGELOG.md` needs a section for it; `test/test_metadata.jl` fails if the three files disagree. Record each user-visible change in the changelog's newest section as it is made, not at release time.

## Dependencies

**Use a package when it earns its place.** There is no prohibition here, and no
credit for hand-writing something a library does better. Justify the choice, put
it in the right tier, and move on.

The tiers, strongest preference first:

| Tier | What goes there | Cost to a user who doesn't use it |
|:---|:---|:---|
| `[weakdeps]` + `ext/` | a feature a user can plausibly not want at all — plotting, IO formats, analysis | nothing |
| `[extras]` / test target | anything used only by the test suite | nothing |
| `[deps]` | anything the package itself calls, on any path a user might take | load and precompile time, paid by everyone, every run |

Prefer a weak dependency when the feature is genuinely optional, because the
extension mechanism makes that free: the methods appear when the user loads the
package and are absent otherwise. `src/plotting.jl` is the pattern — stubs and
docstrings in `src/`, implementations in `ext/`, and a fallback that tells the
caller which package to load rather than throwing `MethodError`. **`Plots`** is
the worked example, and now the only one: the four plotting entry points live in
`ext/HonghuPlotsExt.jl`, and a compute node never pays for the ~100-package
plotting stack.

`OrdinaryDiffEq` used to be the second, and is not any more. It is a hard
dependency, and the reasoning is worth keeping because it is what the tiers
actually mean:

- Two things need it. `RosenbrockChem`, the default chemistry integrator, is one
  reused OrdinaryDiffEq integrator per workspace, so every photoionization run
  calls it. The other is `AdaptiveCoupling`, the error-controlled reference, and
  it is the only coupling path that *can* need it: the other two eliminate the
  group block algebraically, which is possible after an implicit step is taken
  and not along an ODE trajectory. A solver behind an extension boundary is one
  that most checkouts never run: OrdinaryDiffEq was simply not installed here,
  `test_coupling_adaptive.jl` skipped itself, and the suite reported a clean 1027
  passes with a third of the coupling code unexercised. A dependency that is
  *required for a code path* does not belong in `[weakdeps]`, whatever it costs.
- What it costs, measured: `using Honghu` goes from 0.035 s to 1.53 s, and a
  fresh install precompiles ~190 packages instead of none. Wall time of a run is
  unaffected. That is real and it is the price of the decision.
- One `[deps]` entry, not three. It used to be three: OrdinaryDiffEq 7 is a slim
  meta-package that exports only Tsit5, the Verner methods, `Rosenbrock23`,
  `Rodas5P` and `FBDF`, so `ImplicitEuler` had to come from `OrdinaryDiffEqSDIRK`
  and `NLNewton` from `OrdinaryDiffEqNonlinearSolve`. Both went with
  `ImplicitEulerStepper`. Removing them changed the manifest not at all, since
  they were already inside OrdinaryDiffEq's closure — but naming a package in
  `[deps]` says this code calls it, and it no longer does.
- **Import selectively.** `using OrdinaryDiffEq: ODEProblem, ODEFunction, solve,
  successful_retcode, Rosenbrock23, init, solve!, reinit!, SciMLLogging` and
  not `using OrdinaryDiffEq`, because it exports `step!` and so does this
  package; a blanket import would make `step!(sim)` ambiguous for every user with
  both in scope. The first five names are `AdaptiveCoupling`'s (`Rosenbrock23` is
  the default algorithm of `RosenbrockChem` too), and `init`, `solve!`, `reinit!`
  and `SciMLLogging` are `RosenbrockChem`'s: it builds one integrator per
  workspace and re-aims it at each cell, and passes `SciMLLogging.None()` so that a
  failing cell is reported through its `ChemStats` and not by a warning per cell.
  `using LinearAlgebra: lu!, ldiv!` is there for the same reason as the first
  (`dot` and `norm`), and `using LinearSolve: SimpleLUFactorization` takes the one
  name that is used; the comments in `src/Honghu.jl` say why for each, and the
  list there is the one to keep this in step with.

`SciMLBase` and `BracketingNonlinearSolve` are the other two: `BracketedCoupling`
hands its one scalar equation, per cell, per step, through SciMLBase's
`IntervalNonlinearProblem` interface to BracketingNonlinearSolve's `Brent`. Both
were already inside OrdinaryDiffEq's closure and already loaded, so they cost
nothing.

`BracketingNonlinearSolve` is the worked example of a library measured in an
inner loop, found wanting, fixed upstream and taken back. It was adopted first,
after a gate measured 0 bytes per solve and no failures over the 240-cell
sweep. Its `Brent` then turned out to be a transcription of textbook pseudocode
rather than of Brent's algorithm: no minimum step, and `f(c)` recomputed every
iteration. On the coupling's equation that meant 20.1 evaluations a cell and 70
in the worst, against 7.7 and 12 for an in-tree `ZBrent` of about 60 lines, so
`ZBrent` became the default and the package went test-only. The fix went
upstream (SciML/NonlinearSolve.jl#1340, released in 1.12.8). Measured again on
the sweep, the library's `Brent` matched `ZBrent` in every count, answer and
timing, so `ZBrent` was deleted and BracketingNonlinearSolve is back in `[deps]`
with compat 1.12.8 (`docs/coupling-new-method.md` §5.6). `test/test_rootfind.jl`
pins the two properties that made the difference, one evaluation per point and
the minimum step, on the library's `Brent`, so a release that lost either fails
the suite. Two things about bracketing
root-finders that are easy to get wrong, both handled in
`solve_coupling(::BracketedCoupling, …)`:

- **Every method stops on bracket width, never on the residual.** Where the
  residual is what you promise — here it is the cell's energy-conservation
  error — the tolerance has to be converted by the function's derivative, or the
  promise silently loosens by that factor.
- **A function argument that is only passed through is not specialised on.**
  `_energy_bracket(G::F, s) where {F}` rather than `(G, s)`: without the type
  parameter the same code allocated 2.8 kB a cell.

`LinearSolve` is there for a measured reason, and for one name. `RosenbrockChem`,
the default chemistry integrator, is one reused OrdinaryDiffEq integrator per row
of cells, and it solves a 4x4 linear system at every stage. The integrator's
default factorisation and solve call OpenBLAS (`dgetrf`, `dgetrs`), whose buffer
allocation takes one global lock on every call, so the threads of the chemistry
step queued behind it: one `24^3` step took 85 ms on one thread and 184 ms on four,
2.2 times *slower*. `GenericLUFactorization` does not help, because its solve is
still `dgetrs` (76 and 176 ms). LinearSolve's `SimpleLUFactorization`, a dense LU
written in Julia, takes 74 and 20 ms with the same step counts and the same answer
(four cells from cold neutral to hot ionized agree to `7e-9` or better).
It was already inside OrdinaryDiffEq's closure, so it adds no package; it is
named in `[deps]` because `src/Honghu.jl` calls it. `AdaptiveCoupling`'s default
`Rosenbrock23()` has the same OpenBLAS default and is probably slowed in the same
way when run threaded; that was not measured, and not changed.

The `[deps]` list is `Printf`, `Dates`, `LinearAlgebra` (all stdlibs),
`OrdinaryDiffEq`, `LinearSolve`, `SciMLBase` and `BracketingNonlinearSolve`. The bar for `[deps]` is still real — this code is
meant to run on compute nodes where a large tree is a liability — but it is a
bar, not a wall, and "the package calls it" clears it.

Three things were considered and written in-tree instead, each on merit rather
than principle, and each is worth revisiting if the calculus changes:

- `StaticArrays` — would replace `src/staticvec.jl`, 58 lines that are already
  allocation-free and deliberately *not* an `AbstractArray` so a stray broadcast
  cannot allocate. Note that this one is now *load-bearing* for the ODE solvers:
  an `SVec`'s element type is fixed, so no dual number can flow through
  `coupling_rhs`, which is why they are handed an analytic Jacobian and `tgrad`.
- `HDF5` / `WriteVTK` — would replace a validated ~200-line writer in
  `src/output.jl`.
- a generic nonlinear solver — the arrowhead elimination in `src/newton.jl` is
  `O(NG)` and forms no matrix, and `QuokkaCoupling` around it is 0 bytes and
  ~1 μs a cell. `ImplicitEuler` was in the tree for a while as the measurement of
  that claim rather than an assertion of it — at four groups it was 10 kB and 8×
  the wall time for the same answer to the same tolerance — and it is now gone
  with `DirectCoupling`; the numbers are in `docs/coupling-findings.md` §7.

What has not changed: keep hot kernels allocation-free, and don't let a
dependency into an inner loop without measuring what it costs there. The package
default, `BracketedCoupling`, allocates nothing per cell -- it reduces the step
to one scalar unknown, so it does not even reach `src/newton.jl`, and the
root-finder it calls was measured at zero bytes before it was let in.

## Source layout

Include order in `src/Honghu.jl` matters, because later files use types defined earlier.

| File | Contents |
|:---|:---|
| `staticvec.jl` | `SVec{N,T}`, a stack-allocated fixed-size vector. Deliberately *not* an `AbstractArray`, so a stray broadcast cannot allocate. |
| `newton.jl` | The linear solve of one Newton step on a bordered (arrowhead) system — `ArrowheadSolve`, `DenseSolve`. No physics: the caller supplies the four Jacobian blocks. `QuokkaCoupling` is the only caller left. |
| `constants.jl` | `CGS` submodule. The code itself is unit-agnostic. |
| `planck.jl` | The normalised incomplete Planck integral (two series, no table), `RadiationGroups`, the group centres and the Planck fractions. Included before `opacity.jl`, which needs the group type. |
| `eos.jl` | `AbstractEOS`, `IdealGas`. Energies are volumetric; `cv` is specific. |
| `opacity.jl` | `AbstractOpacity` and four concrete laws. Planck / energy / flux means are distinguished; `dkappa_dT` is the optional temperature derivative the coupling's exact Jacobian needs. |
| `dust.jl` | `AbstractDustModel`, `NoDust`, `BateKetoDust`: whether the radiation couples to the gas or to dust in instantaneous equilibrium, and the Keto & Field collision rate between dust and gas. The model only; the solve is in the coupling files. |
| `rsla.jl` | The rule that makes the reduced speed of light local: `AbstractChatLimiter` (`ConstantChat`, `StabilityBound`, `OpticalDepthFit`), the `LocalCell` it reads, the pointwise `chat_factor`, and the `per_group` / `flux_form` traits. The array drivers that apply it are in `radiation_system.jl`, as `source_terms.jl` holds the loop over cells for `coupling.jl`'s physics. |
| `coupling.jl` | `AbstractCoupling`, `CouplingState`, and the coupling physics in three layers: `coupling_coefficients` (the per-group emission rate and absorption coefficient — the single source of truth), `coupling_rhs` / `coupling_jacobian` built from it for the ODE, and `group_energies` / `energy_balance` built from it for the scalar reduction. |
| `coupling_solvers.jl` | The two one-step solvers: `BracketedCoupling` (the default; its scalar equation goes to a bracketing root-finder, BracketingNonlinearSolve's `Brent` by default, in `E_gas` without dust and in `T_d` with it) and `QuokkaCoupling`. |
| `coupling_ode.jl` | `AdaptiveCoupling`, the error-controlled reference solve, and the `ODEFunction` it is written against. |
| `grid.jl` | `CartesianGrid`, sweep index ranges, and the threading helpers `threaded_jk` / `reduce_max_jk`. |
| `poisson.jl` | `MultigridPoisson`: cell-centred geometric multigrid for `L phi = b`, periodic or Dirichlet per direction (AMReX's `maxorder` ghosts), V-cycles of red-black Gauss-Seidel, BiCGStab at the bottom, AMReX's stopping rule. No physics. |
| `openbc.jl` | `OpenBoundaryPoisson`: isolated boundaries by James's method as AMReX's `OpenBCSolver` (two `MultigridPoisson`s, block moments to order 7 in 3D, a direct log sum in 2D, exact boundary values in 1D). |
| `launch.jl` | `launch!(backend, box, f, args...)`, the one launch point of the cell kernels (AMReX's `ParallelFor`), and its backends: `CPUThreads` (rows over threads, the default), `CPUSerial` (inside a tile's task), `KABackend` (KernelAbstractions; its method is in `ext/HonghuKernelAbstractionsExt.jl`). |
| `variables.jl` | State-vector layout and pointwise conversions. |
| `boundary.jl` | `BoundaryCondition` subtypes and ghost filling. |
| `magnetic_field.jl` | `MagneticField` (`sim.B`, the face-centred field), `cell_centred_field`, `magnetic_energy` (the one helper every internal-energy site calls), `fast_magnetosonic_speed`, the face ghost fill (periodic, and outflow as Quokka's diode condition) with `mhd_ghost_energy!`, the initial field from keys or a vector potential, and `divergence_b`. |
| `limiters.jl`, `reconstruction.jl` | Slope limiters; `PCM` / `PLM` / `PPM`. |
| `riemann/state.jl` | `HydroState` (field names match `quokka::HydroState`, the transverse field `by`, `bz` included), `AbstractRiemannSolver`, the `riemann_flux` generic, `AbstractMHDRiemannSolver` and its `mhd_flux` generic, and the direction permutation helpers. |
| `riemann/hllc.jl`, `riemann/llf.jl` | One solver per file, mirroring Quokka's `HLLC.hpp` / `LLF.hpp`. Pointwise, canonical (normal = x) form. |
| `riemann/llf_mhd.jl`, `riemann/hlld.jl` | The MHD solvers, Quokka's `LLF_mhd.hpp` / `HLLD.hpp` line for line; each returns the flux and the two bounding speeds. |
| `riemann/hll_mhd.jl` | `HLLMHD`: the HLL flux inside `HLLD.hpp`, with HLLD's speeds, as a solver of its own for benchmarking HLLD; no Quokka counterpart. |
| `riemann_radiation.jl` | M1 closure, Eddington tensor, `hll_radiation` (its `epsE` is the optional wave-speed correction). |
| `hydro_system.jl` | `Floors`, `cons2prim!` / `enforce_floors!`, the flux sweep, flux divergence, hydro CFL; the carbuncle input `_transverse_jump`, shared with the MHD sweep. |
| `tiling.jl` | The hydro sweep driver: `hydro_sweep!` runs the three cell kernels box by box (`_sweep_box!`), either tiled on the CPU (`tile_boxes`, a `TileArray` per task, AMReX's `Array4`) or as one whole-grid box on the workspace's backend, which is how a GPU runs it. Bit-identical either way. `Simulation(tile = :auto)` tiles from `TILE_MIN_THREADS` threads, and never on Apple Silicon, where it was measured slower. |
| `mhd_system.jl` | Constrained transport: `MHDWorkspace` (the face arrays of `alpha^±` and `u*`, the edge EMFs, `B0`), the untiled MHD sweep (`_mhd_sweep!`, `_mhd_flux_cell!`), the Q26 + LD04 EMF kernel (`_emf_cell!`), the induction update, and `mhd_riemann_ghosts`. |
| `radiation_system.jl` | `RadiationPhysics`, the group layout (`ngroups`, `nradvars`, `gbase`), state repair, the HLL flux sweep, radiation CFL, the two drivers of the `chat` limiter (`update_chat!`, `energy_exchange_dt`), `scale_by_phi!`, and `floor_rad_energy!`, the only repair allowed before a coupling solve. |
| `source_terms.jl` | The implicit matter-radiation coupling — the hardest file. Two drivers, chosen by dispatch on `NG`: the grey 2×2 Newton written out inline, and `multigroup_source_step!`, which hands each cell to an `AbstractCoupling`. |
| `chemistry.jl` | `AbstractNetwork`: what is evolved in one cell, with no integrator in it. The state is `u = [n_s, E, (N_b, f_b)]` in JAFF's order; this file holds what every network shares (`NetworkOptions`, unpacking with the clamp, the temperature with `isothermal` and `Tmin`, the frozen-temperature Jacobian correction, the tolerance scales) and calls the generated `jaff_rhs!` / `jaff_jacobian!`; also `ChemCell`, `ChemStats` and `AbstractChemSolver`. Emission, applying the flux factor and the clamp at zero are deliberately not terms of the ODE; they belong to the grid driver. |
| `chemistry_solvers.jl` | The two integrators, written against `chem_rhs!` and `chem_jacobian!` and restating no physics: `RosenbrockChem` (the default; one reused OrdinaryDiffEq integrator per workspace, with LinearSolve's `SimpleLUFactorization`) and `BackwardEulerChem` (one Newton-solved backward-Euler step with a line search, 0 bytes per call, reports non-convergence). |
| `networks/` | Networks generated by JAFF's `honghu` template, one module per file: `HydrogenIliev1`, `HydrogenIliev2`. Never edited by hand; their sources are in the top-level `networks/`, and `test/networks/` holds a test-only one. |
| `chemistry_step.jl` | `Photochemistry` and `chemistry_step!`, the grid driver: one workspace per interior `(j, k)` row, and in each cell the emission, the solve and the write-back to the scalars, the gas energy, the band and its flux. |
| `integrators.jl` | SSP-RK tableaux and the IMEX PD-ARS constants. |
| `particles.jl` | The particle framework: `PARTICLE_COMPONENTS` (the vocabulary), `AbstractParticleType` with `particle_components` / `particle_physics`, `Gravitating` (Quokka's CIC particles), `ParticleSet` (a type's storage, a `NamedTuple` of vectors), `AbstractParticlePhysics` and its hooks, `CICGravity`, `add_particles!` / `remove_particles!`, the drift, the boundaries, `particle_timestep`, `particle_totals`. |
| `gravity.jl` | `SelfGravity`, `GravityWorkspace` (the solver, chosen by `gravity_boundaries`, and the density its potential was solved for), the kick `_gravity_kick_cell!`, `apply_gravity!`, `update_potential!`, and `_step_quokka_order!` for comparing with Quokka. |
| `particle_mesh.jl` | The particles' side of gravity: the CIC stencil (`_cic_axis`), `deposit_particles!` (serial, ghost layer folded back), `particle_acceleration!` and the kick. |
| `simulation.jl` | `Simulation`, workspaces, right-hand sides, stage drivers, `run!`. |
| `output.jl` | VTK, text line-outs, `write_particles`, checkpoints (format 4: the face-centred field after `U` and `R`, then the particles). |
| `plotting.jl` | `field` / `available_fields` / `coordinates`, plus the stubs and no-Plots fallbacks for the four plotting entry points. |
| `metrics.jl` | `relative_l1` / `relative_l2` and the `default_metrics` generic. |
| `compare.jl` | `compare`, `ComparisonTable`, and the table reader/writer. |
| `problems/` | Built-in test problems and the exact Riemann solver. |
| `problems/stromgren.jl` | The Stromgren tests of Iliev et al. (2006): `stromgren_iliev`, `ionized_radius`, and the two reference radii `stromgren_radius_analytic` and `stromgren_radius_finite_c`. |
| `problems/particles.jl` | `binary_orbit`, `binary_state`, `oscillation_in_sphere`, `oscillation_omega2`. |
| `problems/gravity.jl` | `jeans_wave` and `jeans_amplitude`, and `spherical_collapse` (Quokka's `SphericalCollapse` without particles). |
| `problems/mhd.jl` | `brio_wu`, `ryu_jones_2a` (Quokka's states), `orszag_tang`, `alfven_wave` (Toth's oblique circularly polarised wave). |

`ext/HonghuPlotsExt.jl` sits outside `src/` and is loaded by Julia's extension mechanism when Plots is present; `ext/HonghuKernelAbstractionsExt.jl` likewise with KernelAbstractions.

## Invariants to preserve

**Interface convention.** Face `f` along direction `D` is the *low-side* face of cell `f`. So `qL[f]` is extrapolated from cell `f-1`, `qR[f]` from cell `f`, and the interior cells `lo:hi` are bounded by faces `lo:hi+1`. This is Quokka's convention; do not flip it.

**Array layout.** All state arrays are `(nvar, i, j, k)`. Variable index first means a cell's components are contiguous in Julia's column-major order, which is what the Riemann solvers want. Loop `for i in ir, n in 1:nvar` so `n` varies fastest.

**Degenerate directions.** `n[d] == 1` means direction `d` is inactive: zero ghost cells, skipped sweeps, no boundary condition needed. Anything that indexes `j±1` must check `grid.active[d]` first, or it will read out of bounds.

**Ghost width.** `nghost = max(required_ghosts(reconstruction), required_ghosts(radiation_reconstruction))`, minimum 2, and with MHD at least `mhd_riemann_ghosts(reconstruction) + 1` (2, 3, 4 for PCM, PLM, PPM): the MHD sweep solves Riemann problems that many rows into the ghosts across it, and the carbuncle input of the outermost row reads one cell further. The minimum-2 rule exists so the reconstruction sweep can write `qL` at cell `hi+1` without leaving the array; PCM does not need the extra cell but gets it anyway.

**Momentum index.** The momentum component for direction `d` is at index `d+1` in *both* the hydro and the radiation state vector. `fill_ghosts!` relies on this to serve both systems with one implementation. The hydro arrays now carry the mass-scalar rows after the five hydro variables, so every internal ghost fill of the gas state (`sim.U` and its Runge-Kutta stage copies) passes `momentum_blocks = 1`: the default, `size(A, 1) ÷ NRAD`, would read the scalar rows as extra momentum blocks and flip them on a `Reflecting` wall.

**Conversion kernels are read-only.** `cons2prim!` and `rad_cons2prim!` only read the conserved state; projecting onto the admissible set is a separate operation, `enforce_floors!` / `enforce_rad_floors!` / `amend_rad_state!`. This mirrors Quokka's split between `EnforceLimits` and its `const`-qualified `ComputePrimVars`, and it is not stylistic: the two used to be fused, so *reading* a diagnostic field repaired the state being read, uncounted, and two runs differing only in plotting cadence could disagree. Cost of the split is ~3% of a step. `test_hydro.jl`'s "diagnostics do not perturb the state" is the guard. Never floor inside a conversion, an accessor, or `timestep`.

**The state is admissible between steps.** `step!` and `set_initial_conditions!` both end with `enforce_state!`, so every diagnostic, every output writer and `timestep` can assume `U` and `R` are physical. Intermediate Runge-Kutta stages are *not* covered — that is why the right-hand sides still floor on entry. `set_initial_conditions!` must fill ghosts before enforcing; ghost cells are uninitialised memory until the boundary conditions have run once.

**Direction permutation.** For a sweep along `D`, the canonical transverse directions are `_tdir1(Val(D))`, `_tdir2(Val(D))` in cyclic order (1→2,3; 2→3,1; 3→1,2). These are written out as literal methods rather than computed, so they constant-fold.

## Performance rules

The inner loops must stay allocation-free, and the threaded ones race-free. Three traps have already bitten this code:

1. **Closures inside the cell loop box their captured variables.** An `ntuple(Val(3)) do a … end` in `source_terms.jl` captured Newton-loop variables that were assigned in several places, so Julia boxed them; every assignment then heap-allocated. That cost 406 MB and 200 ms per source step at 32³. Write such kernels out component by component instead.
2. **Threaded reductions must not use `threadid()`.** `Threads.@threads` defaults to dynamic scheduling, so `threadid()` is not stable across a chunk. `reduce_max_jk` writes partial results to distinct slots keyed by the loop index instead.

3. **A spawn loop must not assign a name the function also assigns elsewhere.** `hydro_sweep_tiled!` once destructured each task's scratch inside its `@sync for c … Threads.@spawn` loop, while its one-task branch assigned the same names: the locals were then shared across iterations, boxed, and the tasks raced on one scratch. Pass the chunk number and let the task fetch what it owns (`_sweep_chunk!`). Kernels launched through `launch!` take their arguments explicitly, never by capture, which rules this out for them by construction. The allocation test cannot see this (bytes per task, not per cell); the bit-identity tests of `test/test_parallel.jl` with several threads do.

`test/test_performance.jl` guards the first two: it asserts that every hot kernel allocates under 8 bytes per interior cell, and that allocation per step does not grow with the grid. Those are the tests that would have caught the boxing bug, so extend them whenever you add a kernel. The one accepted exception is the default chemistry integrator: `chemistry_step!` with `RosenbrockChem` allocates about 350 bytes per cell inside OrdinaryDiffEq's `reinit!` and `solve!`, and the test only bounds it (under 2 kB per cell); with `BackwardEulerChem` it is held to the 8 bytes.

When changing a hot kernel, check with

```julia
a = @allocated some_kernel!(args...)   # after one warm-up call
```

and profile with `Profile.Allocs.@profile sample_rate=0.02` if it is non-zero. `test/benchmarks.jl` gives the per-kernel timing breakdown.

**Whole-grid passes are bandwidth-bound past about 8 threads.** On a 32-core node a pass that only streams arrays scales 3-4 times, while the HLLC arithmetic scales 18 times. So the hydro sweep is tiled (`src/tiling.jl`), and a new kernel that adds a whole-grid pass costs more than its arithmetic suggests. **Kernels are written for one cell and launched.** A hydro sweep kernel is an `@inline` function of one cell or face, `f(i, j, k, args...)` (`_reconstruct_cell!`, `_hydro_flux_cell!`, `_divergence_cell!`), run through `launch!` on a backend; the whole-grid kernels, the tiled CPU sweep and a GPU all run the same functions. Such a kernel writes only its own cell, takes every array as an argument (so a backend can move it to a device), and tests no loop-invariant flag at run time: lift it to a type (`Val(overwrite)`) before the launch, as `Val(D)` is. `test/test_portable.jl` runs whole simulations through `KABackend(KernelAbstractions.CPU())` and requires `==` with `CPUThreads`; `test/gpu/gpu_sweep.jl` runs the sweep on a CUDA GPU. `test/benchmarks_parallel.jl` is the scaling benchmark and `docs/parallel-findings.md` the record.

Directional kernels take `Val(D)` so `D` is a compile-time constant. Call them from an explicit `grid.active[1] && sweep!(…, Val(1))` chain, never `for D in 1:3` with a runtime `Val(D)`.

## The implicit source term

`radiation_source_step!` solves, per cell, a 2×2 Newton-Raphson system in `(Eint, Rex)` where `Rex` is the energy transferred from gas to radiation over the step. Using `Rex` rather than `Erad` as the second unknown is what keeps the iteration conditioned from optically thin all the way into equilibrium.

Structure, and why each piece is there:

- The **outer loop** exists only for the lagged `v·F` work term; with `beta_order = 0` or hydro disabled it runs once.
- `tau = dt * rho * kappa_P * chat` is the optical depth across `chat*dt`. When `tau` is negligible the residual can never be balanced, so there is an explicit optically-thin shortcut. Without it the iteration burns all 100 steps in transparent cells.
- The Jacobian of *this* driver holds `kappa_P/kappa_E` fixed — it drops `d(kappa_P/kappa_E)/dT`. The residual does not: the opacity is re-evaluated at the current iterate's temperature every Newton step, as in Quokka. Dropping the derivative affects the convergence rate only, not the converged answer, because Newton still stops on the residual of the true equations.
- `J11 = -big` (a large finite number) rather than `-Inf` when `tau <= 0`: `Inf` arithmetic in the 2×2 solve produces `NaN`.
- Floors are applied at the end by moving energy between `Eint` and `Erad`, so total energy is still conserved.

Any change here must keep two tests passing: `matter_coupling` at `kappa = 1e9`, which takes one step a hundred million times longer than the coupling time, and `radhydro_shock`, the Lowrie & Edwards Mach 3 radiative shock. The second is the sensitive one -- its Zel'dovich spike only appears if the velocity-dependent coupling terms, the implicit solve and the shock capturing are all correct together, so it is the test that will catch a subtle regression here.

### The multigroup coupling solvers

`NG >= 2` does not use the driver above. It packs each cell into a `CouplingState` and hands it to an `AbstractCoupling` (`src/coupling.jl`, `src/coupling_solvers.jl`, `src/coupling_ode.jl`). Those solvers **do** carry the `dkappa/dT` term, so their Jacobians are exact:

- **`coupling_coefficients` is the single source of truth**, not `coupling_rhs`. It returns the per-group emission rate `rho kappa_P B` and absorption coefficient `rho kappa_E`, with `coupling_coefficients_dT` for their temperature derivatives, and everything else is built from it: `coupling_rhs` / `coupling_jacobian` for `AdaptiveCoupling`, and `group_energies` / `energy_balance` for the two one-step solvers. It is stated as that pair rather than as a rate because the group block of a backward-Euler step is linear in `E_g` *precisely when* the exchange has the form `emission - absorption * E_g`, and a solver that eliminates the block needs to see that, not a rate.
- **`BracketedCoupling` is the default.** It takes `E_gas` as its *only* unknown: `group_energy_values` solves the group block in closed form, `energy_balance` is the scalar equation left, and that equation is handed as a lambda to a bracketing root-finder from BracketingNonlinearSolve (`root_finder`, `Brent()` by default; the package's `ModAB()` and `Bisection()` plug in unchanged). No `1 + NG` system, no Jacobian assembly, no linear solve, zero bytes.
- **Three things the solve adds to a bare root-finder call, and each has a test.** The bracket is *marched outward from the old gas energy* by factors of two, because with a steeply temperature-dependent opacity the step can have several roots and a bracketing method returns one without saying which — on the wide bracket `[cv Tfloor, E_tot]` one sweep cell returned a gas energy 23 times the physical one, depending on the method. The *tolerance is converted*, because the library stops on bracket width in `E_gas` while the promise is on `G`, the energy-conservation error, which differs by `dG/dE_gas`. And `iterations` counts the march plus one per root-finder call, because the library does not report evaluations and counting them through the lambda allocates.
- **Why it is the default, and this is the thing to know before changing it.** The unreduced `(1 + NG)` Newton does not merely overshoot with a steeply temperature-dependent opacity — its Newton *direction* goes wrong, because it linearises about a state where the group block is unsatisfied and `E_g` is far from equilibrium with `T`. Over 240 cells spanning three opacity laws and `tau_cell` from 1e-4 to 1e12, `BracketedCoupling` fails none and `QuokkaCoupling` fails 75. `docs/coupling-findings.md` derives it in §5 and `docs/coupling-experiments/coupling_study.jl` reproduces every number.
- The reduction also makes the convergence test unconditional: `G` is a difference of energies with no `tau (B - E)` left in it to cancel, so nothing amplifies round-off by `tau_cell`. That is the failure Quokka's replaced base variables exist to avoid, avoided a different way — see §2 and §3 of the findings.
- `linsolve` belongs to `QuokkaCoupling` alone now; it is the only solver that forms a Newton system at all.
- Every distinct `CouplingState{NG,M,T,O}` makes OrdinaryDiffEq specialise its whole integrator stack again, ~2–3 s of compilation each. It is why the test suite defines its opacity helpers once at file scope, and why a run pays this once rather than per cell.
- `QuokkaCoupling` is a separate formulation and stays hand-derived. `R_g` is the integrated transfer, not a state variable, so there is no `dR_g/dt` to differentiate — it is a different discretisation, not a change of variables. It shares `coupling_rhs` (its opening guess is one explicit step of it) and nothing else. It is kept because Quokka runs it and structural fidelity to Quokka is a design goal here, and because it and `BracketedCoupling` agreeing is worth more than either alone: one unknown against `1 + NG`, sharing no residual, no iteration and no linear solve.
- The **opacity law travels on the state**, not a frozen pair of numbers, so `coupling_rhs` evaluates `kappa(T)` at whatever temperature it is called with. Without that the `dkappa/dT` term in the Jacobian would be the derivative of something the residual cannot see, and a Rosenbrock method would be worse off with it than without.
- An opacity supplies its derivative through `dkappa_dT` / `group_opacity_dT`, defaulting to zero. Zero costs iterations, not correctness. Measured on a `PowerLawOpacity`: the exact term cuts mean Newton iterations by 25–40% in the intermediate regime, and by nothing at all deep in equilibrium, where the correction is proportional to `B_g - E_g`.
- The optically-thin shortcut, the equilibrium-overshoot guard and `apply_energy_floors` are **not** ODE terms and are deliberately outside `coupling_rhs`. The header of `src/coupling.jl` says where each lives.
- The arrowhead elimination is an **assumption, not a truth**: it is exact only while groups exchange energy solely through the gas, which is a property of the terms in `coupling_rhs` today, not of radiation. `QuokkaCoupling` takes a `linsolve` (`AbstractJacobianSolve`) and **defaults to `ArrowheadSolve()`** — `O(NG)`, no matrix formed, zero bytes per cell. Defaulting to an assumption is acceptable only because this one is *checked*: `DenseSolve` solves the same system without it, and `test/test_radiation_multigroup.jl` asserts the two agree block by block and end to end. That cross-check is what licenses the default, and it exists because the failure would be quiet — Newton stops on the residual of the true equations, so a damaged matrix cannot converge to a wrong answer, only fail to converge and bump `newton_failures`. Add a term that couples groups directly (Compton redistribution, line overlap) and switch to `DenseSolve`, which needs only to write a block where it writes a diagonal; the arrowhead has nowhere to put the entries at all. **`group_energies` makes the same assumption and is worse off**: its closed form is a per-group scalar division, and a non-diagonal group block would leave no closed form at all, so `BracketedCoupling` would have to go rather than be adjusted.

### Dust-gas thermal coupling

`RadiationPhysics(; dust = BateKetoDust(coefficient = …))` makes the radiation couple to dust at its own temperature `T_d`, and the dust to the gas by collisions; the opacity law is then the dust's and the gas has none. `docs/coupling-new-method-dust.md` derives the method and holds the measurements. Four things to know before changing it:

- **The unknown is `T_d`, not `E_gas`.** Given `T_d`, `_eliminate_groups` gives the group energies unchanged and `energy_balance = 0` gives the gas energy, so `dust_energy_balance` leaves one equation, the gas equation. Total energy is conserved to round-off at every iterate, not only at the root. There is no "decoupled" regime and no threshold: Quokka's method divides by the collision coefficient, this one only multiplies by it, and `K = 0` is an ordinary case.
- **Convergence is tested on the state, not the residual.** The residual's collision term amplifies round-off in `T - T_d` by `dt K sqrt(T)`; with the residual test the sweep in `test_dust.jl` reports 127 of 432 cells unconverged, all correct. The test is instead how far `E_gas` differs across the root-finder's final bracket, which bounds the error of the returned state.
- **`BracketedCoupling` only.** Every other solver's `solve_coupling` is written for `CouplingState{…,NoDust}`, a fallback throws for a dust state, and `RadiationPhysics` refuses the combination. A grey run with dust goes through `multigroup_source_step!`, because the grey driver's inline Newton has no dust; the grey driver's dispatch is `NoDust` only, so grey runs without dust are untouched.
- **The flux update uses `res.Tdust`.** The flux-mean opacity and `B` in the `v/c` terms are evaluated at the dust temperature, as in Quokka. `CouplingResult.Tdust` is `NaN` without dust.

## The variable reduced speed of light

`chat` is a field, not a number: `sim.rw.chat[g, i, j, k]`, one value per cell and per group. `RadiationPhysics` carries a `chat_limiter` that sets it. `ConstantChat()`, the default, is the standard RSLA and a measured no-op, down to the ghost fills. `StabilityBound()` is the adaptive reduced speed of light approximation (ARSA) of He, Krumholz & Wibking, "An Adaptive Reduced Speed of Light Approximation" ([arXiv:2611.21353](https://scixplorer.org/abs/2026arXiv261121353H/abstract)), and this code is its reference implementation; the code and the example names still call it IRSLA. Every cell and group runs at the largest `phi = chat/c` that the PD-ARS step supports stably at the time step of the standard RSLA, `phi = min(1, max(phi0, beta / (c dt Lambda)))`, with `Lambda` the `stability_denominator`. `OpticalDepthFit` is the earlier two-parameter fitting form; it carries no stability bound and is kept to reproduce old results.

`examples/irsla_paper.jl` produces every number and data file of the paper's Sec. 5, one section at a time, and `examples/linear_waves_rhd.jl` the linear-wave test; `test/test_rsla.jl` pins each point below. `docs/rsla-findings.md` holds the measurements in two parts: *Standard RSLA* (S1–S4) for the global reduction on its own, and *ARSA* (A1–A9), where A1 is the method as `b287f03` left it and A2–A9 are the findings, measured with the earlier limiter, that led there. `git log archive/irsla-variable-chat-stage2` has the reasoning commit by commit; the branch is deleted, and the tag, also on GitHub, keeps its 21 commits.

Things about it that are not obvious from the code:

- **The bound is exact, and only for this scheme.** A von Neumann analysis of one PD-ARS substep with HLL transport finds that the grid-scale checkerboard is always the worst mode, and there the coupling splits into an energy block and a momentum block, each with a closed-form boundary `phi c dt [sum_d sigma_d/dx_d - chi/(2 + K)] <= 1`: `chi_E` and `K = 4 a T^3 kappa_P c dt / c_v` for the energy block, `chi_F` and `K` dropped (smaller by `(a/c)^2`) for the momentum block. A checkerboard grows at 1.1 times the bound and decays at 0.9 times it, in one, two and three dimensions. The optical depth enters as `chi / sum_d(1/dx_d)`; the earlier `chi dx_min` was `D` times too generous and grew a checkerboard by 1.06 to 1.88 per substep in 2D and 3D. Change the transport flux, the integrator or the coupling, and the bound has to be derived again; the checkerboard test is what will notice.
- **`phi` multiplies the time derivative, not the flux divergence.** With the default `flux_form = false` the sweep computes the unreduced HLL flux (`rad_fluxes!` is handed `chat = nothing`), and `scale_by_phi!` multiplies each cell's update by its own `phi`. Steady states are then exact for any `phi(x)`, the flux differences telescope in `E/phi`, and no interface value is needed. With `phi` inside the divergence the steady state solves `div F + F . grad(ln phi) = S` instead; on the Mach 5 shock a 5% ripple in `phi` raised the L1 error from 0.19% to 2.3%, worse than the RSLA. `flux_form = true` keeps that form, with the minimum of the two cells at each interface, for comparison only. For a uniform `phi` the two forms are the same scheme, and `ConstantChat` keeps the old path through the `chat` array so that it stays bit for bit.
- **The signal speed is the closure's, per direction.** `sigma_d = max(0.1, sqrt(T_dd))`, the speed `m1_flux` hands the Riemann solver, summed by `_signal_sum`. Under M1 it reaches one where the radiation free-streams, so a bound written with the P1 value `1/sqrt(3)` is `sqrt(3)` too generous in exactly the cells with no damping to spare; it made the Vaytet Marshak wave 130% wrong (findings A3).
- **The time step comes from the global `phi0`, never from the local `phi`.** Cells at `phi = 1` are the ones thick enough that the implicit exchange stabilises them, and shrinking `dt` for them would forfeit the point. No step restriction is needed for stability either: the standard RSLA is stable at its own step for any `P_rad/P_gas`, which is why `radiation_pressure_dt` was removed. Its replacement, `StabilityBound(energy_step = true)` through `energy_exchange_dt`, is opt-in and buys accuracy, not stability: in thick, radiation-rich cells the heat-capacity channel caps `phi` near `phi0/(sigma C_r)`, and a shorter step lifts the cap. It never goes below the CFL step of the unreduced scheme, where `phi = 1` is stable everywhere; without that floor `radhydro_pulse_dyn` asked for 9 times the substeps of running at `chat = c`. The limiter reads the `dt` actually taken, so the shortened last step of `run!` shows a larger `phi` than the run had; report `phi` from the last full step.
- **One `phi` per group, set once per IMEX substep.** `per_group(::StabilityBound)` is always true. What a local `phi` conserves, per cell or per group alike, is `e + sum_g E_g/phi_g`; the RSLA identity `Delta[e + sum_g E_g] = (1 - phi) Delta e` holds only for a globally uniform `phi`, so the per-cell default it used to justify bought nothing and was less accurate (Vaytet at `phi0 = 0.01`: 11.5% against 7.8%). `OpticalDepthFit(per_group = false)` keeps the old behaviour. `_stage_chat!` computes `phi` from the state at the start of the substep and both stages use it. That is what the bound assumes, and a `phi` changed between the stages would leave a residual `(E(2) - E^n)(1/phi_b - 1/phi_a)` in the conserved energy. Only the wave-speed correction's `chiF` is refreshed per stage.
- **Before the coupling solve, repair nothing the solve can absorb.** This holds for every limiter, the standard RSLA included. A thick cell at `phi = 1` runs at a local CFL number far above one, and its transport stage leaves `|F| >> cE` and sometimes `E < 0`. The solve divides the flux by `1 + chat rho kappa_F dt`, which turns it into the diffusion flux, and it returns a positive temperature whenever `e + sum_g E_g/phi_g > 0`. So `floor_rad_energy!` floors `E` only where that budget is not positive, and `amend_rad_state!` does the full repair after the solve. Clipping `|F|` first raised the error on the thick hot spot from 0.0003% to 0.80%; flooring `E` everywhere made the 64-cell Ensman shock 17 times worse than the RSLA. `Diagnostics` counts the two as `floors_presolve` and `repairs_postsolve`.
- **The wave-speed correction is for the standard RSLA only.** `RadiationPhysics(wavespeed_correction = true)` (Skinner et al. 2019, optional in Quokka) throws with any limiter but `ConstantChat`, because the bound does not hold for the corrected scheme: a thick cell at `phi = 1` beside a thin one grew by about `1e43` in 200 steps, and in a uniform medium modes near a quarter of the grid frequency grow where the radiation's inertia matters, which the checkerboard bound does not see.

`radhydro_shock_super`, the Mach 5 Lowrie & Edwards shock in the form of Quokka's `RadhydroShockSuper`, is the problem that shows the method (0.17% L1 against 3.39% for the RSLA); `radhydro_pulse_dyn` is the radiation-dominated one that exercises `energy_step`.

## Source terms

Two hooks, and they are not interchangeable.

`source` is a *radiation* energy source, consumed inside `radiation_source_step!` so that a stiff emission term is handled implicitly along with the rest of the coupling. `strang_sources` is the general operator-split hook, `f(sim, t, dt, order)`, applied at `dt/2` either side of the advance — the transliteration of Quokka's `addStrangSplitSources`, called from the same two places in the driver and with the same halved step.

Nothing is built on `strang_sources`. It is there so that cooling, driving or an external field can be added without editing `step!`, which is what the review of this code identified as the ceiling on "algorithm experimentation". Self-gravity is not built on it either: its half-kicks come before the forward call and after the reverse one (next section).

Two properties the tests pin, and that a change here must keep:

- The two half-steps are the trapezoid rule in time, so a source with a linear `a(t)` is integrated *exactly* and anything else is second order. A single full-step kick would be first order and the convergence test would catch it.
- `apply_strang_sources!` calls `enforce_state!` after the hook. A user source can push a cell out of the admissible set, and with hydrodynamics disabled the radiation coupling reads `U` before any right-hand side would floor it.

## Closures

`RadiationPhysics` carries a `closure`. `LevermoreClosure()` is the M1 default. `EddingtonClosure()` fixes `chi = 1/3`, cannot free-stream, and exists only so that reference solutions derived under the P1 approximation can be reproduced -- `radhydro_shock` and `radhydro_shock_super` need it, exactly as Quokka overrides `ComputeEddingtonFactor` for the same problem. Do not make it the default, and do not use it for anything with a directional radiation field.

## Photoionization chemistry

`Simulation(; chemistry = Photochemistry(net; solver, emission))` evolves a network in every cell after each IMEX radiation substep (`chemistry_step.jl`), with the species stored as mass scalars `rho X_s` that are renormalised to sum to `rho`. Networks are generated by JAFF (`/Users/u1149259/softwares/quokka/jaff`, its `honghu` template, which a PR to JAFF adds): `networks/<name>/` holds the `.jet`, the `.jet.jfunc` and a `jaffgen.toml` (label, bands, `mode = "nph"`, `rsl = "c_hat"`), and `networks/regenerate.sh` writes `src/networks/<name>.jl`. The built-in networks are `HydrogenIliev1` and `HydrogenIliev2`, which reproduce the hand-written `HydrogenOTSA` they replaced to 2e-8 (JAFF's band average of a flat cross-section over `[13.6, inf]`), the built-in problems are the Iliev et al. (2006) Stromgren tests (`Problems.stromgren_iliev`), and `docs/photoionization-findings.md` holds what was measured. Six things are not obvious from the code:

- **The network works in `N = n_gamma / phi`, Quokka's `N_Q`.** JAFF writes every photo rate as `c_hat sigma n_H0 photden`, so the driver hands it the photon density divided by `phi = chat / c` and adds the emission `q dt` to that (`phi q dt` photons). The gas then ionizes at `c sigma n_H0 n_gamma`, the band loses `chat sigma n_H0 n_gamma`, the budget `n_H+ + N` is conserved, "photons emitted equals `Ndot t`" holds for the integral of `N`, and the ionization equilibrium does not depend on `chat`. Using `c` on the gas side with the photon density itself gives a Stromgren volume proportional to `1/phi`.
- **The Jacobian JAFF writes is at constant `E`, and Honghu's temperature must be JAFF's.** It includes `dT/dn_s` through `T = E / (3/2 k_B sum_s n_s)`, every species counted (JAFF's default ideal gas, gamma = 5/3), so `_chem_temperature` must compute exactly that. Where `T` is frozen (isothermal, `Tmin`, no gas) `chem_jacobian!` converts it to constant `T`: column `n_s` plus `3/2 k_B T` times column `E`, then column `E` zeroed.
- **`ConstantChat` and `beta_order = 0` only.** `Simulation` refuses anything else, as it refuses thermal opacity in *any* group (not only the band's: the matter-radiation coupling takes the gas temperature from the constant-mu equation of state, which ignores the species and is off by up to a factor of 2 in ionized gas) and a gamma other than 5/3. The `StabilityBound` derivation has no photoabsorption term, so its bound does not cover this absorption, and the momentum that absorbed photons deposit is not modelled, which is what `beta_order > 0` would need.
- **The flux is carried by one factor per band.** JAFF writes one flux row per band, `d rflux/dt = -c_hat sigma n_H0 rflux`, linear, so it is a factor `f` that starts at 1 (0 where the band has no flux, or a dark cell would need a solve for nothing) and multiplies all three flux components after the solve; without emission in the ODE it equals `N_end / N_start` (Quokka's `SKIP_PHOTOCHEMFLUX`). The emission, applying `f` and the clamp at zero belong to the grid driver and are not terms of `chem_rhs!`; put any of them in the ODE and the two integrators stop solving the same problem. The emission is injected at the start of the substep, before the burn, so the step is first order: an opaque cell sits below its equilibrium ionization by about `alpha n x^2 dt / 2`.
- **Set `Erad` in the initial conditions.** Its default is `a_r T^4`, which puts about `1e12` ionizing photons per cm^3 in a `1e4` K box. A photoionization problem passes `Erad = 0.0` (the floor makes it `1e-30`), as `stromgren_iliev` does.
- **The heating per ionization of Test 2 overheats, and it is tied to the photon energy by hand.** `deltaE0` in `networks/hydrogen_iliev2` is `photon_energy - 13.6 eV`, Quokka's choice: 16.05 eV for the 29.65 eV band of Test 2, which Honghu passes as `photon_energy` and JAFF never sees, so the two are kept consistent by hand; the optically thin value for the `1e5` K blackbody is about 6.3 eV. Measured on Test 2, 2.5 times the heating raises the temperature of the ionized gas by only 11% to 14% and the radius by 0.8% to 2.2%. A single band has no spectral hardening either, so the Test 2 temperature profile is checked for its shape and not against data.

## Self-gravity

`Simulation(gravity = SelfGravity(G = ...))`. `docs/gravity.md` is the guide. Things that are not obvious from the code:

- **One solve per step, detected, not tracked.** The kicks change no density, so the closing solve of a step is the opening one of the next. `GravityWorkspace.rho_solved` is the interior density the potential was solved for, and `update_potential!` solves again only if `sim.U` differs from it bit for bit: a floor, a user's edit, a checkpoint, a user source that moves mass. Do not add a "dirty" flag; the comparison is one pass and cannot miss a case.
- **The palindrome.** Gravity, user forward, advance, user reverse, gravity. Moving the gravity kick inside the user's sources breaks the second order whenever they do not commute.
- **Warm start is the default without particles** (the user's choice), so a restart agrees with an uninterrupted run to the solver tolerance; `warm_start = false` restores bit-for-bit restarts. The default is `:auto`, resolved by `GravityWorkspace`: cold with gravitating particles, because a warm-started solve stops holding part of the previous potential, an error of one sign step after step, which drifted a binary's energy by 1-7% in three orbits at `reltol = 1e-5`, and saves almost no cycles when particles change cells every step (`docs/particles.md` §2.2). The potential is not in the checkpoint, on purpose.
- **Tolerances are AMReX's rule with one change.** On a periodic box `abstol` is scaled by the minimum of `4 pi G (rho - mean rho)`, the right-hand side solved, not by `|min 4 pi G rho|` as in Quokka, which left a 1e-4 Jeans wave with a residual a tenth of its right-hand side. A test that wants a tight solve must set `abstol = 0` as well as `reltol`, or `abstol` decides.
- **The potential's ghost layer is real.** Periodic: wrapped; Dirichlet: AMReX's `maxorder` polynomial; isolated: cells of the enlarged second solve. The kick's central differences at boundary cells read it.
- **James's method transliterates AMReX**, block size, margin (16 cells for cubic cells), order 7, 8-point interpolation and `maxorder = 4`, so the initial potential of `SphericalCollapse` agrees with Quokka's to 2e-11 at 32^3. In 3D every `n[d]` must be a multiple of 8. The 2D and 1D variants are Honghu's (Quokka's gravity is 3D only).
- **Agreement with Quokka is pinned in `test/data/quokka/collapse*`** (quokka-local `743a92241`, `problem.num_particles=0`, `hydro.use_dual_energy=0`, `poisson_reltol=1e-12`). It needs Quokka's current HLLC, transliterated test-only in `test/quokka_hllc.jl`: Honghu's `HLLC` predates Quokka #2318 and has the standard Roe sound speed, and the difference (2e-3 in the density) swamps everything else. With it, Quokka's order (`_step_quokka_order!`) agrees to round-off for 10 steps; after that a difference starts in the near-vacuum wall cells and grows, unexplained (`future.md`). Strang kicks differ from Quokka at first order in `dt`, by the algebra of the two orderings.

## Particles

`Simulation(particles = (Gravitating(),))`. `docs/particles.md` is the guide, `agent-chats/20261129-particles-plan.md` the plan and `agent-chats/20261130-particles-redesign.md` the redesign to user-picked types. Things that are not obvious from the code:

- **The user picks a type, the type picks its components.** A type is a struct (a `name` and its parameters) with `particle_components(::Type)` and `particle_physics(instance)`; it is named for what the particle is (`Gravitating`, not `CIC`), and its docstring gives the Quokka name. Scheme names stay on the internals (`CICGravity`, the CIC deposit). The type list is open, the vocabulary closed.
- **No index tables.** A type's storage is a `NamedTuple` of vectors keyed by component names from `PARTICLE_COMPONENTS`; a new quantity is a line there, a new behaviour a subtype of `AbstractParticlePhysics` with its `required_components` and the hooks it overrides (`deposits_mass`, `moves_particles`, `deposit_mass!`, `kick_particles!`, `drift_particles!`). Code over all types goes through `_foreach` / `_foldtypes` on `values(sim.particles)`, so it unrolls; a closure in it must not assign a captured variable (performance rule 1), which is why the reductions return values.
- **Interpolation is the transpose of deposition, at the boundaries too.** The deposit's ghost layer is folded onto the interior cell that the acceleration's ghost layer copies (opposite across a periodic direction, adjacent otherwise). Change one and change the other, or momentum conservation and the absence of self-force on a periodic box go (`test_particles.jl` checks both, and the transpose directly). Quokka differs here on purpose.
- **The cache sees the total density.** `update_potential!` deposits first and compares gas plus particles with `rho_solved`, so a drift, a removal or a mass change triggers a solve with no flag; a massless particle changes nothing. Without particles `_particle_density` returns `false`, so gas-only runs keep their bits.
- **`hydro = false` freezes the gas, it does not remove it.** The gas is in the Poisson source and is not kicked; pure N-body is zero density, which no floor raises.
- **The deposit is serial**, in particle order: the same bits on any thread count without atomics or Quokka's round-off stripping. Thread it (per-chunk buffers summed in chunk order) only when particle counts make it matter.
- **A particle on a face is inside**, and CIC stays in the one ghost layer for any position in the box, so the boundaries run once per step, after the drift.

## Magnetohydrodynamics

`Simulation(mhd = true)` evolves ideal MHD with constrained transport, Quokka's scheme (Kriel et al., in preparation): `HLLD` (the default), `LLFMHD` or `HLLMHD` (for benchmarking; not in Quokka), the Q26 EMF and LD04 averaging. `docs/mhd.md` is the guide, and `agent-chats/20261120-mhd-minimal-plan.md` the plan it was built from. Things that are not obvious from the code:

- **The EMF has Quokka's sign, `eps = u x b`**, the opposite of Ohm's law in the papers, so that every line of `mhd_system.jl` matches a line of `mhd_system.hpp`, and the induction update is `d b/dt = curl eps`.
- **The total energy holds `|b_cc|^2/2`**, `b_cc` the average of a cell's two faces. Every read of the internal energy subtracts `magnetic_energy(bfield, i, j, k)` and every write adds it back: `cons2prim!`, `enforce_floors!`, both coupling drivers, `combine_gas!`, the chemistry step, the `chat` limiters, `floor_rad_energy!`, `gas_temperature`. A new site that writes `eint + ekin` deletes the field's energy without a word. Without MHD the helper returns `false`, a zero of every float type (`x - false === x`), so the hydrodynamic numbers are unchanged; pass it as the `bfield` keyword.
- **Inactive directions are one convention, not special cases.** Along an inactive `d` a cell has one face, its low and high face are the same (`sim.B.o[d] == (0, 0, 0)`), so averages, differences and reconstructions along `d` return the value itself; the faces normal to `d` carry the cell's velocity as `u*` and speeds of one, which cancel out of LD04 exactly. A 2D run equals the same problem in a periodic box four cells deep to the bit, a 1D run to `1e-15`, and `test_mhd.jl` holds that. Quokka is 3D only.
- **The MHD sweep is untiled and reaches into the ghosts.** Its faces span the interior along the sweep and `mhd_riemann_ghosts` rows across it, because Q26 reconstructs `u*` across to the edges; the face arrays are whole-grid because an edge reads two directions of them. `Simulation` forces `tile = nothing` with MHD and accepts only PCM, PLM or PPM, the reconstructions `_recon_pair` has.
- **Rotational discontinuities smear with either solver.** Along one direction LD04 is the HLL flux of the transverse field, so `b` gets HLL-level dissipation from the edge averaging whatever the Riemann solver; HLLD resolves a rotational discontinuity only in its flux. Do not write a test that expects it sharp; an EMF consistent with HLLD (UCT-HLLD) is in `future.md`.
- **Ghost cells of `U` need current ghost faces of `B`.** Fill `B`'s ghosts first and `U`'s through `_fill_gas_ghosts!`, which applies `mhd_ghost_energy!`: an outflow ghost cell keeps the internal energy of the cell it copies, because its normal ghost faces are integrated outward with `div b = 0` (Quokka's diode condition) and its magnetic energy differs from the source's. `advance_hydro!` refills both at the end of a step, or `enforce_state!` counts repairs in stale ghost cells.
- **The floors work to round-off at low beta.** `E - E_kin - E_mag` can round below zero once `E_mag` dwarfs the floor energy, so `_floored_energy` raises a floored `E` an ulp at a time until `cons2prim!`'s own arithmetic reads it above the floor. There is no dual energy, and the internal energy there is only as good as that round-off.
- **Agreement with Quokka is pinned in `test/data/quokka`**: Quokka's `MHDBrioWuShockTube`, `MHDRyuJones2aShockTube` and `OrszagTang` (quokka-local `6c76fd788`, with `constant_dt` so both codes take the same steps; the header of each file has the command). With PCM the codes agree to round-off, in 1D and 2D; with PLM and PPM by Quokka's shock flattening, which Honghu does not have. Ryu-Jones is compared on `x < 0.9`, because Quokka holds the boundary states and Honghu has outflow. To make a reference again, build the target in `quokka-local/build/3d-apple` with `ninja`, run it with the command in the header, and extract the line or slice with yt.

## Style

- Every exported name has a docstring saying what it is *for*, not just what it does.
- Comments explain *why*. Reference the paper and equation when a formula is not obvious (`Minoshima & Miyoshi (2021) eq. 23`).
- Concrete types in struct fields; `where {T}` on kernels; `@inbounds` only in loops whose ranges are provably safe.
- Match the surrounding code. Do not reformat or refactor adjacent code that the task does not touch.

## Testing changes

Physics changes need a test that would fail without them. The suite already provides the shape:

- Analytic comparison where one exists (`sod_exact`, `diffusion_exact`, the radiation drag law).
- Order-of-accuracy checks rather than fixed error thresholds, where the answer is only asymptotically right.
- Invariants that must hold exactly: conservation on periodic boundaries, direction isotropy, `|F| <= cE`, positivity without floor repairs (`nrepaired(sim) == 0`), and state that a read cannot perturb (`sim.U == U0` after every accessor).

Prefer the last kind. They catch real bugs and do not need retuning when the scheme improves.
