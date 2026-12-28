# Future work

Things worth doing, with enough detail to start. Nothing here is committed to — except the section immediately below, which is not a plan but a defect that exists now.

## Known bugs

### `QuokkaCoupling` fails to converge on a steeply falling opacity from a hot start

**What happens.** In code units (`rho = cv = c = chat = a_rad = k_B = 1`, `dt = 1e-3`), a cell opened at `Tgas = 1.3`, `Trad = 0.5` with `PowerLawOpacity(kappa0 = 1e9, n = -3)` runs `QuokkaCoupling` to its hundred-iteration cap and returns `Tgas = 0.46388`, below the radiation temperature it started from, having lost 63% of the cell's energy. The right answer is `0.84724` — the radiative equilibrium temperature of the cell, `T + T^4 = E_0 = 1.3625` — which `BracketedCoupling`, the default, reaches in three iterations and `AdaptiveCoupling` in 23, both to every digit printed.

It reports `converged = false`, so it lands in `newton_failures` and in the `run!` summary rather than passing silently. The cell is still wrong.

The blast radius is multigroup runs that choose `coupling = QuokkaCoupling()`, and anything calling `solve_coupling(QuokkaCoupling(), …)` directly: at one group `radiation_source_step!` dispatches to the grey driver and no `AbstractCoupling` is consulted at all.

**Reproduce.**

```julia
using Honghu
using Honghu: CouplingState, solve_coupling, sumvec, SVec

groups = RadiationGroups(0.1, 20.0, 4)
Trad, Tgas = 0.5, 1.3
Erad = Trad^4 * planck_fractions(groups, Trad, 1.0)
z = zero(SVec{4,Float64})
chat = SVec{4,Float64}(1.0, 1.0, 1.0, 1.0)            # one reduced speed of light per group
s = CouplingState{4,5,Float64,PowerLawOpacity{Float64}}(
        Tgas, Erad, z, z, 1.0, 1.0, PowerLawOpacity(kappa0 = 1e9, n = -3.0),
        1e-3, 1.0, chat, 1.0, 1.0, groups, 1e-10, 1e-30)

solve_coupling(QuokkaCoupling(), s)      # converged = false, 100 iterations, Egas = 0.46388
solve_coupling(BracketedCoupling(), s)   # converged = true,    3 iterations, Egas = 0.84724
solve_coupling(AdaptiveCoupling(), s)    # converged = true,   23 iterations, Egas = 0.84724
```

`cell_state` in `test/test_radiation_multigroup.jl` builds the same thing, and the comment above `ref_cell` in `test/test_coupling_adaptive.jl` records that its `Tgas = 1.0, Trad = 0.3` is chosen to stay clear of this: from there the same configuration converges.

**What it is not**, each checked:

- Not multigroup. `NG = 1` and `NG = 4` fail identically, to every digit.
- Not the arrowhead elimination. `QuokkaCoupling(linsolve = DenseSolve())` fails identically, to every digit.
- Not slow convergence. `max_iterations = 20000` does not converge either, and the iterate drifts *away* (`0.46388` at 100 iterations, `0.45972` at 20000). Loosening `tolerance` to `1e-3` changes nothing, so it is stuck far from the root rather than fussing over the last digits.
- Not stiffness on its own. `ConstantOpacity(1e9)` from the same start converges in six.
- Not the formulation. The grey driver in `src/source_terms.jl` is the same backward Euler in the same replaced base variables, and on the same cell it converges in six iterations to `0.8472403`.

**What it takes.** Three things at once, measured by sweeping one at a time from `Tgas = 1.3`, `Trad = 0.5`, `kappa0 = 1e9`, `n = -3`:

- a steeply falling opacity — `n = -2` converges, `n = -3` and `n = -3.5` do not;
- a large optical depth — `kappa0 = 1e3` converges, `1e5` and above do not;
- a gas hotter than the radiation by enough — at `Trad = 0.5` it converges up to `Tgas = 1.2` and fails from `1.3`; at `Tgas = 1.3` it converges again once `Trad >= 0.7`. The energy lost grows with the mismatch: 63% at `Tgas = 1.3`, 88% at `Tgas = 2`.

**The leading hypothesis, and the experiment that supports it.** The grey driver, which converges, differs from `QuokkaCoupling` in exactly one place that these three conditions all point at: the `dkappa/dT` term in its hand-derived `dF_g/dE_gas`,

```
Jg0 = (kappa_P/kappa_E * dB_g/dT + (dkappa_P B_g - dkappa_E E_g) / kappa_E) / cv
```

For a power law with `kappa_P = kappa_E` the second term is `n (B_g - E_g) / T`, of the *opposite sign* to the first whenever `n < 0` and the gas is hotter than the radiation. At `T = 1.3`, summed over the groups, the two are `4aT^3 = 8.79` against `n(aT^4 - E)/T = -6.45`: the exact term cancels three quarters of the emission term, the gas row of the Newton matrix goes nearly singular, and the step it produces is large enough to trip the equilibrium-overshoot guard, which discards the step and snaps the gas to `cv * Trad` instead. That is a cycle, not progress, which is what "drifts away over 20000 iterations" looks like. The cancellation becomes total near `n ≈ -4`, and the grey driver never sees it because it deliberately holds `kappa_P/kappa_E` fixed and carries only `4 a T^3`.

The experiment: run the *same* law with the derivative withheld, so that `dkappa_dT` falls through to its zero default and nothing else changes.

```julia
UserOpacity(planck = (rho, T) -> 1e9 * max(T, 0.0)^-3.0)   # no dplanck_dT
```

It converges in six iterations to `0.8472403`. So the trigger is that term, in this formulation — not the term itself, which `AdaptiveCoupling` also carries through `coupling_jacobian` and converges with. (`DirectCoupling`, the unreduced Newton in the natural variables, carried it too and converged in nine iterations; it has since been deleted.)

**Where to start.** Instrument the guard first: count how often `dEgas / cv > max(Tgas, Trad)` trips across the hundred iterations, and print the iterate. If it trips most of them the diagnosis above is right, and the fix is a globalisation that makes progress — a damped or line-searched step — rather than a jump that throws the Newton step away. Do not simply drop the `dkappa/dT` term: it is exact, it is what `coupling_jacobian` supplies to `AdaptiveCoupling`, and CLAUDE.md's 25–40% iteration saving is measured. Whatever the fix, `BracketedCoupling` and `AdaptiveCoupling` already answer this cell correctly and are the oracle for it.

The regression test to add is a `cell_state` at these temperatures. Note that "one group reproduces the grey driver" in `test/test_radiation_multigroup.jl` sweeps the power law only to `kappa0 = 1e3` — one decade below where this starts — and does it on a Marshak-wave state rather than a hot start, which is why the suite is green with this in the tree.


### `strang_sources` can invalidate the step it is given

`step!` takes the step from the state before the first half-step of `strang_sources` (`src/simulation.jl`, the call of `timestep` before `apply_strang_sources!`). A strong source can then raise the speeds before the flux update starts: a constant acceleration at a requested `cfl = 0.3` reached an advective Courant number of 2.81 after the half-kick and amplified density noise elevenfold in one update (review of 2026-11-23). The default Courant number of 0.9 in 3D leaves less room for this than the 0.4 before it: the speed a kick adds grows with the step, so its part of the Courant number grows as the square. `gravity` and `external_gravity` take the same path. This predates the Boris correction, and the Boris paper's runs use an after-step hook, not this path.

**Where to start.** Check the Courant number of the state after the first half-step and, if it exceeds the requested one, shorten the step and redo the half-step; Quokka's `addStrangSplitSources` has the same order, so compare with what it does before changing it.
---

## To do: HLLC and possible Quokka bugs

Found while building self-gravity (`feat/self-gravity`). The two Quokka items are to be checked here first and then reported to Quokka; neither has been reported yet.

- **Honghu's `HLLC` is not Quokka's current one.** Quokka #2318 ("Guard HLLC carbuncle correction on normal pressure jumps") keeps the full pressure jump in the contact speed and blends the whole flux toward HLL with the Minoshima & Miyoshi sensor; Honghu scales the pressure jump by it. And Quokka's Roe sound speed is Kershaw et al. (1998)'s form, while Honghu's is $(\gamma - 1)(H - v^2/2)$. To do: decide whether to update Honghu's `HLLC` to Quokka's current one, which changes every hydrodynamic result and so needs the reference figures and tables redone. `test/quokka_hllc.jl` is the transliteration to start from; settle the Roe sound speed question below first.
- **Possible Quokka issue: the Roe sound speed of its HLLC.** With Quokka's gamma-law `ComputeOtherDerivatives` ($\partial e/\partial\rho = 0$, $\partial e/\partial P = e/P$, $\partial\rho/\partial P = \rho/P$), $\tilde C_\rho = (e_L + e_R)/2$ and $\tilde C_P = 2/(\gamma - 1)$ in `HLLC.hpp`, so for a uniform state $\tilde c^2 = (H - v^2/2 - \tilde C_\rho)/\tilde C_P = (\gamma - 1)P/(2\rho)$, a fifth of $\gamma P/\rho$ at $\gamma = 5/3$. The outer `min`/`max` with the cell sound speeds hide most of it. Not reported to Quokka; to be checked against Kershaw et al. (1998), eqs. 4.12 and A.5.
- **Possible Quokka issue: unfilled potential ghosts in the MLMG path.** In `calculateGpotAllLevels` (`src/simulation.hpp`, the comment at lines 2000-2012 of quokka-local `743a92241`), Quokka notes that after `mlmg.solve()` "the physical-boundary ghost cells of phi[lev] are in an undefined state and must be filled explicitly by the caller before use", because MLMG aliases `phi` and does not fill its ghosts after the last iteration. `gravAccelAllLevels` then calls `applyPoissonGravityAtLevel` (`src/QuokkaSimulation.hpp`), which reads `phi(i +- 1, j, k)` and the like in every valid cell, the cells next to a Dirichlet face included, and nothing fills those ghosts in between: the only fill of the potential is of `phi_extended`, for the particle kick (`simulation.hpp:2159`). So on a box with a non-periodic direction the kick of the boundary cells reads whatever MLMG left in the ghosts, which need not be the boundary condition of the converged potential. Not measured; the open-boundary path is not affected (there the ghosts are cells of the enlarged solve, and the kick at the walls agrees with Honghu's to round-off).

## GPU acceleration

### Packages

| | |
|:---|:---|
| [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) | CUDA programming in Julia. NVIDIA only. |
| [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) | Heterogeneous programming: one kernel, backends for CUDA, ROCm, oneAPI, Metal and plain CPU. |
| [Juliana.jl](https://github.com/artecs-group/Juliana.jl) | Converts CUDA.jl code to multi-backend KernelAbstractions.jl code. |

**Go straight to KernelAbstractions.** Juliana translates *existing* CUDA.jl code, and there is none here, so it would only help if the port went via CUDA.jl first — which means writing the NVIDIA-specific version in order to have something to convert. The one argument for that detour is that CUDA.jl's profiling and debugging tooling is better than any backend-agnostic equivalent; the argument against is that it doubles the work and nothing here requires NVIDIA hardware.

A KernelAbstractions port is also testable on this machine: the Metal backend runs on Apple silicon, so correctness can be checked locally and only performance work needs a real GPU.

### What already fits

More than expected, mostly as a side effect of decisions made for other reasons.

**Every type that would cross to the device is already `isbits`** — checked, not assumed:

```
SVec{5,Float64}      HydroState{Float64}   Floors{Float64}
IdealGas{Float64}    ConstantOpacity       PowerLawOpacity
RadiationPhysics     CartesianGrid{Float64}
```

including `UserOpacity` holding a closure that captures a `Float64`. So the physics parameters, the grid and the interface states pass into a kernel as plain arguments — no adaptor, no `Adapt.@adapt_structure`. `SVec` being deliberately *not* an `AbstractArray` (`src/staticvec.jl`) pays off a second time here: it is a plain immutable struct, which is what a GPU kernel wants.

**The allocation discipline is already enforced.** GPU kernels cannot allocate at all, and Julia's GPU compiler rejects code that tries. `test/test_performance.jl` has been holding every kernel under 8 bytes per cell for unrelated reasons, so they should compile for the device largely as written.

**`Val(D)` direction dispatch survives.** It constant-folds on the device as it does on the host.

**Per-cell branchy code is fine.** The 2x2 Newton iteration in `radiation_source_step!` has a `while` loop with a data-dependent trip count, which costs warp divergence but not correctness. Quokka runs the same algorithm on GPU.

### What has to change

**1. The parallel decomposition is wrong, and this is the real work.**

`threaded_jk` (`src/grid.jl:157`) flattens `(j,k)` into one task index, and each task then runs the `i` loop serially:

```julia
threaded_jk(jr, kr) do j, k
    @inbounds for i in ir
        ...
    end
end
```

The parallel unit is a *pencil* along `i`, so available parallelism is `ny*nz` — right for 8 CPU threads, three orders of magnitude short for a GPU, which wants `nx*ny*nz` work items. Every kernel body must be rewritten from "given `(j,k)`, loop over `i`" to "given `(i,j,k)`, do one cell". Mechanical, but it touches roughly a dozen kernels and cannot be deferred or done partially.

The right shape is probably a `@kernel` plus a thin dispatch layer, so the CPU path keeps its pencil loop — cache-friendly, and slower as one-cell-per-task — while the GPU path gets one work item per cell.

**2. The array layout may need to flip.**

State arrays are `(nvar, i, j, k)` (`src/CLAUDE.md`, "Array layout"). Variable-index-first makes a cell's components contiguous, which is what the CPU Riemann solvers want. On a GPU, with consecutive threads handling consecutive `i`, those threads read addresses `nvar` apart — uncoalesced, and the bandwidth loss is the usual factor of several.

AMReX, and so Quokka, uses `(i,j,k,n)` for exactly this reason. Flipping would also match AMReX's layout, but it touches every kernel and every `IRHO`/`IMX`-style index, and it makes the CPU path slower. Measure before deciding. A layout type parameter is a third option and probably a bad one.

**3. Atomics and reductions.**

The `Threads.Atomic{Int}` counters in `enforce_floors!` (`src/hydro_system.jl:42`), `enforce_rad_floors!` (`src/radiation_system.jl:178`) and both source drivers (`src/source_terms.jl:95-97` and `394-396`) need device atomics or a proper reduction. `reduce_max_jk`, used by `hydro_timestep`, needs a real GPU reduction: per-block max, then a second pass. KernelAbstractions does not provide reductions; `GPUArrays`' `mapreduce` does, and would cover `hydro_timestep` and `conserved_totals` directly.

**4. Dependency policy.**

KernelAbstractions would be the first non-stdlib runtime dependency, which breaks the rule in `.claude/rules/dependencies.md`. The precedent is `Plots`: a `[weakdeps]` entry with the device kernels in an extension, so a CPU-only user still installs nothing, and backend packages (`CUDA`, `Metal`, `AMDGPU`) stay the user's choice and never enter `Project.toml`. Whether KernelAbstractions can live in a weak dependency when the *kernels themselves* are written against it needs checking — it may have to be a hard dependency, in which case the rule needs an explicit amendment rather than a quiet exception.

### How to know it works

`compare` already provides the verification harness. A backend is a variant like any other:

```julia
compare(P.radhydro_shock, (cpu = (backend = CPU(),), gpu = (backend = GPUBackend(),));
        sizes = (128, 256, 512))
```

One table, both backends, with `wall_s` sitting next to the error columns so speedup and correctness are read off together. Bitwise agreement is not the target — reduction order differs — but the error metrics should match to several digits and `nrepaired` must stay zero on both.

The stronger check is the existing suite, which asserts invariants that hold exactly: conservation on periodic boundaries, direction isotropy, `|F| <= cE`, positivity without floor repairs. Those must hold on the device too.

### Rough order

1. Lift the `i` loop into the parallel index on the **CPU** path, still using `Threads.@threads`. No GPU involved, no behaviour change, suite stays green. This is the risky refactor; do it alone and measure the CPU cost.
2. Port one kernel end to end — `enforce_floors!` is simplest, no stencil — and get the extension plumbing right.
3. Reconstruction, then the flux sweeps. Stencil kernels; check the ghost indexing.
4. `radiation_source_step!`, and `multigroup_source_step!` beside it. Self-contained per cell, so the easiest of the hard ones — though the multigroup one calls out to an `AbstractCoupling`, and the two OrdinaryDiffEq-backed solvers will not follow it onto a device.
5. Reductions: `hydro_timestep`, `conserved_totals`, the repair counters.
6. Measure. Only then decide about the array layout.

---

## Deferred from the architecture review

Considered and consciously postponed, with the reason:

| | Why it was deferred |
|:---|:---|
| External gravity, cooling | The `strang_sources` hook exists so these can be added without touching `step!`. Nothing needs them yet. Self-gravity has since been built (`src/gravity.jl`, `docs/gravity.md`). |
| A subsystem protocol (`AbstractSubsystem`) | Two subsystems do not justify one. |
| A pluggable radiation Riemann solver | There is no second M1 solver to ship, so the extension point would have exactly one implementation. |
| Strang splitting of hydro against radiation | Currently Lie, and documented as such. Source terms are already Strang-split. |
| Renaming `source` to `radiation_source` | Clearer now that there are two source kinds, but it breaks callers to fix a documentation problem. |

**Multigroup radiation** was on that list and has since been built (`src/planck.jl`, `src/coupling*.jl`, and `docs/radiation.md`). The estimate held exactly: transport generalised for free, and every difficulty was in the coupling — which is why there are now three interchangeable solvers for it, and a pluggable linear solve inside `QuokkaCoupling`. What the entry got wrong is that the conditioning argument for the replaced base variables survived intact; it was `DirectCoupling`, in the natural variables and since deleted, whose achievable tolerance degraded with the optical depth.

## MHD

The MHD module (`src/magnetic_field.jl`, `src/mhd_system.jl`, `docs/mhd.md`) is the minimal subset of Quokka's scheme (Kriel et al. 2026, [arXiv:2609.10816](https://scixplorer.org/abs/2026arXiv260910816K/abstract)): HLLD or LLF, the Q26 EMF, LD04 averaging. Missing, roughly in order of use:

- **An EMF consistent with HLLD.** LD04 is the HLL flux of the transverse field along one direction, so the field gets HLL-level dissipation whatever the Riemann solver, and a stationary rotational discontinuity smears even though HLLD's own flux resolves it (`test_mhd.jl`, "LD04 is the HLL flux of b_t in 1D"). The UCT-HLLD scheme of Mignone & Del Zanna (2021, J. Comput. Phys. 424, 109748) builds the EMF from HLLD's states and would keep it sharp.
- **First-order flux correction (FOFC).** Quokka caches LLF fluxes and EMFs and falls back to them in cells a high-order stage leaves invalid (Kriel et al. 2026, Sec. 2.5). Here a bad cell is only floored.
- **B25b averaging, the FS18 and B25a EMFs, PPM-EP.** Quokka's other choices (Kriel et al. 2026, Secs. 2.3.1 and 2.3.2), whose pairings the paper compares in Sec. 3.
- **More boundary conditions.** Only periodic and outflow faces are defined, the latter as Quokka's diode condition for outflowing gas (div-free normal ghost faces, ghost energies at the source's pressure) whatever the flow direction; Quokka's inflow branch mirrors the transverse field instead. A reflecting wall flips the normal field's ghost faces and a fixed state needs face values.
- **Energy lost at strong shocks with `DualEnergy`.** A Sedov blast loses 3.2% of its energy at $96^3$ with the default threshold, growing about as the logarithm of the resolution, because the cold cell ahead of the shock drops the first heat it receives. A rule that keeps that heat and still rejects the truncation error is missing; taking `E` wherever a shock detector fires made the errors of a fast-moving shock tube far larger.
- **Tiling.** The MHD sweep is one whole-grid box on `CPUThreads`: its faces reach into the ghost rows across the sweep, which `tile_boxes` does not cover. Ideal MHD runs on a GPU (`on_backend`); the Boris corrections do not yet: their inertia pass (`boris_inertia!`), the two-inertia HLLD and the Boris stage update would need the same treatment, and `_check_device` refuses them by name.
- **Resistivity** (an `eta j` term on the edges, and its energy flux), and **AMR** (refluxing of the EMFs).
- **Rename `gamma_A` to `mu_A`.** The Boris paper calls the inertia factor $1+\rho_A/\rho$ $\mu_A$ and keeps $\gamma_A$ for MMT19's $\mu_A^{-1/2}$, the factor by which waves at rest are slowed; Honghu still calls $1+\rho_A/\rho$ `gamma_A`. Rename the accessor `field(sim, :gamma_A)` and its docstrings (`src/boris.jl`, `src/plotting.jl`, `src/output.jl`, `src/Honghu.jl`), the problems (`src/problems/boris.jl`), `test/test_boris.jl`, `docs/boris.md` and `examples/boris_paper.jl`, whose output columns `gamma_A*` are read by `honghu/figures/*.py` in the paper's project, so rename those columns there too or keep the old names in the result files.

## Particles

What `feat/particles` (phase 1: the framework and CIC dynamics) left for later phases, each a new physics module and its components:

- **Sinks after phase 2**: `Sink` accretes and forms as Quokka does, and no sink forms in another's zone, which merges sinks at birth; sinks do not merge once formed (Quokka neither), and they carry no identity. Merging, and stars that need yields and output across snapshots, need particle identities (`:id`).
- **Star formation** from the gas state (Quokka's `particle_creation.hpp`), with `:birth_time` and `:mass_at_birth`.
- **Feedback**: supernovae, radiation (a `:luminosity` component of kind `:group`, deposited as a radiation source), early feedback and chemical yields. Quokka does its particle-mesh interactions after the closing kick; in Honghu's palindrome they would go there too, or be split symmetrically.
- **A threaded deposit** (per-chunk buffers summed in chunk order) once particle counts grow, and the particle kernels on `KABackend` (the kick and the drift go through `launch!` already; the deposit would need atomics or the chunked sum).
- **A VTK PolyData writer** for ParaView, if the text tables of `write_particles` are not enough.

## Self-gravity

What `feat/self-gravity` left open. The HLLC and Quokka findings are under "To do: HLLC and possible Quokka bugs".

- **The collapse departs from Quokka in the wall cells.** Run in Quokka's order with Quokka's HLLC (`test/quokka_hllc.jl`), the 16^3 `SphericalCollapse` agrees with Quokka to round-off for 10 steps of 1e-4. From about step 15 a difference starts in the cells next to the reflecting walls, where the gas is near vacuum (density 1e-5 to 1e-3, sound speed 129), and grows by about 1.25 per step: 4.5e-12 in the density of the wall cell at step 20, 4.9e-9 at step 50, 7% at step 100 in some wall cells, while the interior stays at 1e-9. It is not round-off growth (a 1e-15 perturbation of Honghu's run stays below 1e-12 over 100 steps), Quokka applies no first-order flux correction (its log has no FOFC line), and the kick at the wall cells agrees to 5e-14 for the first 10 steps. Suspects not yet checked: the corner ghost cells of the reflecting walls feeding the HLLC carbuncle sensor `dw`, and any branch of Quokka's HLLC that only near-vacuum states reach. At 32^3 to t = 0.05 it reaches 5e-3 in the velocity on the central line and hides the first-order difference between the Strang and Quokka orderings there, which is why that is measured at 16^3 and t = 0.004.
- **GPU.** The solver's kernels go through `launch!`, but it runs on `CPUThreads`/`CPUSerial` only, and its reductions are CPU code.
- **Sizes.** A grid whose `n` has no factor `2^k` has a large bottom solve and solves slowly (no odd-size coarsening); isolated 3D needs every `n[d]` to be a multiple of 8 (partial blocks and coarse nodes not aligned with cells would lift it).
- **No gravitational time-step limit.** The Courant condition keeps the step below the free-fall time where the grid resolves the Jeans length ($\Delta t/t_\mathrm{ff} \lesssim 3.3\,C\,\Delta x/\lambda_J$), but a gas whose Jeans length is not resolved, such as a nearly pressureless one, can take a longer step; such a run passes its own step to `step!`. A free-fall limit $\Delta t \le C\sqrt{\Delta x/|g|}$ could be added if a collapse needs it.
