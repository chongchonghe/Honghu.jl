# Rules for `src/` and `ext/`

What spans the physics modules. Each module's own rules, traps and refusals are in a rule file under `.claude/rules/`. Claude Code loads one when you open a file it names; read it yourself when it is not in your context, and when you change a module's part of a shared file (`simulation.jl`, `launch.jl`, `ext/`).

| Working on | Read |
|:---|:---|
| the matter-radiation coupling, dust, opacities, the M1 closure | `.claude/rules/radiation.md` |
| `chat` and its limiters (RSLA, ARSA) | `.claude/rules/rsla.md` |
| photoionization chemistry, the generated networks | `.claude/rules/chemistry.md` |
| cooling, the cooling table, `TabulatedEOS` | `.claude/rules/cooling.md` |
| self-gravity, the Poisson solvers | `.claude/rules/gravity.md` |
| particles, sinks | `.claude/rules/particles.md` |
| supernova feedback | `.claude/rules/supernova.md` |
| MHD, constrained transport | `.claude/rules/mhd.md` |
| the Boris correction | `.claude/rules/boris.md` |
| a package, an import, `[compat]` | `.claude/rules/dependencies.md` |

Each file's header says what it holds and why: `head -n 20 src/*.jl src/riemann/*.jl` is the map of the source. The include order in `src/Honghu.jl` matters, because later files use types defined earlier.

## Invariants

**Interface convention.** Face `f` along direction `D` is the *low-side* face of cell `f`: `qL[f]` is extrapolated from cell `f-1`, `qR[f]` from cell `f`, and the interior cells `lo:hi` are bounded by faces `lo:hi+1`.

**Array layout.** State arrays are `(nvar, i, j, k)`, so a cell's components are contiguous, as the Riemann solvers want. Loop `for i in ir, n in 1:nvar`, `n` fastest.

**Degenerate directions.** `n[d] == 1` makes direction `d` inactive: no ghost cells, no sweep, no boundary condition. Check `grid.active[d]` before indexing `j±1`, or the read is out of bounds.

**Ghost width.** `nghost` is the largest of:

- `required_ghosts` of the two reconstructions, and at least 2, so that the sweep can write `qL` at cell `hi+1`;
- with MHD, `mhd_riemann_ghosts(reconstruction) + 1` (2, 3, 4 for PCM, PLM, PPM): the MHD sweep solves Riemann problems that many rows into the ghosts, and the carbuncle input reads one cell further;
- with `flattening` (not PCM), 4, and with MHD too, `mhd_riemann_ghosts(reconstruction) + 3`. A cell whose flattening stencil does not fit gets coefficient 1, so a width too small switches flattening off in the outer rows without an error.

**Momentum index.** The momentum along `d` is at index `d+1` in both the hydro and the radiation state vector, which lets one `fill_ghosts!` serve both. The hydro arrays carry mass-scalar rows after the five hydro variables, so every ghost fill of the gas state (`sim.U` and its stage copies) passes `momentum_blocks = 1`; the default, `size(A, 1) ÷ NRAD`, would flip scalar rows on a `Reflecting` wall.

**Reads never repair the state.** Conversion kernels (`cons2prim!`, `rad_cons2prim!`), accessors and `timestep` only read. Projecting onto the admissible set is a separate, counted operation: `enforce_floors!`, `enforce_rad_floors!`, `amend_rad_state!`. Otherwise two runs that differ only in plotting cadence disagree; "diagnostics do not perturb the state" in `test_hydro.jl` is the guard.

**The state is admissible between steps.** `step!` and `set_initial_conditions!` end with `enforce_state!`, so diagnostics, output and `timestep` take `U` and `R` as physical. Runge-Kutta stages are not covered, so the right-hand sides floor on entry. `set_initial_conditions!` fills the ghosts before enforcing: until then they are uninitialised memory.

**The total energy holds the magnetic energy.** With MHD every read of the internal energy subtracts `magnetic_energy(bfield, i, j, k)` and every write adds it back. A new site that writes `eint + ekin` silently deletes the field's energy. Pass the field as the `bfield` keyword; without MHD the helper returns `false`, so hydrodynamic bits are unchanged.

**The entropy of `dual_energy` is not a row of `sim.U`.** It is `sim.hw.dual.K`, in an array of its own, because a sixth row costs every pass over the state a fifth more memory traffic. Only `src/dual_energy.jl` reads it. A source changes `E` and leaves the entropy alone; `refresh_entropy!` resets it before it is advected. The internal energy of another code enters through `set_entropy!`.

**The stages of a step do not overwrite its first state.** `advance_hydro!` keeps the start of the step in `sim.U` and writes the stages to `hw.U0`; the last returns to `sim.U`. Code inside a right-hand side reads the state it is given (`U`), never `sim.U`, and the ghost cells of `sim.U` after a step are old: fill them before reading them.

**A momentum source kicks `(rho + rho_A) u`, never `rho u`,** or a stratified atmosphere collapses under the Boris correction (`docs/boris.md` §2). A new kick, a built-in source's included, goes through `_kick_cell!` with `rhoA`. Only the user's `strang_sources` hook is corrected for you (`_boris_source_cell!` in `apply_strang_sources!`). Both keep the ideal bits where `rho_A = 0`.

**Direction permutation.** The transverse directions of a sweep along `D` are `_tdir1(Val(D))` and `_tdir2(Val(D))`, cyclic (1→2,3; 2→3,1; 3→1,2), written as literal methods so that they constant-fold.

## Sources and the order of a step

The step is a palindrome: gravity, cooling, turbulence driving, user sources, advance, user sources, turbulence driving, cooling, gravity. Moving the kick inside the user's sources breaks second order when they do not commute.

- **`source` is a radiation energy source,** consumed inside `radiation_source_step!`, so a stiff emission term is implicit with the coupling.
- **`strang_sources`, `f(sim, t, dt, order)`, is the general operator-split hook,** applied at `dt/2` either side of the advance: the trapezoid rule, exact for a linear `a(t)`, where one full-step kick would be first order (`test_hydro.jl`).
- **A new built-in source** goes through `_builtin_source!` and `_builtin_sources!` in `simulation.jl`, in reverse order on the way back.
- **`enforce_state!` follows the sources on both sides,** because with hydrodynamics off the radiation coupling reads `U` before any right-hand side floors it.

## Performance rules

Inner loops are allocation-free and threaded loops race-free. Three traps have bitten this code:

1. **A closure inside the cell loop boxes what it captures.** A closure (an `ntuple(Val(3)) do a … end`) over a variable assigned in several places makes every assignment heap-allocate (406 MB per source step at 32³ in `source_terms.jl`). Write such kernels out component by component.
2. **A threaded reduction keys its partial results by loop index,** as `reduce_max_jk` does, not by `threadid()`, which is not stable across a chunk under dynamic scheduling.
3. **A spawn loop must not assign a name the function also assigns elsewhere:** the local is shared, boxed, and the tasks race. Pass the chunk number and let the task fetch what it owns (`_sweep_chunk!`). Kernels run by `launch!` take every argument explicitly, which rules this out. The bit-identity tests of `test/test_parallel.jl` see the race, and "no closure boxes a variable" in `test/test_quality.jl` sees the box of this trap and of trap 1.

**Write a kernel for one cell and launch it:** an `@inline` `f(i, j, k, args...)` (`_reconstruct_cell!`, `_hydro_flux_cell!`, `_divergence_cell!`) run through `launch!`, so the whole-grid, tiled and GPU paths share the code. It writes only its own cell, takes every array as an argument, and has loop-invariant flags lifted to types (`Val(overwrite)`). Directional kernels take `Val(D)`, called from an explicit `grid.active[1] && sweep!(…, Val(1))` chain, so that `D` is a compile-time constant.

**A whole-grid pass costs memory bandwidth,** the limit past about 8 threads and the reason the hydro sweep is tiled. Prefer joining an existing pass to adding one.

**Every new hot kernel gets a row in `test/test_performance.jl`:** under 8 bytes per interior cell, and allocation per step that does not grow with the grid. The one exception is `chemistry_step!` with `OrdinaryDiffEqChem` (about 350 bytes per cell inside OrdinaryDiffEq, bounded at 2 kB). Check a change with `@allocated some_kernel!(args...)` after a warm-up call, find a non-zero one with `Profile.Allocs.@profile sample_rate=0.02`, and time it with `test/benchmarks.jl`.

**An iteration never fails silently.** Cap it, and test for NaN: `while r > tol` alone is false for NaN and returns a NaN answer. A grid-wide solve checks `isfinite(r)` in the loop and throws (`poisson.jl`); a per-cell solve counts the failed cell in `Diagnostics` (`newton_failures`, `chem_failures`, `cool_failures`).

## On a device

**Performance and portability come before bit-identity.** A device may sum in another order (device reductions, atomics) where that is faster or the portable way; the CPU keeps its order and its bits. `test/test_portable.jl` compares `KABackend(KernelAbstractions.CPU())` with `CPUThreads`: `==` where the arithmetic is the same, `isapprox` with a stated `rtol` and its reason where it is not. `test/amdgpu/CLAUDE.md` holds the tolerance of a real GPU run.

**Every device is a target, CUDA included.** `src/` and `ext/` use KernelAbstractions (its `@atomic` for atomics) and generic array operations (`mapreduce`, broadcasting, `copyto!`), and read a device array by a kernel or a whole-array copy. Vendor packages stay in `test/amdgpu/` and `test/gpu/`.

**A diagnostic, an output or a setter takes a simulation on a device:** it runs a kernel on `sim.hw.backend` or copies whole arrays with `_host_array`, and returns host `Array`s. KernelAbstractions' CPU backend keeps host arrays, so only `test/amdgpu/diagnostics_gpu.jl` catches an element read of a device array: add a new accessor there.

**Scratch of a kernel is an `MVec` or `MMat`** (`staticvec.jl`), which stays on the stack only while every function it is passed to is inlined: write `@inline` at the call of a function that a user or a generator writes, such as a network's `chem_rhs!`. No library solver runs in a kernel (SciML's `solve` crashes GPUCompiler), hence the loops of `brent.jl` and `RosenbrockChem`, each held to its library by a test.

**A module runs on a device** once `on_backend` moves its state and `_check_device` (`simulation.jl`) stops refusing it.
