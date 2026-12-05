# Brief: Honghu.jl on a data-centre GPU

You are continuing the GPU port of Honghu.jl on a Linux machine with an NVIDIA H200. Honghu is a 3D radiation-MHD code in pure Julia that serves as a test bench for algorithms destined for Quokka (GPU, AMReX). Read the root `CLAUDE.md` and `src/CLAUDE.md` before changing anything; their rules (worktrees, invariants, allocation-free kernels, docs build) apply here. Chong-Chong He, the author, will steer you: stop at the checkpoints below and ask.

## What exists today (as of `main` at `3e2eee1`, 2026-12-06)

**One launch point.** `launch!(backend, box, f, args...)` in `src/launch.jl` runs a one-cell kernel `f(i, j, k, args...)` over a box. The backends are `CPUThreads`, `CPUSerial` (one tile on the calling task) and `KABackend`. `KABackend` lives in the weak-dependency extension `ext/HonghuKernelAbstractionsExt.jl`, which launches one work-item per cell and calls `synchronize` after each launch. Arguments are passed explicitly, never captured, so a device backend can convert them. Directional kernels take `Val(D)`.

**Only the hydrodynamic sweep runs on a GPU.** `hydro_sweep!` (`src/tiling.jl`) runs reconstruction (PCM/PLM/PPM), the HLLC/LLF flux, the scalar flux, the divergence and the fused final RK stage through `_sweep_box!`. It honours `sim.hw.backend`. With `CPUThreads` it tiles; with any other backend it runs the whole interior as one box, as AMReX does on a GPU.

**Everything else is CPU-only.** It is either `threaded_jk` loops over `Array`s or kernels launched with a hard-coded `CPUThreads()`:

| Area | State |
|:---|:---|
| `cons2prim!`, `prim2cons!`, `enforce_floors!`, scalar floors | `threaded_jk` closures; the floors count repairs with `Threads.Atomic` |
| Ghost fill (`boundary.jl`) | `copyto!` on views, broadcasts; `FunctionBC` calls a user function from a host loop |
| Shock-flattening coefficients | `CPUThreads()` and `Array` arguments (`flattening.jl:81-87`); applying them is already generic |
| CFL (`hydro_timestep`, `boris_timestep`, radiation), `conserved_totals` | `reduce_max_jk` or serial scalar loops |
| RK stage combination (`combine!`, `combine_gas!`), `threaded_fill!`, `threaded_copyto!` | `threaded_jk`; the latter two are typed `::Array` |
| MHD (CT, EMF, induction), Boris | written as `launch!` kernels, but launched with `CPUThreads()`; `MagneticField.b` is `NTuple{3,Array{T,4}}` |
| Radiation sweep | `_rad_flux_cell!` is a kernel on `CPUThreads()`; the closure, floors and $\hat c$ fill are `threaded_jk` |
| Matter-radiation coupling, chemistry | `threaded_jk` with per-row workspaces and atomics; `AdaptiveCoupling` and `RosenbrockChem` use OrdinaryDiffEq and stay on the host |
| Multigrid, gravity kicks, particles | kernels on `CPUThreads`/`CPUSerial`; the particle deposit is serial for reproducibility; `KABackend` has no particle-range `launch!` method |

**The `Simulation` itself is pinned to the host.** `U` and `R` are `Array{T,4}` (`simulation.jl:380-381`), the workspaces are `Array{T,4}`, `allocate` is `zeros(T, ...)`, and about 60 signatures say `::Array{T,4}`. The constructor has no `backend` keyword; `test/test_portable.jl` sets `sim.hw.backend` after construction. The kernels themselves accept any `AbstractArray`.

**Measured so far.** `test/gpu/gpu_sweep.jl` compares one `hydro_sweep!` per direction and mode, `CPUThreads` on `Array`s against `KABackend(CUDABackend())` on `CuArray` copies, on a Sedov state. It exits with an error if any variable differs by more than $10^{-12}$ relative to its maximum. On an RTX PRO 6000 Blackwell, a card with low FP64 throughput, the difference is $3$–$6\times10^{-16}$: the results agree to round-off but are not bit-identical, because of FMA and the device math library. One sweep at $128^3$ took 2.0–2.3 ms, against 4.5–5.2 ms tiled on 32 CPU cores (`docs/parallel-findings.md` §10). There are no data-centre GPU numbers, no whole-step numbers and no Float32 numbers.

**Portable without a GPU.** `test/test_portable.jl` runs seven problems for three steps with `KABackend(KernelAbstractions.CPU())` and requires `==` with `CPUThreads`. This is how CI, which has no GPU, covers the device path. KernelAbstractions compat is `0.9, 0.10`.

**The plan already written down.** `future.md` (lines ~87-172; partly stale) proposes this order: one-cell kernels (done for the sweep), floors, reconstruction and fluxes, source steps, reductions (`GPUArrays` `mapreduce`), then measure and decide the array layout. It states that bitwise agreement with the CPU is not the target, but `nrepaired(sim) == 0` must hold. The layout question is open: Honghu uses `(nvar, i, j, k)`, which does not coalesce on a GPU, while AMReX uses `(i, j, k, n)`. Changing it would change a `CLAUDE.md` invariant, so measure first (`notes/performance-findings.md` item 4).

## Setup on the H200 machine

1. Check the GPU: `nvidia-smi` (look for H200 and the driver version).
2. Install Julia 1.10 or newer (CI uses 1.10 and 1.13; the author uses 1.13), for example with `juliaup`.
3. Clone the repo, then instantiate the environments:
   ```bash
   julia --project=. -e 'using Pkg; Pkg.instantiate()'
   julia --project=test/ka -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
   julia --project=test/gpu -e 'using Pkg; Pkg.instantiate()'
   julia --project=test/gpu -e 'using CUDA; CUDA.versioninfo()'
   ```
   `test/gpu/Project.toml` has no `[compat]`, so CUDA.jl resolves to the latest version. Record the versions you get. If the home depot is short of space, use `JULIA_DEPOT_PATH=/path/with/space:` (the trailing colon keeps the default depot).
4. Baseline: `julia --project=test/gpu -t 8 test/gpu/gpu_sweep.jl 128`, and again at 256. The H200 has full FP64 throughput, so these are the first meaningful GPU timings. Also run the CPU suite once (`julia --project=. -t 8 test/runtests.jl`) to confirm the machine is sane. Julia 1.10 currently fails in `test_boris.jl` on some CI runners, a known issue being investigated on `chore/ci-check`, so a failure there is not yours.

## Suggested first goal

**A whole hydrodynamic step on the GPU** for a hydro-only problem (Sedov, then Kelvin-Helmholtz and Sod), with state that stays on the device between steps and is copied to the host only for output. That means porting the floors, the conversion, the ghost fill (periodic, outflow and reflecting first), the CFL reduction and the RK combination to `launch!` kernels, and making `Simulation` able to hold device arrays.

**Checkpoint 1: agree on the design with the author before writing code.** The main choices are:
- How `Simulation` gets device arrays: a type parameter for the array type (replacing `Array{T,4}` in fields and signatures) and a `backend` keyword in the constructor, or a smaller device-side state object. The first is cleaner but touches many signatures; propose the smallest change that lets `step!` run on the device.
- How to replace the `Threads.Atomic` repair counters and `reduce_max_jk`: device reductions (`mapreduce` on the array, or a KA reduction kernel). The reduction must give the same CFL on the CPU paths as today.
- Which boundary types to support on the device first, and what `FunctionBC` should do there (error clearly, or run a kernel).
- Whether to measure the array layout now (for example with a `PermutedDimsArray` prototype of the sweep) or after the step works.

**Checkpoint 2: show the measurements** before moving beyond hydro (MHD, radiation, gravity): time per step at $128^3$ and $256^3$ on the H200 against the CPU, the per-kernel split, and the agreement with the CPU.

## Rules that matter most here

- **Never edit `main`.** Use a branch and worktree (`git worktree add .claude/worktrees/<name> -b feat/<name>`). Changes land through a GitHub PR, merged only when the author asks, once the Docs and Julia 1.13 checks pass.
- **Every kernel you port must stay `==` to `CPUThreads` under `KABackend(KernelAbstractions.CPU())`.** Add it to `test/test_portable.jl`. On the GPU itself, check agreement to round-off in a script under `test/gpu/`, never in the regular suite, because CI has no GPU. Physics invariants still hold: conservation on periodic boxes and `nrepaired(sim) == 0`.
- **The CPU must not get slower.** Run `test/test_performance.jl` (under 8 bytes per interior cell per kernel) and compare `test/benchmarks.jl` before and after. CPU tiling stays as it is.
- **Kernel shape:** one cell, explicit arguments, no closures, no loop-invariant flags tested at run time (lift them to `Val`), and `Val(D)` from an explicit `grid.active[d] && ...` chain, never a runtime loop. A kernel writes only its own cell. Device types must be `isbits`.
- **Quokka fidelity:** a kernel should still transliterate to Quokka's C++. Quokka's source is the reference when a numerical detail is in doubt.
- **Known traps:** `flush_subnormals` does not reach `KABackend` launches. `StaticRows` exists only on the CPU. Scalar indexing of a `CuArray` from host code is slow or forbidden, so set `CUDA.allowscalar(false)` in your GPU scripts to find it.
- **Docs:** update `docs/parallel-findings.md` (a new section after §10, with the measurements), `docs/overview.md` ("Only the hydrodynamic sweep runs on a GPU so far"), `next-release.md` for any interface change, and `future.md`'s GPU plan. Then rebuild with `julia --project=. docs/make.jl` and check it ends with "every link and anchor resolves".
