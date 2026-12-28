# Performance

The speed of Honghu against Athena++, AthenaK and Quokka, the cost of one step per cell and per kernel, its scaling with threads, its speed on a GPU, a set of test runs on one CPU and GPU node, and its memory.

## Speed against Athena++

Athena++ ([Stone et al. 2020](https://scixplorer.org/abs/2020ApJS..249....4S/abstract)) is a production MHD code in C++, tuned for Intel CPUs and compilers. On one core of an AMD Threadripper PRO 7975WX (Zen 4), Honghu runs Athena++'s own MHD blast at 91% of Athena++'s speed. The problem is `inputs/mhd/athinput.blast` (PLM, HLLD, CFL 0.3, periodic) at $128^3$ as one block, 40 steps, no output:

| Code     | Build                                                                | Mcell-updates/s |
|:---------|:--------------------------------------------------------------|----------------:|
| Athena++ | Intel icpx, `-O3 -ipo -qopenmp-simd -march=native -fp-model=precise` |            2.91 |
| Honghu   | Julia 1.13                                                           |            2.64 |

Honghu does no reassociation and no approximate division. Athena++ is therefore built with IEEE-precise floating point too, so both codes do the arithmetic the source says. The schemes are close but not the same:

- Athena++'s VL2 predictor is a first-order half step. It is cheaper than the first of Honghu's two PLM stages of SSP-RK2.
- Honghu's HLLD carries the Minoshima & Miyoshi (2021) low-Mach and carbuncle terms.
- Honghu's constrained transport is Q26 with LD04 averaging, not Gardiner & Stone's.

The builds and the flags tried are in [`notes/performance-findings.md`](https://github.com/chongchonghe/Honghu.jl/blob/main/notes/performance-findings.md). This command runs Honghu's side of the table:

```bash
julia --project=. -t 1 notes/performance-experiments/athena_blast.jl 128 40
```

## Speed against AthenaK

AthenaK ([Stone et al. 2024](https://scixplorer.org/abs/2024arXiv240916053S/abstract)) is the Kokkos version of Athena++, for CPUs and GPUs. Its Table 1 gives the speed of its hydrodynamic and MHD solvers in million cell updates per second (Mzcps) on the [3D linear-wave test](tests-hydrodynamics.md#linear-sound-wave-in-3d). On CPUs, the test runs as one $128^3$ block with all the cores of the CPU; on GPUs, as a $512\times256\times256$ grid tiled with $128^3$ blocks. Honghu has the same problem built in, `Honghu.Problems.linear_wave`, with AthenaK's setup. The box is $[0, 3]\times[0, 1.5]^2$ (from AthenaK's input file, with the mesh and the block set to $128^3$ cells). The wave is the left fast wave (MHD) or the left sound wave (hydrodynamics), with amplitude $10^{-3}$. The paper does not state these settings. They come from AthenaK's input files `inputs/tests/linear_wave_{hydro,mhd}.athinput` (commit c5a0d7f), which also set `wave_flag = 0`, $\rho = 1$, $p = 0.6$ and $\mathbf b = (1, 1.4142136, 0.5)$ in the frame of the wave.

Honghu runs PLM of the primitive variables with the van Leer limiter, the LLF (Rusanov) Riemann solver and SSP-RK2 (Heun's method, AthenaK's `rk2`), at a Courant number of 0.3, as AthenaK's input files set them. For MHD it uses constrained transport of the face-centred field. This is the AthenaK paper's setup, or almost. The points where Honghu differs are listed below the table. The AthenaK rows are the numbers in the paper (Table 1), measured by its authors on their CPUs with all the cores of each. Honghu was measured on 2026-12-08 on 1, 4 and 8 cores of two machines, both with Julia 1.13.4. One is an Apple M2 Max Mac Studio (8 performance and 4 efficiency cores, 64 GB). The other is an Apple M5 Max laptop (6 performance and 12 efficiency cores, 128 GB, high power mode, on AC power). On a GPU, Honghu was measured the same day on one GCD of an AMD MI250X (Setonix, Pawsey; ROCm 7.0.1, AMDGPU.jl 2.13, Julia 1.13.4), and its MHD on 2026-12-16 on the same GPU (ROCm 6.4.1). Honghu runs the grids of the paper: on CPUs one $128^3$ block, and on the GPU the $512\times256\times256$ grid. Honghu's grid is always one uniform block, with ghost cells only at the domain boundary. AthenaK divides its GPU grid into $128^3$ MeshBlocks, each with its own layer of ghost cells, which it fills from the neighbouring blocks at every stage: work that Honghu's one block does not do.

| Code                | Device                             |      Hydro (Mzcps) |       MHD (Mzcps) |
|:--------------------|:-----------------------------------|-------------------:|------------------:|
| AthenaK (published) | Apple M1 Pro (8 CPU cores)         |                 34 |                11 |
| Honghu              | Apple M2 Max (1 / 4 / 8 CPU cores) |  9.0 / 27.2 / 34.8 | 3.8 / 11.5 / 17.0 |
| Honghu              | Apple M5 Max (1 / 4 / 8 CPU cores) | 13.3 / 34.4 / 52.7 | 5.5 / 14.4 / 23.0 |
| AthenaK (published) | AMD MI250 GPU (one GCD)            |                405 |               190 |
| Honghu              | AMD MI250X GPU (one GCD)           |                461 |               220 |

Each Honghu number is the mean over 10 steps after two warm-up steps, and is the best of three runs. macOS does not pin threads to cores, so the scheduler decides whether Honghu's threads run on performance or efficiency cores. Each GPU number is the mean over 50 steps after two warm-up steps, the same to 0.3% in two runs. AthenaK's paper gives its speeds per device and calls this one "AMD MI250", a card of two GCDs. It does not say whether the number is for one GCD or the whole card, but elsewhere it counts one GCD of an MI250X as one GPU, so the number is taken here to be for one GCD, as Honghu's is. The two GCDs have the same memory, 64 GB of HBM2e at 1.6 TB/s, and the same clock; an MI250X GCD has 110 compute units and an MI250 GCD 104, 6% more. Honghu's step is limited by memory, by its bandwidth in the update and by its latency in the Riemann kernels ([`notes/amdgpu-performance.md`](https://github.com/chongchonghe/Honghu.jl/blob/main/notes/amdgpu-performance.md)), so the extra compute units are worth at most 6% to it. Honghu's MHD runs the CPU's own cell kernels on the GPU, launched through `launch!` as the hydrodynamic ones are. An MHD step costs twice a hydrodynamic one there, as on a CPU: its Riemann kernels carry the transverse field and solve faces two rows into the ghosts across each direction, and constrained transport (the EMF and the induction update) takes a fifth of the step.

The setups differ in these points:

- MHD: Honghu's constrained transport is Quokka's, the Q26 EMF with LD04 averaging; AthenaK's is Gardiner & Stone's upwind CT. AthenaK's MHD LLF is the same Rusanov flux as Honghu's `LLFMHD`.
- The step: every row runs at a Courant number of 0.3. Honghu's time step uses a sum over directions, $\Delta t = C/\sum_d(s_d/\Delta x_d)$, and AthenaK's uses a minimum, so Honghu's step is the smaller. The benchmark times steps, and the cost of a cell update does not depend on the step size.

To measure Honghu's CPU rows on your machine, and its GPU rows on an AMD GPU ([On a GPU](#on-a-gpu) has the setup):

```bash
julia --project=. test/benchmarks_athenak.jl                    # 1, 4 and 8 threads
julia --project=. test/benchmarks_athenak.jl --threads=1,12     # chosen thread counts
julia --project=test/amdgpu -t 8 test/amdgpu/linear_wave_gpu.jl 50 128,128,128 256,256,256 512,256,256
```

## Cost per cell and per kernel

The cost of one step, per cell and per CPU core, for the same 3D blast wave at $128^3$ in three forms: the Sedov blast of `Honghu.Problems.sedov_blast`; the same blast with grey M1 radiation coupled to the gas ($\kappa = 100$, about one optical depth per cell, one radiation substep per step); and the same blast in a uniform magnetic field ($\beta = 1$ in the ambient gas). All three use PLM and SSP-RK2, with HLLC for the hydrodynamics and HLLD with constrained transport for MHD. One thread on a laptop (Apple M5 Max), Julia 1.13, `Float64`, measured 2026-11-28:

| | Hydrodynamics (blast wave) | Radiation hydrodynamics (blast wave + grey M1) | Magnetohydrodynamics (magnetised blast wave) |
|:---|---:|---:|---:|
| Mcell-updates per CPU-second | 8.32 | 3.34 | 3.38 |
| CPU-ns per cell-update | 120 | 299 | 296 |
| reconstruction (PLM) | 16 | 17 | 28 |
| Riemann solver (HLLC, HLLD) | 84 | 84 | 170 |
| flux divergence and stage update | 10 | 10 | 11 |
| EMF and induction (constrained transport) | | | 49 |
| radiation transport (HLL) | | 112 | |
| matter-radiation coupling (implicit) | | 53 | |
| conversions and floors | 6 | 11 | 13 |
| ghost cells | 0.4 | 0.4 | 11 |
| time step | 1 | 1 | 3 |
| other (copies, combines) | 4 | 11 | 10 |

The rows below the totals are CPU-ns per cell-update and add up to the total: a profile of whole steps assigns each sample to the kernel it was in, and the radiation rows hold everything under the transport operator and the coupling solve, ghost cells and floors included. A radiation run with more substeps per step pays the two radiation rows once per substep. With radiation, reconstruction and the Riemann solver cost what they cost without it, and MHD costs 2.5 times hydrodynamics, mostly in the HLLD solver and the edge-centred EMFs. To measure it on your machine:

```bash
julia --project=. -t 1 test/benchmarks.jl        # prints this table; an argument sets n
```

Allocation per step is flat in the grid size (152 KiB for hydrodynamics, 284 KiB with radiation, all of it threading overhead), and `test/test_performance.jl` asserts that every hot kernel stays below 8 bytes per cell to guard against closure-boxing regressions.

## Threads

The 3D Sedov blast at $128^3$, `Honghu.Problems.sedov_blast(n = 128, reconstruction = PLM())` with SSP-RK2, the default, 20 steps after one warm-up step, Apple M5 Max, Julia 1.13, measured 2026-11-28:

| Threads | 20 steps | per step | throughput |
|:---|---:|---:|---:|
| 1 | 5.11 s | 0.256 s | 8.21 Mcell-updates/s |
| 4 | 1.83 s | 0.091 s | 22.9 Mcell-updates/s |

Four threads are 2.8 times faster than one. To measure it on your machine, save this as `sedov_timing.jl` and run it with `-t 1` and with `-t 4`:

```julia
using Honghu
sim, _ = Honghu.Problems.sedov_blast(n = 128, reconstruction = PLM())
step!(sim)                                         # warm-up: compiles the step
t = @elapsed for _ in 1:20; step!(sim); end
println(Threads.nthreads(), " threads: ", t / 20, " s per step")
```

```bash
julia --project=. -t 1 sedov_timing.jl
julia --project=. -t 4 sedov_timing.jl
```

## On a compute node

On a 32-core workstation node (AMD Threadripper PRO 7975WX, one NUMA domain), the Sedov blast with PPM and SSP-RK3, the defaults before 2026-11-27, measured with `test/benchmarks_parallel.jl`:

| threads | $128^3$ per step | $256^3$ per step |
|---:|---:|---:|
| 1 | 1.20 s | 9.5 s |
| 8 | 0.20 s | 1.63 s |
| 16 | 0.115 s | 0.88 s |
| 32, pinned | 0.082 s | 0.67 s |
| 64, pinned | 0.078 s | 0.64 s |

## On a GPU

`Honghu.on_backend` copies a simulation built on the CPU to a GPU, where every pass of the hydrodynamic step runs as a cell kernel: ghost cells, floors, conversion, the Riemann solves, the stage update and the time step, with nothing copied to the host but the time step, the floor count and, with cooling, its four work counts (with self-gravity also whether the density changed, once per kick, and with particles whether one has moved since the last deposit, also once per kick, and whether one has left through an outflow face, with sinks the number of cells flagged to form one and the mass accreted, once per step (a step that forms sinks also copies the flagged cells' candidates and adds the new sinks on the host), and the residual norm after every V-cycle; the multigrid's bottom level is solved on the host, its right-hand side copied over and the answer back). The kernels are the CPU's. Without cooling or self-gravity, the state after a step is that of a CPU run that keeps subnormal numbers (`Simulation(flush_subnormals = false)`), to the bit; the GPU keeps them too. With the CPU's default flush, the two differ only where a result underflows below `floatmin(Float64)`: in a blast in CGS units, the momentum ahead of the shock, at $10^{-164}$ of its scale; with shock flattening, ahead of a blast, at $10^{-240}$ of a variable's scale after 500 steps. With cooling, the device's `log1p` and `^` are its own library's and differ from Julia's in the last bit for some arguments: `ExactCooling` turns that into round-off, and `HeunEulerCooling` can turn it into a different substep sequence, a difference of its own error tolerance, small for a smooth law but not bounded by round-off (after 500 steps of a supernova remnant on an MI250X, the table's cooling is the CPU's to the bit, a power law within $5\times10^{-13}$ of each variable's scale and a magnetic field within $1.3\times10^{-12}$: [Radiative cooling](cooling.md), Limits). The device covers the hydrodynamics (PCM, or PLM or PPM with or without shock flattening; HLLC or LLF; periodic, outflow, reflecting, `Fixed` or `FunctionBC` boundaries; mass scalars; a user source given as a [`CellSource`](reference/simulation.qmd#CellSource); two mass scalars cost a PPM blast 1.8 times its time at $256^3$ on an MI250X, 197 million cell updates per second against 352), ideal MHD (`HLLD`, `LLFMHD` or `HLLMHD`, with constrained transport: the field's ghost faces, the EMFs, the induction update and `divergence_b` are cell kernels too; periodic or outflow boundaries) and self-gravity with a uniform external field (the multigrid, James's method for isolated boundaries and the kicks, [Self-gravity](gravity.md#limitations)) with gravitating particles (their drift, kicks, boundaries, time step and cloud-in-cell deposit as kernels over the particles, [Particles](particles.md#limitations)), sinks (accretion as kernels over the cells of each sink's zone, formation's scan as a cell kernel), with either equation of state, `IdealGas` or `TabulatedEOS` (whose table moves to the device with it), radiative cooling (`cooling_step!` a cell kernel, the cooling table moved with it), and the Boris corrections of MHD (`GlobalBoris`, `AdaptiveBoris`, `RempelBoris`: the inertia of the step, the two-inertia solvers, the stage update in the Boris variables and the step's bound are cell kernels too, the stage update joining the kernel that takes the divergence of all three directions, a second form of the CPU's arithmetic that `test/test_portable.jl` holds to the bit; a low-beta blast with `AdaptiveBoris` runs at 156 million cell updates per second at $256^3$ on one GCD of an MI250X, against 175 million in ideal MHD, `test/amdgpu/boris_gpu.jl`), and supernova feedback (each exploding star's block of cells gathered by a kernel, the deposit computed on the host as on the CPU, and applied by a kernel over the touched cells), M1 radiation (grey or multigroup; every limiter of the reduced speed of light; dust; the implicit coupling a kernel over the cells), and photochemistry (`RosenbrockChem` or `BackwardEulerChem` in every cell). With self-gravity the state agrees with the CPU's to the solver's tolerance rather than to the bit: the norms that stop the multigrid and the mean of a periodic right-hand side are the device's own reductions, which add in an order of their own, and so do the particles' atomic deposit and the sinks' atomic requests and sums over their zones.

With radiation the state agrees with the CPU's to round-off: within $10^{-10}$ of each variable's scale after 100 steps (`test/amdgpu/radiation_gpu.jl`), since the device's `^` and `exp` differ from Julia's in the last bit. Photochemistry agrees as well with `BackwardEulerChem`, and to the tolerance of the solver with `RosenbrockChem`, whose choice of step sizes round-off can change ([Photochemistry](photochemistry.md#the-local-problem-an-error-controlled-rosenbrock-integrator)); `test/amdgpu/photochemistry_gpu.jl` compares both.

`on_backend` refuses what cannot run in a kernel, and names it. Each has an alternative that runs on both:

| Refused on a device | Take instead |
|:---|:---|
| `strang_sources` given as a function of the simulation | a [`CellSource`](reference/simulation.qmd#CellSource) |
| a boundary condition type of your own without a cell kernel | [`FunctionBC`](reference/simulation.qmd#FunctionBC) |
| a function that holds an array (it is not `isbits`) | for a boundary or an opacity, a callable struct whose table `Honghu._map_tables` moves; for a radiation source or an `emission`, a formula in position and time |
| `AdaptiveCoupling`; `QuokkaCoupling` with `DenseSolve`; `BracketedCoupling` with a root-finder other than `Brent` | `BracketedCoupling()`, the default |
| `OrdinaryDiffEqChem` | `RosenbrockChem()`, the default |

What self-gravity costs on a device, from `test/amdgpu/gravity_gpu.jl`: each problem runs 500 steps at the default solver tolerances on one GCD of an MI250X (ROCm 6.4.1), with `SelfGravity` and again with `gravity = nothing`, from the same initial state on the same grid. Each is timed as a whole loop of `step!`, the device synchronised at its two ends only, and gravity's share is the difference of the two times over the time with gravity. The Sedov blast is the run of `notes/amdgpu-performance.md` (PLM, outflow boundaries, $256^3$), whose 40.4 ms per step without gravity matches the 40.0 recorded there. The blast here runs with $G = 1$, isolated as its outflow box is.

| problem | grid | boundaries | Mzcps, no gravity | Mzcps, gravity | gravity's share of the step | V-cycles per solve |
|:--|:--|:--|--:|--:|--:|--:|
| Jeans wave, $k_J/k = 1/2$ | $256^3$ | periodic | 352.4 | 171.5 | 51% | 3.9 |
| Quokka's spherical collapse | $128^3$ | isolated | 318.5 | 174.5 | 45% | 0.7 |
| Sedov blast | $256^3$ | isolated | 415.5 | 111.4 | 73% | 7.1 |

Gravity's share follows the V-cycles per solve, which a warm start keeps low where the density changes little in a step: 0.7 in the collapse, 7.1 in the blast, whose shock moves mass across cells every step. Even with less than one V-cycle per solve, the collapse spends 45% of its step on gravity: the right-hand side, the boundary values of James's method and the two kicks are paid every step.

On AthenaK's linear wave with AthenaK's scheme (PLM with the van Leer limiter, LLF, SSP-RK2, a Courant number of 0.3), one GCD of an AMD MI250X (Setonix, Pawsey; ROCm 7.0.1, AMDGPU.jl 2.13, Julia 1.13.4) runs at 461 million cell updates per second on AthenaK's GPU grid, $512\times256\times256$, against AthenaK's 405 million on an MI250, and its MHD wave (LLFMHD, constrained transport) at 220 million, against AthenaK's 190 million ([Speed against AthenaK](#speed-against-athenak) has the table and the differences). A GPU runs the step differently from a CPU, in three ways that leave the arithmetic of each cell alone: the Riemann kernel reconstructs the interface states, and flattens them with `flattening = true`, as it reads them (`FaceStates`) instead of a reconstruction pass and a flattening pass writing them to memory; one kernel takes the flux divergence of all three directions and the Runge-Kutta stage, as Quokka's `PredictStep` does; and the workgroups are boxes along all three directions (`MI250X_WORKGROUPS`). [`notes/amdgpu-performance.md`](https://github.com/chongchonghe/Honghu.jl/blob/main/notes/amdgpu-performance.md) records what each change bought and where the time goes.

```julia
using Honghu, AMDGPU, KernelAbstractions
sim, _ = Honghu.Problems.linear_wave(nx = 512, ny = 256, nz = 256, reconstruction = PLM(VanLeer()),
                                     riemann = LLF(), integrator = SSPRK2(), cfl = 0.3)
gpu = Honghu.on_backend(sim, Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...))
step!(gpu)                                            # warm-up: compiles the kernels
AMDGPU.synchronize()
t = @elapsed (for _ in 1:20; step!(gpu); end; AMDGPU.synchronize())
println(512 * 256 * 256 * 20 / t / 1e6, " Mcell-updates/s")
```

With `mhd = true, riemann = LLFMHD()` in `linear_wave` the same lines run the MHD wave. `test/amdgpu/linear_wave_gpu.jl` (with `--mhd` for MHD) checks the device against the CPU and measures it; `test/amdgpu/README.md` says how to set up ROCm for AMDGPU.jl.

## A supernova remnant against Quokka

The test [Supernova remnants in a uniform medium](tests-particles.md#supernova-remnants-in-a-uniform-medium) at $n_{\rm H} = 1$ cm$^{-3}$ was run on one GCD of an AMD MI250X (Setonix, Pawsey; ROCm 6.4.1) by Honghu (AMDGPU.jl, Julia 1.13.4) and by Quokka (commit `ee7e2ed80`, HIP), on 2026-12-25. The problem is one supernova of $10^{51}$ erg with the composite scheme ([`SNThermalOrThermalMomentum`](reference/particles.qmd#SNThermalOrThermalMomentum)), in a periodic box of 256 pc, cooled by the resampled table, with the table's temperature. Both codes run hydrodynamics with PPM, shock flattening, HLLC and SSP-RK2 at their default Courant numbers, 0.9 in Honghu and 0.3 in Quokka: Honghu's bounds the sum of the signal speeds over the three directions and Quokka's takes one, $|\mathbf v| + c$, so in gas at rest the two steps are the same ([Time integration](hydrodynamics.md#time-integration)). Quokka runs the problem as `SNRemnant`, which is its `testSN.cpp` without the magnetic field, the passive scalar, the second star and the boosted second run, with Honghu's star and ambient state (`test/amdgpu/quokka_SNRemnant/`). Each code reduces the radial momentum about the star on the device after every step of the run to $5\,t_{\rm sf}$.

| Run | Code | steps | wall time (s) | Mzcps | $p_{r,\max}/P_{\rm snr}$ |
|:--|:--|--:|--:|--:|--:|
| $64^3$ (4 pc) to $5\,t_{\rm sf}$ | Quokka | 70 | 0.47 | 38.7 | 0.874 |
| | Honghu | 48 | 0.11 | 116.4 | 0.899 |
| $64^3$, 200 steps | Quokka | | | 39.7 | |
| | Honghu | | | 128.3 | |
| $128^3$, 200 steps | Quokka | | | 83.5 | |
| | Honghu | | | 230.2 | |
| $256^3$, 200 steps | Quokka | | | 91.9 | |
| | Honghu | | | 265.2 | |

A Honghu step costs about a third of a Quokka step at every size: 3.2 times as many cell updates per second at $64^3$, 2.8 at $128^3$ and 2.9 at $256^3$. Neither code fills the GPU at $64^3$. Honghu reaches $5\,t_{\rm sf}$ in 0.11 s against Quokka's 0.47 s, from the cheaper step and from fewer steps: Quokka's grow by at most 1.1 per step from its first. The largest radial momenta differ by 2.9%; at a Courant number of 0.3 Honghu takes 143 steps and its momentum is 0.884, 1.1% from Quokka's. Honghu's deposit departs from Quokka's to conserve mass, momentum and energy exactly ([Particles §4.4](particles.md#the-composite-scheme)), Quokka adds artificial viscosity (coefficient 0.1, as `testSN.cpp` sets it) and reconstructs the internal energy, and its star explodes at the end of its first step, at $10^{10}$ s (0.14% of the run), where Honghu's explodes in the setup.

Each wall time is measured from the explosion to the end, with the device synchronised. The throughput rows time 200 steps. Honghu times them after two warm-up steps. Quokka's time is the difference of the wall times of `evolve()` over 220 and over 20 steps, which removes its setup; its grid is one box at $64^3$ and boxes of $128^3$ above (`amr.max_grid_size = 128`). At $256^3$ one box gives 92.2 Mzcps, and a second run with boxes of $128^3$ gave the same 91.9; boxes of $64^3$ slow the $128^3$ grid to 70.9. Quokka's step limit lets the step grow by at most a factor of 1.1 per step. Its run therefore starts at `initial_dt = 1e10` s: from `initial_dt = 1e9` s it takes 93 steps and 0.62 s, and from $10^3$ s 238 steps and 1.63 s, to a $p_{r,\max}$ within 0.1%. Quokka's `SNRemnant` also reduces the radial momentum after every step of its throughput runs, where Honghu's does not.

To run Honghu's side, on a GPU node set up as in [On a GPU](#on-a-gpu); `test/amdgpu/quokka_SNRemnant/README.md` builds and runs Quokka's:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/sn_remnant_quokka.jl            # 200 steps at 64^3, 128^3, 256^3
```

## A test run on a CPU and GPU node

The test suite, the default checks of the `test/amdgpu/` scripts on the GPU and on the CPU, and two CPU benchmarks (`test/benchmarks_athenak.jl` and `test/benchmarks_parallel.jl`), run on 2026-12-25 at commit `2337d37`. The node has two AMD EPYC 7413 CPUs (Zen 3, 24 cores each) and one AMD Instinct MI210 (gfx90a, 64 GB), with ROCm 10.2, AMDGPU.jl 2.13.1 and Julia 1.13.5 (1.13.4 for the CPU scripts and benchmarks). This is the record of one run on one machine, which no figure target makes; `test/ci-gpu.sh`, added after that commit, runs the same GPU scripts. Everything that ran passed:

| Run | Result |
|:---|:---|
| Test suite, Julia 1.10 | 5953 of 5953 tests pass |
| Test suite, Julia 1.13 | 5954 of 5954 tests pass |
| Test suite, Julia 1.13, bounds checking on | 5840 of 5840 tests pass (without `test_performance.jl`) |
| `test/amdgpu/` on the GPU, against `CPUThreads` | 12 of 12 scripts pass |
| `test/amdgpu/` on the CPU, KernelAbstractions' CPU backend against `CPUThreads` | 11 of 11 scripts pass |

This record does not cover:

- `sn_gravity_gpu.jl --terminal`, the check of a supernova remnant's terminal momentum at $64^3$, which `test/ci-gpu.sh` does not run either;
- `sinks_gpu.jl` on the CPU, because it has no CPU mode;
- `test/gpu/`, which needs an NVIDIA GPU;
- `test/benchmarks.jl`, the cost of a step on one thread.

The GPU scripts make 33 comparisons with the CPU, most of them over 500 steps and the sinks and the outflow particles over 100. In 23 the two states are identical to the bit. The other ten have a multigrid solve, particles or a cooling law that calls the device's own `log1p` or `^`. They agree to round-off, within a tolerance of $10^{-10}$. The difference is the largest over each variable's scale:

| Script | Comparisons | Identical | Largest difference |
|:---|---:|---:|---:|
| `sedov` | 1 | 1 | 0 |
| `linear_wave` | 1 | 1 | 0 |
| `linear_wave_mhd` | 3 | 3 | 0 |
| `boris` | 3 | 3 | 0 |
| `flattening` | 4 | 4 | 0 |
| `scalars_bcs` | 2 | 2 | 0 |
| `tabulated_eos` | 4 | 4 | 0 |
| `cooling` | 4 | 2 | $1.3\times10^{-12}$ |
| `gravity` | 6 | 3 | $3.0\times10^{-12}$ |
| `particles` | 2 | 0 | $5.5\times10^{-15}$ |
| `sinks` | 2 | 0 | $5.6\times10^{-12}$ |
| `sn_gravity` | 1 | 0 | $3.1\times10^{-14}$ |

The throughput of the MI210, each the mean over 500 steps after two warm-up steps, with SSP-RK2 throughout:

| Case | Grid | Mzcps |
|:---|:---|---:|
| Linear wave, PLM, LLF | $512\times256\times256$ | 452.8 |
| Linear wave, MHD, PLM, LLFMHD | $512\times256\times256$ | 212.4 |
| Sedov blast, PLM, HLLC | $256^3$ | 410.8 |
| ... with self-gravity (isolated) | $256^3$ | 104.7 |
| Blast in CGS units, tabulated equation of state, PLM, HLLC | $256^3$ | 407.6 |
| Sedov blast, PPM, HLLC, shock flattening | $256^3$ | 299.7 |
| Blast, PPM, HLLC, two mass scalars | $256^3$ | 201.5 |
| Low-beta MHD blast, PPM, HLLD | $256^3$ | 167.0 |
| ... with the adaptive Boris correction | $256^3$ | 150.4 |
| Cooling supernova remnant, PPM, HLLC | $256^3$ | 299.7 |
| Supernova remnant with cooling, self-gravity, a star and shock flattening | $256^3$ | 131.5 |
| Jeans wave with self-gravity (periodic), PPM, HLLC | $256^3$ | 161.9 |
| Spherical collapse with $10^5$ particles, PPM, HLLC | $128^3$ | 96.7 |
| Collapse with 1000 sinks, PLM, HLLC | $128^3$ | 38.7 |

On AthenaK's linear wave the MI210 runs at 98% (hydrodynamics) and 97% (MHD) of the speed measured on one GCD of an MI250X ([Speed against AthenaK](#speed-against-athenak)).

The CPU benchmarks ran on one socket, pinned to its 24 cores, while a GPU script used cores of the other socket. The linear wave is `test/benchmarks_athenak.jl` at $128^3$, the best of three runs of 10 steps; the Sedov blast is `test/benchmarks_parallel.jl` at $128^3$, the best of seven steps:

| Threads | Linear wave, hydro, PLM, LLF (Mzcps) | Linear wave, MHD, PLM, LLFMHD (Mzcps) | Sedov blast, PPM, HLLC (Mzcps) |
|---:|---:|---:|---:|
| 1 | 7.5 | 3.3 | 2.2 |
| 8 | 25.0 | 5.3 | 13.3 |
| 24 | 24.1 | 5.1 | 20.0 |

The linear wave speeds up 3.3 times (hydrodynamics) and 1.6 times (MHD) on 8 threads and gains nothing beyond, while the Sedov blast, which does more arithmetic per cell (PPM and HLLC against PLM and LLF), still gains at 24. That is the pattern of a step limited by the socket's memory bandwidth, but the step was not profiled to confirm it.

To repeat the runs:

```bash
test/ci.sh -j --bounds                                                     # the suite
test/ci-gpu.sh                                                             # test/amdgpu on the GPU, about 50 min
julia --project=test/amdgpu -t 16 test/amdgpu/sedov_gpu.jl --backend=cpu   # one of its scripts on the CPU
taskset -c 0-23 julia --project=. test/benchmarks_athenak.jl --threads=1,8,24
for t in 1 8 24; do taskset -c 0-23 julia --project=. -t $t test/benchmarks_parallel.jl 128; done
```

## Memory

Buffers scale as roughly `72 * ncells * 8` bytes when grey radiation is enabled and `35 * ncells * 8` without, where `ncells` includes ghost cells. A $128^3$ radiation-hydrodynamics run uses about 1.4 GB; pure hydrodynamics at $128^3$ uses about 0.7 GB. Every radiation buffer has `4 * ngroups` components per cell, so the radiation half of that footprint scales linearly with the number of frequency groups.
