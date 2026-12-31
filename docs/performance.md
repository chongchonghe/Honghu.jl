# Performance

The speed of Honghu against Athena++, AthenaK and Quokka, the cost of one step per cell and per kernel, its scaling with threads, its speed on a GPU, a set of test runs on one CPU and GPU node, and its memory.

## Speed against Athena++

Athena++ ([Stone et al. 2020](https://scixplorer.org/abs/2020ApJS..249....4S/abstract)) is a production MHD code in C++, tuned for Intel CPUs and compilers. On one core of an AMD Threadripper PRO 7975WX (Zen 4), Honghu as of November 2026 ran Athena++'s own MHD blast at 91% of Athena++'s speed. The problem is `inputs/mhd/athinput.blast` (PLM, HLLD, CFL 0.3, periodic) at $128^3$ as one block, 40 steps, no output:

| Code     | Build                                                                | Mcell-updates/s |
|:---------|:--------------------------------------------------------------|----------------:|
| Athena++ | Intel icpx, `-O3 -ipo -qopenmp-simd -march=native -fp-model=precise` |            2.91 |
| Honghu   | Julia 1.13                                                           |            2.64 |

Honghu's number was measured before MHD fused its reconstruction into the Riemann solver, which costs a few percent on one core with PLM.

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

Honghu runs PLM of the primitive variables with the van Leer limiter, the LLF (Rusanov) Riemann solver and SSP-RK2 (Heun's method, AthenaK's `rk2`), at a Courant number of 0.3, as AthenaK's input files set them. For MHD it uses constrained transport of the face-centred field. This is the AthenaK paper's setup, or almost. The points where Honghu differs are listed below the table. The AthenaK rows are the numbers in the paper (Table 1), measured by its authors on their CPUs with all the cores of each. Honghu was measured on 2026-12-08 on 1, 4 and 8 cores of two machines, both with Julia 1.13.4. One is an Apple M2 Max Mac Studio (8 performance and 4 efficiency cores, 64 GB). The other is an Apple M5 Max laptop (6 performance and 12 efficiency cores, 128 GB, high power mode, on AC power). On a GPU, Honghu was measured on 2026-12-28 on an AMD Instinct MI210 (ROCm 10.2, AMDGPU.jl 2.13.1, Julia 1.13.5). Honghu runs the grids of the paper: on CPUs one $128^3$ block, and on the GPU the $512\times256\times256$ grid. Honghu's grid is always one uniform block, with ghost cells only at the domain boundary. AthenaK divides its GPU grid into $128^3$ MeshBlocks, each with its own layer of ghost cells, which it fills from the neighbouring blocks at every stage: work that Honghu's one block does not do.

| Code                | Device                             |      Hydro (Mzcps) |       MHD (Mzcps) |
|:--------------------|:-----------------------------------|-------------------:|------------------:|
| AthenaK (published) | Apple M1 Pro (8 CPU cores)         |                 34 |                11 |
| Honghu              | Apple M2 Max (1 / 4 / 8 CPU cores) |  9.0 / 27.2 / 34.8 | 3.8 / 11.5 / 17.0 |
| Honghu              | Apple M5 Max (1 / 4 / 8 CPU cores) | 13.3 / 34.4 / 52.7 | 5.5 / 14.4 / 23.0 |
| AthenaK (published) | AMD MI250 GPU (one GCD)            |                405 |               190 |
| Honghu              | AMD MI210 GPU                      |                475 |               217 |
| Honghu, `DualEnergy` | AMD MI210 GPU                     |                414 |               199 |

The MHD numbers on the Apple CPUs were measured before MHD fused its reconstruction into the Riemann solver.

The MI210 is the single-die version of the MI250. An MI250 is a card of two graphics compute dies (GCDs), which a program sees as two GPUs, and an MI210 is [a card with one of them](https://www.tomshardware.com/news/amd-launches-instinct-mi210-pcie-card): 104 compute units and 64 GB of memory, against 208 ("104 per GCD") and 128 GB, both of the CDNA2 architecture (gfx90a), in [AMD's table](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html), and 1.6 TB/s of memory bandwidth against 3.2. AthenaK's paper gives its speeds per device and calls this one "AMD MI250". It does not say whether the number is for one GCD or for the whole card, but elsewhere it counts one GCD of an MI250X as one GPU, so the number is taken here to be for one GCD. On that reading the GPU rows compare the two codes on the same amount of hardware. The host, the power limit of the card and the software differ, and how much they matter was not measured.

With the [dual energy formalism](hydrodynamics.md#dual-energy) Honghu stays above the speed AthenaK reports without one, by 2% (hydrodynamics) and 5% (MHD). No cell of this wave takes its energy from the entropy, but every cell evolves it: in gas stirred at up to Mach 21, where cells do, a PPM step at $256^3$ costs 1.13 times as much with `DualEnergy` with HLLC (324 against 367 Mzcps) and 1.07 times with HLLD and MHD (160 against 171), the means over 500 steps of `test/amdgpu/dual_energy_gpu.jl`.

Each CPU number of Honghu is the mean over 10 steps after two warm-up steps, and is the best of three runs. macOS does not pin threads to cores, so the scheduler decides whether Honghu's threads run on performance or efficiency cores. Each GPU number is the mean over 500 steps after two warm-up steps, with the defaults of `test/amdgpu/linear_wave_gpu.jl`; two runs agree to 0.5%. Honghu's MHD runs the CPU's own cell kernels on the GPU, launched through `launch!` as the hydrodynamic ones are. An MHD step costs twice a hydrodynamic one there, as on a CPU: its Riemann kernels carry the transverse field and solve faces two rows into the ghosts across each direction, and constrained transport (the EMF and the induction update) comes on top.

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

The MHD column was measured while MHD still reconstructed in a pass of its own. It now reconstructs inside the Riemann solver, so `test/benchmarks.jl` gives that time in the Riemann solver's row, and none for the reconstruction, and the total differs too.

The rows below the totals are CPU-ns per cell-update and add up to the total: a profile of whole steps assigns each sample to the kernel it was in, and the radiation rows hold everything under the transport operator and the coupling solve, ghost cells and floors included. A radiation run with more substeps per step pays the two radiation rows once per substep. With radiation, reconstruction and the Riemann solver cost what they cost without it, and MHD costs 2.5 times hydrodynamics, mostly in the HLLD solver and the edge-centred EMFs. To measure it on your machine:

```bash
julia --project=. -t 1 test/benchmarks.jl        # prints this table; an argument sets n
```

Allocation per step is flat in the grid size (152 KiB for hydrodynamics, 284 KiB with radiation, all of it threading overhead), and `test/test_performance.jl` asserts that every hot kernel stays below 8 bytes per cell to guard against closure-boxing regressions.

## Threads

The 3D Sedov blast at $128^3$, `Honghu.Problems.sedov_blast(n = 128, reconstruction = PLM())` with SSP-RK2, the default, 20 steps after one warm-up step, Apple M5 Max, Julia 1.13, measured 2026-11-28:

| Threads | 20 steps | wall ns per cell update | throughput |
|:---|---:|---:|---:|
| 1 | 5.11 s | 122 | 8.21 Mcell-updates/s |
| 4 | 1.83 s | 43.6 | 22.9 Mcell-updates/s |

Four threads are 2.8 times faster than one. To measure it on your machine, save this as `sedov_timing.jl` and run it with `-t 1` and with `-t 4`:

```julia
using Honghu
sim, _ = Honghu.Problems.sedov_blast(n = 128, reconstruction = PLM())
step!(sim)                                         # warm-up: compiles the step
t = @elapsed for _ in 1:20; step!(sim); end
println(Threads.nthreads(), " threads: ", 1e9t / 20 / 128^3, " wall ns per cell update")
```

```bash
julia --project=. -t 1 sedov_timing.jl
julia --project=. -t 4 sedov_timing.jl
```

## On a compute node

On a 32-core workstation node (AMD Threadripper PRO 7975WX, one NUMA domain), the Sedov blast with PPM and SSP-RK3, the defaults before 2026-11-27, measured with `test/benchmarks_parallel.jl`, in ns of wall time per cell update:

| threads | $128^3$ | $256^3$ |
|---:|---:|---:|
| 1 | 572 | 566 |
| 8 | 95 | 97 |
| 16 | 55 | 52 |
| 32, pinned | 39 | 40 |
| 64, pinned | 37 | 38 |

## On a GPU

`Honghu.on_backend` copies a simulation built on the CPU to a GPU, where every pass of the hydrodynamic step runs as a cell kernel: ghost cells, floors, conversion, the Riemann solves, the stage update and the time step, with nothing copied to the host but the time step, the floor count and, with cooling, its four work counts (with self-gravity also whether the density changed, once per kick, and with particles whether one has moved since the last deposit, also once per kick, and whether one has left through an outflow face, with sinks the number of cells flagged to form one and the mass accreted, once per step (a step that forms sinks also copies the flagged cells' candidates and adds the new sinks on the host), and the residual norm after every V-cycle; the multigrid's bottom level is solved on the host, its right-hand side copied over and the answer back). The kernels are the CPU's. On an AMD GPU, without cooling, self-gravity or `DualEnergy`, the state after a step is that of a CPU run that keeps subnormal numbers (`Simulation(flush_subnormals = false)`), to the bit; the GPU keeps them too. With the CPU's default flush, the two differ only where a result underflows below `floatmin(Float64)`: in a blast in CGS units, the momentum ahead of the shock, at $10^{-164}$ of its scale; with shock flattening, ahead of a blast, at $10^{-240}$ of a variable's scale after 500 steps. The entropy of `DualEnergy` is a power of the density, taken with the device's `exp` and `log`, so with it the state agrees to round-off. With cooling, the device's `log1p` and `^` are its own library's and differ from Julia's in the last bit for some arguments: `ExactCooling` turns that into round-off, and `HeunEulerCooling` can turn it into a different substep sequence, a difference of its own error tolerance, small for a smooth law but not bounded by round-off (after 500 steps of a supernova remnant on an MI210, the table's cooling is the CPU's to the bit, a power law within $5\times10^{-13}$ of each variable's scale and a magnetic field within $1.3\times10^{-12}$: [Radiative cooling](cooling.md), Limits). The device covers the hydrodynamics (PCM, or PLM or PPM with or without shock flattening; `DualEnergy`; HLLC or LLF; periodic, outflow, reflecting, `Fixed` or `FunctionBC` boundaries; mass scalars; a user source given as a [`CellSource`](reference/simulation.qmd#CellSource); two mass scalars cost a PPM blast 1.7 times its time at $256^3$ on an MI210, 210 million cell updates per second against 363), ideal MHD (`HLLD`, `LLFMHD` or `HLLMHD`, with constrained transport: the field's ghost faces, the EMFs, the induction update and `divergence_b` are cell kernels too; periodic or outflow boundaries) and self-gravity with a uniform external field (the multigrid, James's method for isolated boundaries and the kicks, [Self-gravity](gravity.md#limitations)) with gravitating particles (their drift, kicks, boundaries, time step and cloud-in-cell deposit as kernels over the particles, [Particles](particles.md#limitations)), sinks (accretion as kernels over the cells of each sink's zone, formation's scan as a cell kernel), with either equation of state, `IdealGas` or `TabulatedEOS` (whose table moves to the device with it), radiative cooling (`cooling_step!` a cell kernel, the cooling table moved with it), and the Boris corrections of MHD (`GlobalBoris`, `AdaptiveBoris`, `RempelBoris`: the inertia of the step, the two-inertia solvers, the stage update in the Boris variables and the step's bound are cell kernels too, the stage update joining the kernel that takes the divergence of all three directions, the same kernel as on the CPU; a low-beta blast with `AdaptiveBoris` runs at 153 million cell updates per second at $256^3$ on an MI210, against 170 million in ideal MHD, `test/amdgpu/boris_gpu.jl`), and supernova feedback (each exploding star's block of cells gathered by a kernel, the deposit computed on the host as on the CPU, and applied by a kernel over the touched cells), M1 radiation (grey or multigroup; every limiter of the reduced speed of light; dust; the implicit coupling a kernel over the cells), and photochemistry (`RosenbrockChem` or `BackwardEulerChem` in every cell). With self-gravity the state agrees with the CPU's to the solver's tolerance rather than to the bit: the norms that stop the multigrid and the mean of a periodic right-hand side are the device's own reductions, which add in an order of their own, and so do the particles' atomic deposit and the sinks' atomic requests and sums over their zones.

With radiation the state agrees with the CPU's to round-off: within $10^{-10}$ of each variable's scale after 100 steps (`test/amdgpu/radiation_gpu.jl`), since the device's `^` and `exp` differ from Julia's in the last bit. Photochemistry agrees as well with `BackwardEulerChem`, and to the tolerance of the solver with `RosenbrockChem`, whose choice of step sizes round-off can change ([Photochemistry](photochemistry.md#the-local-problem-an-error-controlled-rosenbrock-integrator)); `test/amdgpu/photochemistry_gpu.jl` compares both.

An NVIDIA GPU runs every module too, with `using CUDA` in the place of `AMDGPU`:

```julia
using Honghu, CUDA, KernelAbstractions
sim, tend = Honghu.Problems.sedov_blast(n = 128)
gpu = Honghu.on_backend(sim, Honghu.KABackend(CUDABackend(); Honghu.NVIDIA_WORKGROUPS...))
run!(gpu; tmax = tend)
```

`NVIDIA_WORKGROUPS` sets how many cells a workgroup takes along each direction. It changes the speed and not the state, and without it KernelAbstractions takes rows along $x$. The time the kernels of one step take on the GPU, in ms, at $256^3$ with SSP-RK2 (hydrodynamics: the Sedov blast with PPM and HLLC; MHD: AthenaK's linear wave with PLM and LLFMHD), one run of ten steps for each box, by `julia --project=test/gpu -t 8 notes/performance-experiments/nvidia_workgroups.jl sedov` (or `mhd`) with CUDA.jl 6.6.0, CUDA 12.9 and Julia 1.13.6:

| Workgroup | H200, hydrodynamics | H200, MHD | A100, hydrodynamics | A100, MHD |
|:---|---:|---:|---:|---:|
| KernelAbstractions' own | 21.4 | 31.5 | 41.5 | 60.3 |
| `MI250X_WORKGROUPS` | 18.9 | 26.8 | 41.2 | 48.2 |
| (32, 2, 4) | 18.1 | 26.8 | 38.7 | 47.5 |
| (32, 4, 2) | 18.1 | 26.7 | 39.0 | 46.3 |
| (16, 4, 4) | 18.3 | 26.6 | 39.3 | 48.1 |
| (64, 2, 2) | 18.5 | 28.1 | 39.2 | 48.1 |
| (16, 8, 2) | 18.3 | 26.6 | 40.2 | 46.9 |
| (16, 2, 8) | 18.5 | 26.7 | 39.3 | 49.5 |
| (64, 4, 1) | 18.6 | 24.7 | 38.2 | 49.0 |
| (32, 8, 1), `NVIDIA_WORKGROUPS` | 18.2 | 23.8 | 37.6 | 48.1 |

A smaller grid gains less. At $128^3$ on the H200 the same script gives 2.52 ms with KernelAbstractions' own workgroups and 2.48 ms with `NVIDIA_WORKGROUPS` for hydrodynamics, and 3.76 and 3.59 ms for MHD. What it does to a whole step at $128^3$ on the A100, two runs with each choice that agree within 1%, from `test/amdgpu/physics_cost.jl` with `DEVICE` in `test/amdgpu/common.jl` set to each: 4 to 9% less wall time with radiation, 16% less with dust, 11 to 19% less with `RosenbrockChem`, and no more than 2% either way for hydrodynamics, MHD and self-gravity alone. Photoionization with `BackwardEulerChem` is slower, by 3% with 1 radiation substep and 6% with 3 (18.0 against 19.1 ns per cell update); it was not traced to a kernel, and the H200 does not show it.

CUDA.jl compiles `a * b + c` into one operation that rounds once, where the CPU and AMDGPU.jl round twice, so on an NVIDIA GPU no state is the CPU's to the bit. The scripts of `test/amdgpu/` compile their comparisons without it, and then hold an NVIDIA GPU to the tolerances of an AMD one. A run of yours has it, and differs from the CPU's by round-off in every operation. Where the flow or a solver amplifies round-off, the states end up much further apart, as two CPU runs do whose initial gas states differ in the last bit: after 500 steps of these cases of the scripts, where the table gives no other number, the largest difference over each variable's scale is

| Case | NVIDIA GPU, fused, against the CPU | CPU against itself, the gas changed in the last bit |
|:---|---:|---:|
| Low-beta MHD blast, `GlobalBoris` | $5.4\times10^{-3}$ | $5.2\times10^{-3}$ |
| ... with `AdaptiveBoris` | $9.3\times10^{-4}$ | $1.1\times10^{-3}$ |
| ... with `RempelBoris` | $3.7\times10^{-4}$ | $3.7\times10^{-4}$ |
| Supernova remnant, `HeunEulerCooling` of the table | $1.5\times10^{-2}$ | $1.6\times10^{-2}$ |
| ... `HeunEulerCooling` of a power law | $1.9\times10^{-11}$ | $1.5\times10^{-11}$ |
| ... `ExactCooling` of the table | $9.5\times10^{-13}$ | $1.1\times10^{-12}$ |
| ... `ExactCooling` with a magnetic field | $1.2\times10^{-12}$ | $1.7\times10^{-12}$ |
| ... with self-gravity and three exploding stars | $7.5\times10^{-14}$ | $7.6\times10^{-14}$ |
| `DualEnergy`, the largest of four cases | $4.9\times10^{-12}$ | $3.1\times10^{-11}$ |
| Blasts with shock flattening, the largest of four (`flattening_gpu.jl`) | $1.3\times10^{-13}$ | $4.1\times10^{-3}$ |
| Linear MHD wave, PPM, HLLD | $2.2\times10^{-9}$ | $2.4\times10^{-9}$ |
| ... PLM, LLF | $2.5\times10^{-11}$ | $2.6\times10^{-11}$ |
| Ionization fronts, `RosenbrockChem`, 50 steps | $1.5\times10^{-3}$ | $3.5\times10^{-3}$ |
| ... `BackwardEulerChem`, 10 or 100 steps | $4.6\times10^{-11}$ | $6.0\times10^{-12}$ |

The second column is a scale for the first, not a bound on it: it changes the gas variables once, at the start, and leaves the magnetic field, the radiation, the entropy and the particles as they are. Each of the four blasts with shock flattening differs by $7\times10^{-4}$ or more in it, so a flattened blast of yours may differ from the CPU's by as much, though these did not. With `BackwardEulerChem` the fused run is about 8 times further from the CPU's than the second column, and takes 4 to 7% more solver steps. The other cases, the outflow MHD blast of `linear_wave_gpu.jl --mhd` and MHD with `TabulatedEOS` among them, differ by less than $10^{-11}$ in the first column, and the linear MHD wave with `DualEnergy` as it does without. The first column is `boris_gpu.jl`, `cooling_gpu.jl`, `sn_gravity_gpu.jl`, `dual_energy_gpu.jl`, `flattening_gpu.jl`, `linear_wave_gpu.jl --mhd` and `photochemistry_gpu.jl` with `--fused`, on an RTX PRO 6000 Blackwell Max-Q (CUDA.jl 6.6.0, CUDA 13.5, Julia 1.13.5), and the second the same scripts with `--perturbed`, on 8 threads of the CPU beside it.

`on_backend` refuses what cannot run in a kernel, and names it. For each, the table names what runs on both:

| Refused on a device | Take instead |
|:---|:---|
| `strang_sources` given as a function of the simulation | a [`CellSource`](reference/simulation.qmd#CellSource) |
| a boundary condition type of your own without a cell kernel | [`FunctionBC`](reference/simulation.qmd#FunctionBC) |
| a function that holds an array (it is not `isbits`) | for a boundary or an opacity, a callable struct whose table `Honghu._map_tables` moves; for a radiation source or an `emission`, a formula in position and time |
| `AdaptiveCoupling`; `QuokkaCoupling` with `DenseSolve`; `BracketedCoupling` with a root-finder other than `Brent` | `BracketedCoupling()`, the default |
| `OrdinaryDiffEqChem` | `RosenbrockChem()`, the default |
| more than 32 radiation groups | 32 or fewer |

What each piece of physics costs on one GPU, from `test/amdgpu/physics_cost.jl` on an MI210: every row adds one thing to the row it names, on $128^3$ cells with PPM, HLLC (HLLD with MHD) and SSP-RK2. A cell update is one whole step of one cell: both stages of the gas and every radiation substep with its implicit coupling and chemistry. The number of radiation substeps is fixed at 1 or 3. The radiation and MHD rows are a hot sphere full of radiation in a moving gas; the photoionization rows are the D-type front at its start, where `RosenbrockChem` takes about 11 internal steps per cell and burn. Each number is the median of seven blocks of about a second.

| # | physics | radiation substeps | ns per cell update | relative to hydrodynamics | Mzcps |
|--:|:--|--:|--:|--:|--:|
| 1 | hydrodynamics | none | 3.0 | 1.0 | 331.1 |
| 2 | 1 + grey radiation | 1 | 8.0 | 2.7 | 124.3 |
| 3 | 1 + grey radiation | 3 | 18.0 | 6.0 | 55.5 |
| 4 | 1 + 4 radiation groups | 1 | 69.3 | 22.9 | 14.4 |
| 5 | 1 + 4 radiation groups | 3 | 202.2 | 66.9 | 4.9 |
| 6 | 4 + dust | 1 | 73.1 | 24.2 | 13.7 |
| 7 | 1 + 3 species and an ionizing band, no chemistry | 1 | 12.1 | 4.0 | 82.6 |
| 8 | 7 + hydrogen photoionization, `RosenbrockChem` | 1 | 36.8 | 12.2 | 27.2 |
| 9 | 7 + hydrogen photoionization, `RosenbrockChem` | 3 | 95.5 | 31.6 | 10.5 |
| 10 | 7 + hydrogen photoionization, `BackwardEulerChem` | 1 | 15.0 | 5.0 | 66.6 |
| 11 | 7 + hydrogen photoionization, `BackwardEulerChem` | 3 | 29.6 | 9.8 | 33.8 |
| 12 | ideal MHD | none | 6.5 | 2.1 | 154.5 |
| 13 | 12 + grey radiation | 1 | 11.7 | 3.9 | 85.7 |
| 14 | 12 + 4 radiation groups | 3 | 207.3 | 68.6 | 4.8 |
| 15 | 1 + self-gravity, periodic | none | 3.9 | 1.3 | 254.9 |
| 16 | 1 + self-gravity, isolated (outflow faces) | none | 6.4 | 2.1 | 157.5 |

The rows with radiation (2 to 6, 13 and 14) were measured before the coupling was made cheaper (fixed-length sums for the Planck integral, an opacity evaluated once per temperature), and have not been repeated on the MI210. The same table with it, on an NVIDIA H200 and an A100 (`NVIDIA_WORKGROUPS`, CUDA.jl 6.6.0, CUDA 12.9, Julia 1.13.6, the median of five blocks), in ns per cell update:

| # | physics | radiation substeps | H200 | A100 |
|--:|:--|--:|--:|--:|
| 1 | hydrodynamics | none | 1.4 | 2.5 |
| 2 | 1 + grey radiation | 1 | 3.6 | 6.7 |
| 3 | 1 + grey radiation | 3 | 8.2 | 15.4 |
| 4 | 1 + 4 radiation groups | 1 | 15.3 | 26.4 |
| 5 | 1 + 4 radiation groups | 3 | 42.9 | 74.5 |
| 6 | 4 + dust | 1 | 25.9 | 40.7 |
| 7 | 1 + 3 species and an ionizing band, no chemistry | 1 | 4.1 | 7.2 |
| 8 | 7 + hydrogen photoionization, `RosenbrockChem` | 1 | 13.2 | 20.2 |
| 9 | 7 + hydrogen photoionization, `RosenbrockChem` | 3 | 35.6 | 56.0 |
| 10 | 7 + hydrogen photoionization, `BackwardEulerChem` | 1 | 4.9 | 9.2 |
| 11 | 7 + hydrogen photoionization, `BackwardEulerChem` | 3 | 9.9 | 19.2 |
| 12 | ideal MHD | none | 2.9 | 5.8 |
| 13 | 12 + grey radiation | 1 | 5.3 | 10.2 |
| 14 | 12 + 4 radiation groups | 3 | 44.2 | 76.8 |
| 15 | 1 + self-gravity, periodic | none | 1.7 | 2.9 |
| 16 | 1 + self-gravity, isolated (outflow faces) | none | 1.9 | 3.4 |

There a step with four groups and one substep takes about 11 times as long as hydrodynamics. The text below is about the MI210 table.

A grey radiation substep costs about 5 ns, 1.7 steps of the gas. With four groups it costs about 66 ns, most of it the implicit coupling, which solves an equation over all the groups in every cell. A burn of the hydrogen network costs about 25 ns with `RosenbrockChem` and 3 ns with `BackwardEulerChem`, which takes one step, first order in time, and in this run failed to converge in fewer than one cell in ten million (the cell keeps its last iterate, and the run counts it). Self-gravity with the default solver costs 0.9 ns in a periodic box and 3.3 ns with isolated boundaries, one FFT solve and two kicks in every step here.

What self-gravity costs on a device, from the throughput runs of `test/amdgpu/gravity_gpu.jl`: each problem runs 500 steps at the default solver tolerances on an MI210 (ROCm 10.2), with each `solver` of `SelfGravity` and with `gravity = nothing`, from the same initial state on the same grid. Each is timed as a loop of `step!`, the device synchronised at its ends only, and what gravity adds is the difference from the run without it, in ns of the device's time per cell and step. The times below come from runs during which no other process used the GPU, checked every 50 steps. The Sedov blast uses PLM and outflow boundaries, and runs with $G = 1$, isolated as its outflow box is.

| problem | solver | Mzcps | gravity adds, device ns per cell update | its share of the step | solves per step | V-cycles per solve |
|:--|:--|--:|--:|--:|--:|--:|
| Jeans wave, $k_J/k = 1/2$, $256^3$, periodic | none | 359.7 | | | | |
| | `:multigrid` | 159.6 | 3.46 | 56% | 1 | 4.2 |
| | `:fft` | 275.1 | 0.86 | 24% | 1 | |
| | `:auto` | 273.1 | 0.88 | 24% | 1 | |
| Quokka's spherical collapse, $128^3$, isolated | none | 331.6 | | | | |
| | `:multigrid` | 169.9 | 2.87 | 49% | 1 | 0.7 |
| | `:fft` | 157.5 | 3.34 | 53% | 1 | |
| | `:auto` | 233.5 | 1.27 | 30% | 0.29 | |
| Sedov blast, $256^3$, isolated | none | 428.1 | | | | |
| | `:multigrid` | 98.7 | 7.80 | 77% | 1 | 8.0 |
| | `:fft` | 162.8 | 3.81 | 62% | 1 | |
| | `:auto` | 163.0 | 3.80 | 62% | 1 | |

The multigrid's cost follows its V-cycles per solve, which a warm start keeps low where the density changes little in a step: 0.7 in the collapse, 8.0 in the blast, whose shock moves mass across cells every step. The FFT costs the same whatever the change: a quarter of the multigrid's time on the periodic wave, half on the isolated blast, whose transforms run on a grid padded to twice the size, and more than the multigrid in the collapse, where most warm-started solves need no V-cycle. There `:auto` keeps the potential in 71% of the steps and is the cheapest; in the other two problems the density changes too much in every step, and it is the FFT.

The multigrid takes more V-cycles per solve at the default Courant number of 0.9 than at the 0.4 that was the default before: the density changes more in a longer step, and the warm start has more to correct. `test/amdgpu/gravity_gpu.jl --courant` runs both over the same simulated time, 500 steps at 0.9. The blast takes 8.0 V-cycles per solve at 0.9 and 7.7 device ns of gravity per cell update, against 6.5 and 6.5 ns at 0.4; the Jeans wave takes 4.2 and 3.4 ns, against 3.8 and 3.2 ns. Over the same simulated time the whole run spends about half as long on gravity at 0.9, 53% and 48% of the time at 0.4, because it takes 2.25 times fewer steps. The collapse sets its own Courant number, 0.25.

On AthenaK's linear wave with AthenaK's scheme (PLM with the van Leer limiter, LLF, SSP-RK2, a Courant number of 0.3), an AMD MI210 runs at 475 million cell updates per second on AthenaK's GPU grid, $512\times256\times256$, against AthenaK's 405 million on an MI250, and its MHD wave (LLFMHD, constrained transport) at 217 million, against AthenaK's 190 million ([Speed against AthenaK](#speed-against-athenak) has the table and the differences). A GPU runs the step differently from a CPU, in three ways that leave the arithmetic of each cell alone (MHD takes the first two on the CPU as well): the Riemann kernel reconstructs the interface states, and flattens them with `flattening = true`, as it reads them (`FaceStates`) instead of a reconstruction pass and a flattening pass writing them to memory; one kernel takes the flux divergence of all three directions and the Runge-Kutta stage, as Quokka's `PredictStep` does; and the workgroups are boxes along all three directions (`MI250X_WORKGROUPS`, named after the GPU they were first measured on; on the MI210 they make a step of the $256^3$ Sedov blast with PLM 1.33 times faster than KernelAbstractions' own choice, 2.31 device ns per cell update against 3.08). [`notes/amdgpu-performance.md`](https://github.com/chongchonghe/Honghu.jl/blob/main/notes/amdgpu-performance.md) records what each change bought when it was made, on another GPU, and where the time went.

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

The test [Supernova remnants in a uniform medium](tests-particles.md#supernova-remnants-in-a-uniform-medium) at $n_{\rm H} = 1$ cm$^{-3}$ was run on an AMD MI210 (ROCm 10.2) by Honghu (AMDGPU.jl 2.13.1, Julia 1.13.5) and by Quokka (commit `ee7e2ed80`, HIP), on 2026-12-28. The problem is one supernova of $10^{51}$ erg with the composite scheme ([`SNThermalOrThermalMomentum`](reference/particles.qmd#SNThermalOrThermalMomentum)), in a periodic box of 256 pc, cooled by the resampled table, with the table's temperature. Both codes run hydrodynamics with PPM, shock flattening, HLLC and SSP-RK2 at their default Courant numbers, 0.9 in Honghu and 0.3 in Quokka: Honghu's bounds the sum of the signal speeds over the three directions and Quokka's takes one, $|\mathbf v| + c$, so in gas at rest the two steps are the same ([Time integration](hydrodynamics.md#time-integration)). Quokka runs the problem as `SNRemnant`, which is its `testSN.cpp` without the magnetic field, the passive scalar, the second star and the boosted second run, with Honghu's star and ambient state (`test/amdgpu/quokka_SNRemnant/`). Each code reduces the radial momentum about the star on the device after every step of the run to $5\,t_{\rm sf}$.

| Run | Code | steps | wall time (s) | Mzcps | $p_{r,\max}/P_{\rm snr}$ |
|:--|:--|--:|--:|--:|--:|
| $64^3$ (4 pc) to $5\,t_{\rm sf}$ | Quokka | 70 | 0.53 | 34.9 | 0.874 |
| | Honghu | 48 | 0.11 | 111.4 | 0.899 |
| $64^3$, 200 steps | Quokka | | | 38.9 | |
| | Honghu | | | 125.6 | |
| $128^3$, 200 steps | Quokka | | | 81.6 | |
| | Honghu | | | 235.0 | |
| $256^3$, 200 steps | Quokka | | | 88.3 | |
| | Honghu | | | 269.3 | |

A Honghu step costs about a third of a Quokka step at every size: 3.2 times as many cell updates per second at $64^3$, 2.9 at $128^3$ and 3.0 at $256^3$. Neither code fills the GPU at $64^3$. Honghu reaches $5\,t_{\rm sf}$ in 0.11 s against Quokka's 0.53 s, from the cheaper step and from fewer steps: Quokka's grow by at most 1.1 per step from its first. The largest radial momenta differ by 2.9%; at a Courant number of 0.3 Honghu takes 143 steps and its momentum is 0.884, 1.1% from Quokka's. Honghu's deposit departs from Quokka's to conserve mass, momentum and energy exactly ([Particles §4.4](particles.md#the-composite-scheme)), Quokka adds artificial viscosity (coefficient 0.1, as `testSN.cpp` sets it) and reconstructs the internal energy, and its star explodes at the end of its first step, at $10^{10}$ s (0.14% of the run), where Honghu's explodes in the setup.

Each wall time is measured from the explosion to the end, with the device synchronised, and each number is the mean of two runs, which agree to 2%. The throughput rows time 200 steps. Honghu times them after two warm-up steps. Quokka's time is the difference of the wall times of `evolve()` over 220 and over 20 steps, which removes its setup; its grid is one box at $64^3$ and boxes of $128^3$ above (`amr.max_grid_size = 128`). At $256^3$ one box gives 88.1 Mzcps; boxes of $64^3$ slow the $128^3$ grid to 71.3. Quokka's step limit lets the step grow by at most a factor of 1.1 per step. Its run therefore starts at `initial_dt = 1e10` s: from `initial_dt = 1e9` s it takes 93 steps and 0.67 s, and from $10^3$ s 238 steps and 1.60 s, to a $p_{r,\max}$ within 0.1%. Quokka's `SNRemnant` also reduces the radial momentum after every step of its throughput runs, where Honghu's does not.

To run Honghu's side, on a GPU node set up as in [On a GPU](#on-a-gpu); `test/amdgpu/quokka_SNRemnant/README.md` builds and runs Quokka's:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/sn_remnant_quokka.jl            # 200 steps at 64^3, 128^3, 256^3
```

## A test run on a CPU and GPU node

The test suite, the default checks of the `test/amdgpu/` scripts on the GPU, and two CPU benchmarks (`test/benchmarks_athenak.jl` and `test/benchmarks_parallel.jl`), run on 2026-12-28. The GPU scripts ran at commit `a894768` of [pull request 107](https://github.com/chongchonghe/Honghu.jl/pull/107), whose later commits change only `DualEnergy`, and the suite and the benchmarks at its last, `a02eb02`. The node has two AMD EPYC 7413 CPUs (Zen 3, 24 cores each) and one AMD Instinct MI210 (gfx90a, 64 GB), with ROCm 10.2, AMDGPU.jl 2.13.1 and Julia 1.13.5. This is the record of one run on one machine, which no figure target makes; `test/ci-gpu.sh` runs the GPU scripts. Everything that ran passed:

| Run | Result |
|:---|:---|
| Test suite, Julia 1.10 | 31848 of 31848 tests pass |
| Test suite, Julia 1.13 | 31852 of 31852 tests pass |
| Test suite, Julia 1.13, bounds checking on | 31727 of 31727 tests pass (without `test_performance.jl`) |
| `test/amdgpu/` on the GPU, against `CPUThreads` | 15 of 15 scripts pass |

This record does not cover:

- `sn_gravity_gpu.jl --terminal`, the check of a supernova remnant's terminal momentum at $64^3$, which `test/ci-gpu.sh` does not run either;
- the scripts of `test/amdgpu/` on the CPU (KernelAbstractions' CPU backend against `CPUThreads`);
- an NVIDIA GPU;
- `test/benchmarks.jl`, the cost of a step on one thread.

The GPU scripts make 54 comparisons with the CPU, most of them over 500 steps and the sinks and the outflow particles over 100. In 29 the two states are identical to the bit. The others have a multigrid or an FFT solve, particles, turbulence driving, the entropy of `DualEnergy`, or a cooling law that calls the device's own `log1p` or `^`. They agree to round-off, within a tolerance of $10^{-10}$. The difference is the largest over each variable's scale:

| Script | Comparisons | Identical | Largest difference |
|:---|---:|---:|---:|
| `sedov` | 1 | 1 | 0 |
| `linear_wave` | 2 | 1 | $1.9\times10^{-16}$ |
| `linear_wave_mhd` | 4 | 3 | $1.9\times10^{-16}$ |
| `boris` | 3 | 3 | 0 |
| `flattening` | 4 | 4 | 0 |
| `scalars_bcs` | 2 | 2 | 0 |
| `tabulated_eos` | 4 | 4 | 0 |
| `cooling` | 4 | 2 | $1.3\times10^{-12}$ |
| `gravity` | 10 | 3 | $3.1\times10^{-12}$ |
| `particles` | 2 | 0 | $2.4\times10^{-13}$ |
| `sinks` | 2 | 0 | $5.6\times10^{-12}$ |
| `sn_gravity` | 1 | 0 | $3.1\times10^{-14}$ |
| `dual_energy` | 4 | 0 | $1.8\times10^{-13}$ |
| `turbulence` | 3 | 0 | $5.3\times10^{-13}$ |
| `diagnostics` | 8 | 6 | $2.1\times10^{-14}$ |

The throughput of the MI210, each the mean over 500 steps after two warm-up steps, with SSP-RK2 throughout:

| Case | Grid | Mzcps |
|:---|:---|---:|
| Linear wave, PLM, LLF | $512\times256\times256$ | 472.6 |
| ... with `DualEnergy` | $512\times256\times256$ | 413.7 |
| Linear wave, MHD, PLM, LLFMHD | $512\times256\times256$ | 218.0 |
| ... with `DualEnergy` | $512\times256\times256$ | 199.3 |
| Sedov blast, PLM, HLLC | $256^3$ | 431.0 |
| ... with self-gravity (isolated) | $256^3$ | 163.0 |
| Blast in CGS units, tabulated equation of state, PLM, HLLC | $256^3$ | 425.0 |
| Sedov blast, PPM, HLLC, shock flattening | $256^3$ | 313.7 |
| Blast, PPM, HLLC, two mass scalars | $256^3$ | 210.3 |
| Low-beta MHD blast, PPM, HLLD | $256^3$ | 170.3 |
| ... with the adaptive Boris correction | $256^3$ | 153.0 |
| Cooling supernova remnant, PPM, HLLC | $256^3$ | 311.7 |
| Supernova remnant with cooling, self-gravity, a star and shock flattening | $256^3$ | 202.3 |
| Jeans wave with self-gravity (periodic), PPM, HLLC | $256^3$ | 273.1 |
| Driven turbulence at Mach 0.2, PPM, HLLC | $256^3$ | 274.7 |
| Spherical collapse with $10^5$ particles, PPM, HLLC | $128^3$ | 229.4 |
| Collapse with 1000 sinks, PLM, HLLC | $128^3$ | 148.9 |

Self-gravity is solved by the default, `solver = :auto`.

The CPU benchmarks ran on one socket, pinned to its 24 cores, while a GPU script used cores of the other socket. The linear wave is `test/benchmarks_athenak.jl` at $128^3$, the best of three runs of 10 steps; the Sedov blast is `test/benchmarks_parallel.jl` at $128^3$, the best of seven steps:

| Threads | Linear wave, hydro, PLM, LLF (Mzcps) | Linear wave, MHD, PLM, LLFMHD (Mzcps) | Sedov blast, PPM, HLLC (Mzcps) |
|---:|---:|---:|---:|
| 1 | 7.8 | 3.3 | 2.1 |
| 8 | 27.0 | 5.3 | 14.0 |
| 24 | 26.5 | 5.2 | 20.4 |

The linear wave speeds up 3.5 times (hydrodynamics) and 1.6 times (MHD) on 8 threads and gains nothing beyond, while the Sedov blast, which does more arithmetic per cell (PPM and HLLC against PLM and LLF), still gains at 24. That is the pattern of a step limited by the socket's memory bandwidth, but the step was not profiled to confirm it.

MHD has since taken the fused right-hand side of the GPU on the CPU too, which sends fewer numbers through memory. Measured on 2026-12-30 on the same node, pinned to 24 cores of one socket, with Julia 1.13.4, the MHD wave runs at 3.4, 14.1 and 15.9 Mzcps on 1, 8 and 24 threads, and the code before the change at 3.5, 8.6 and 9.2 (each the mean of two runs). Few threads pay for computing each interface state twice, most with PPM, the default. A $128^3$ blast with HLLD on the same socket, in Mzcps before and after the change, each the median of 2 to 6 runs that alternate between the two versions on an otherwise idle node (other programs that use the memory slow the old version more):

| Threads | PLM, before | PLM, after | PPM, before | PPM, after |
|---:|---:|---:|---:|---:|
| 1 | 1.28 | 1.26 | 0.96 | 0.85 |
| 4 | 4.26 | 4.56 | 3.47 | 3.12 |
| 8 | 6.11 | 7.23 | 5.35 | 5.33 |
| 16 | 7.88 | 10.71 | 6.27 | 7.77 |
| 24 | 8.33 | 9.99 | 7.37 | 9.39 |

One run of the blast; start it with `taskset -c <cores> julia --project=. -t 16`:

```julia
using Honghu
sim = Simulation(; n=(128, 128, 128), xlo=(-1.0, -1.0, -1.0), xhi=(1.0, 1.0, 1.0),
                 eos=IdealGas(; gamma=5 / 3, cv=1.0), boundaries=Boundaries(Periodic()),
                 mhd=true, cfl=0.3, reconstruction=PPM())      # or PLM()
set_initial_conditions!(sim) do x, y, z
    (rho=1.0, p=x^2 + y^2 + z^2 < 0.01 ? 10.0 : 0.1, bx=cospi(1 / 6), by=sinpi(1 / 6), bz=0.0)
end
foreach(_ -> step!(sim), 1:2)
nsteps = 8                                                     # on 16 and 24 threads; 4 on 4 and 8, 2 on one
t = @elapsed foreach(_ -> step!(sim), 1:nsteps)
println(nsteps * 128^3 / t / 1e6, " Mzcps")
```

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
