# Performance

The speed of Honghu against Athena++ and AthenaK, the cost of one step per cell and per kernel, its scaling with threads, and its memory. [Shared-memory parallelism: what the measurements say](parallel-findings.md) records how these numbers were reached.

## Speed against Athena++

Athena++ ([Stone et al. 2020](https://scixplorer.org/abs/2020ApJS..249....4S/abstract)) is a production MHD code in C++, tuned for Intel CPUs and compilers. On one core of an AMD Threadripper PRO 7975WX (Zen 4), Honghu runs Athena++'s own MHD blast at 91% of Athena++'s speed. The problem is `inputs/mhd/athinput.blast` (PLM, HLLD, CFL 0.3, periodic) at $128^3$ as one block, 40 steps, no output:

| Code | Build | Mcell-updates/s |
|:---|:---|---:|
| Athena++ | Intel icpx, `-O3 -ipo -qopenmp-simd -march=native -fp-model=precise` | 2.91 |
| Honghu | Julia 1.13 | 2.64 |

Honghu does no reassociation and no approximate division, so Athena++ is built with IEEE-precise floating point too: both codes then do the arithmetic the source says. The schemes are close but not the same: Athena++'s VL2 predictor is a first-order half step, cheaper than the first of Honghu's two PLM stages of SSP-RK2, Honghu's HLLD carries the Minoshima & Miyoshi (2021) low-Mach and carbuncle terms, and its constrained transport is Q26 with LD04 averaging instead of Gardiner & Stone's. The builds and the flags tried are in [`notes/performance-findings.md`](https://github.com/chongchonghe/Honghu.jl/blob/main/notes/performance-findings.md). Honghu's side of the table:

```bash
julia --project=. -t 1 notes/performance-experiments/athena_blast.jl 128 40
```

## Speed against AthenaK

AthenaK ([Stone et al. 2024](https://scixplorer.org/abs/2024arXiv240916053S/abstract)) is the Kokkos version of Athena++, for CPUs and GPUs. Its Table 1 gives the speed of its hydrodynamic and MHD solvers in million cell updates per second (Mzcps) on the [3D linear-wave test](tests-hydrodynamics.md#linear-sound-wave-in-3d), on CPUs as one $128^3$ block with all the cores of the CPU, and on GPUs as a $512\times256\times256$ grid tiled with $128^3$ blocks. Honghu has the same problem built in, `Honghu.Problems.linear_wave`, with AthenaK's setup: the box $[0, 3]\times[0, 1.5]^2$ (AthenaK's input file, with the mesh and the block set to $128^3$ cells), the left fast wave (MHD) or left sound wave (hydrodynamics) of amplitude $10^{-3}$. The paper does not state these settings; they are those of AthenaK's input files `inputs/tests/linear_wave_{hydro,mhd}.athinput` (commit c5a0d7f), which also set `wave_flag = 0`, $\rho = 1$, $p = 0.6$ and $\mathbf b = (1, 1.4142136, 0.5)$ in the frame of the wave.

Both codes run the scheme of AthenaK's input files: PLM of the primitive variables with the van Leer limiter, the LLF (Rusanov) Riemann solver, and SSP-RK2 (Heun's method, AthenaK's `rk2`), at a Courant number of 0.3; for MHD, constrained transport of the face-centred field. This is the same setup as the AthenaK paper's, or almost: the points where Honghu differs are listed below the table. Honghu on an Apple M5 Max (6 performance and 12 efficiency cores, 128 GB), Julia 1.13.4, measured 2026-12-08, and on one GCD of an AMD MI250X (Setonix, Pawsey; ROCm 7.0.1, AMDGPU.jl 2.13, Julia 1.13.4), measured 2026-12-08, beside AthenaK's published numbers for the same devices or their nearest:

| Code | Device | Cores used | Grid | Hydro (Mzcps) | MHD (Mzcps) |
|:---|:---|:---|:---|---:|---:|
| AthenaK | Apple M1 Pro | 8 | $128^3$ | 34 | 11 |
| AthenaK | Intel Xeon Gold 6326 | 32 | $128^3$ | 63 | 33 |
| Honghu | Apple M5 Max | 1 | $128^3$ | 13.3 | 5.4 |
| Honghu | Apple M5 Max | 4 | $128^3$ | 34.4 | 14.5 |
| AthenaK | AMD MI250 | | $512\times256\times256$ | 405 | 190 |
| Honghu | AMD MI250X, one GCD | | $128^3$ | 412 | |
| Honghu | AMD MI250X, one GCD | | $256^3$ | 453 | |
| Honghu | AMD MI250X, one GCD | | $512\times256\times256$ | 461 | |

The CPUs differ, so the table compares codes only as far as that allows: AthenaK's numbers use all the cores of each CPU (8 on the M1 Pro, 32 on the Xeon), Honghu's 1 and 4 cores of an M5 Max, a CPU four generations newer than the M1 Pro. Each CPU number is the mean over 10 steps after two warm-up steps, the best of three runs; each GPU number the mean over 50 steps after two warm-up steps, the same to 0.3% in two runs; AthenaK's is the mean over a whole run. On the GPU, Honghu runs the grid as one block, AthenaK as $128^3$ blocks; AthenaK's paper calls its device "AMD MI250" and does not say whether it is one GCD or the whole card of two (an MI250X GCD has 110 compute units, an MI250 GCD 104). Honghu's MHD does not run on a GPU.

The setups differ in these points:

- MHD: Honghu's constrained transport is Quokka's, the Q26 EMF with LD04 averaging; AthenaK's is Gardiner & Stone's upwind CT. AthenaK's MHD LLF is the same Rusanov flux as Honghu's `LLFMHD`.
- The step: every row runs at a Courant number of 0.3. Honghu's is a sum over directions, $\Delta t = C/\sum_d(s_d/\Delta x_d)$, AthenaK's a minimum, so Honghu's step is the smaller; the benchmark times steps, and the cost of a cell update does not depend on the step size.
- RK2: AthenaK's `rk2` is Heun's method, SSP-RK2, as Honghu's `SSPRK2()`.

To measure the CPU rows on your machine, and the GPU rows on an AMD GPU ([On a GPU](#on-a-gpu) has the setup):

```bash
julia --project=. test/benchmarks_athenak.jl                    # 1 and 4 threads
julia --project=. test/benchmarks_athenak.jl --threads=1,8      # chosen thread counts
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


[Shared-memory parallelism](parallel-findings.md) records the full measurements.

## On a GPU

`Honghu.on_backend` copies a simulation built on the CPU to a GPU, where every pass of the hydrodynamic step runs as a cell kernel: ghost cells, floors, conversion, the Riemann solves, the stage update and the time step, with nothing copied to the host but the time step and the floor count. The kernels are the CPU's, and the state after a step is the CPU's to the bit. The device covers the hydrodynamics alone (PCM, PLM or PPM; HLLC or LLF; periodic, outflow or reflecting boundaries) and refuses a simulation with anything else.

The 3D Sedov blast of `Honghu.Problems.sedov_blast` with HLLC and SSP-RK2, on one GCD of an AMD MI250X (Setonix, Pawsey; ROCm 7.0.1, AMDGPU.jl 2.13, Julia 1.13), 20 steps after two warm-up steps, each with its time step, measured 2026-12-07:

| Grid | Reconstruction | per step | Mcell-updates/s |
|:---|:---|---:|---:|
| $128^3$ | PLM | 5.4 ms | 390 |
| $256^3$ | PCM | 32.5 ms | 516 |
| $256^3$ | PLM | 40.0 ms | 420 |
| $256^3$ | PPM | 46.5 ms | 361 |

On AthenaK's linear wave with AthenaK's scheme (PLM with the van Leer limiter, LLF, SSP-RK2), the same device runs at 412 million cell updates per second at $128^3$ and 461 million at $512\times256\times256$, AthenaK's GPU grid, against AthenaK's 405 million on an "AMD MI250" ([Speed against AthenaK](#speed-against-athenak) has the table and the differences). Its scheme is cheaper than the Sedov blast's above: LLF instead of HLLC, and the van Leer limiter instead of the monotonized-central limiter of Honghu's default `PLM()`. A GPU runs the step differently from a CPU, in three ways that leave the arithmetic of each cell alone: the Riemann kernel reconstructs the interface states as it reads them (`FaceStates`) instead of a reconstruction pass writing them to memory; one kernel takes the flux divergence of all three directions and the Runge-Kutta stage, as Quokka's `PredictStep` does, instead of one pass per direction; and the workgroups are boxes along all three directions, a longer one along the sweep direction for each Riemann kernel (`MI250X_WORKGROUPS`), instead of rows along `i`. Most of the speed came from two changes that are not about arithmetic at all: kernels that load every value they need before they store any, and launches that do not wait for the device. Together they took a step from 355 ms to 68 ms. [`notes/amdgpu-performance.md`](https://github.com/chongchonghe/Honghu.jl/blob/main/notes/amdgpu-performance.md) records what each change bought and where the time goes now.

```julia
using Honghu, AMDGPU, KernelAbstractions
sim, _ = Honghu.Problems.sedov_blast(n = 256, reconstruction = PLM())
gpu = Honghu.on_backend(sim, Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...))
step!(gpu)                                            # warm-up: compiles the kernels
AMDGPU.synchronize()
t = @elapsed (for _ in 1:20; step!(gpu); end; AMDGPU.synchronize())
println(256^3 * 20 / t / 1e6, " Mcell-updates/s")
```

`test/amdgpu/sedov_gpu.jl` checks the device against the CPU and measures it; `test/amdgpu/README.md` says how to set up ROCm for AMDGPU.jl.

## Memory

Buffers scale as roughly `72 * ncells * 8` bytes when grey radiation is enabled and `35 * ncells * 8` without, where `ncells` includes ghost cells. A $128^3$ radiation-hydrodynamics run uses about 1.4 GB; pure hydrodynamics at $128^3$ uses about 0.7 GB. Every radiation buffer has `4 * ngroups` components per cell, so the radiation half of that footprint scales linearly with the number of frequency groups.
