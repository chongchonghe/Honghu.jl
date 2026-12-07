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

AthenaK ([Stone et al. 2024](https://scixplorer.org/abs/2024arXiv240916053S/abstract)) is the Kokkos version of Athena++, for CPUs and GPUs. Its Table 1 gives the speed of its hydrodynamic and MHD solvers in million cell updates per second (Mzcps) on the [3D linear-wave test](tests-hydrodynamics.md#linear-sound-wave-in-3d), on CPUs as one $128^3$ block with all the cores of the CPU. Honghu has the same problem built in, `Honghu.Problems.linear_wave`, with AthenaK's setup: the box $[0, 3]\times[0, 1.5]^2$ (AthenaK's input file, with the mesh and the block set to $128^3$ cells), the left fast wave (MHD) or left sound wave (hydrodynamics) of amplitude $10^{-3}$. The paper does not state these settings; they are those of AthenaK's input files `inputs/tests/linear_wave_{hydro,mhd}.athinput` (commit c5a0d7f), which also set `wave_flag = 0`, $\rho = 1$, $p = 0.6$ and $\mathbf b = (1, 1.4142136, 0.5)$ in the frame of the wave.

Both codes run PLM of the primitive variables with the van Leer limiter, the LLF (Rusanov) Riemann solver, and SSP-RK2 (Heun's method, AthenaK's `rk2`), at a Courant number of 0.3, as AthenaK's input files set them; for MHD, constrained transport of the face-centred field. This is the same setup as the AthenaK paper's, or almost: the points where Honghu differs are listed below the table. Both codes were measured on 2026-12-08 on each of two machines, one after the other: an Apple M5 Max laptop (6 performance and 12 efficiency cores, 128 GB, high power mode) and an Apple M2 Max Mac Studio (8 performance and 4 efficiency cores, 64 GB, Julia 1.13.4, with the background load of a desktop in use: 75 to 92% of the CPU idle). The table has them beside AthenaK's published CPU numbers:

| Code | CPU | Cores used | Hydro (Mzcps) | MHD (Mzcps) |
|:---|:---|:---|---:|---:|
| AthenaK (published) | Apple M1 Pro | 8 | 34 | 11 |
| AthenaK (published) | Intel Xeon Gold 6326 | 32 | 63 | 33 |
| AthenaK | Apple M5 Max | 1 | 3.9 | 1.8 |
| AthenaK | Apple M5 Max | 4 | 13.7 | 6.2 |
| Honghu | Apple M5 Max | 1 | 13.3 | 5.4 |
| Honghu | Apple M5 Max | 4 | 34.5 | 14.3 |
| AthenaK | Apple M2 Max | 1 | 2.5 | 1.1 |
| AthenaK | Apple M2 Max | 4 | 9.4 | 4.2 |
| AthenaK | Apple M2 Max | 8 | 15.4 | 7.1 |
| Honghu | Apple M2 Max | 1 | 9.0 | 3.8 |
| Honghu | Apple M2 Max | 4 | 27.2 | 11.5 |
| Honghu | Apple M2 Max | 8 | 34.8 | 17.0 |

On the M5 Max, Honghu is 3.4 times as fast as AthenaK on one core for hydrodynamics and 3.1 times for MHD, and 2.5 and 2.3 times on four cores; AthenaK gains more from the extra cores (a factor of 3.5 from 1 to 4 cores, against Honghu's 2.6). On the M2 Max, Honghu is 3.6 and 3.4 times as fast on one core, 2.9 and 2.7 times on four, and 2.3 and 2.4 times on eight; from 1 to 8 cores AthenaK's hydrodynamics speeds up by a factor of 6.2, Honghu's by 3.8. The published rows use all the cores of each CPU (8 on the M1 Pro, 32 on the Xeon), so they compare codes only as far as the CPUs allow. Per core, AthenaK on the M5 Max (3.9 Mzcps for hydrodynamics) is no faster than its published M1 Pro number divided by its eight cores (4.3), although the M5 is four generations newer; a build with Homebrew clang 23 (`-mcpu=native` is then `apple-m5`) and a build with the Kokkos Serial backend ran within 2% of the numbers in the table, so neither the compiler nor OpenMP explains it. The M2 Max does not explain it by the chip either: there AthenaK runs at 2.5 Mzcps on one core and 15.4 on eight, less than half of the published 34 on eight cores of the M1 Pro, although the M2's cores are a generation newer. Both codes are about 1.5 times as fast per core on the M5 Max as on the M2 Max (AthenaK 1.57, Honghu 1.47), so the two chips rank the codes alike, and the gap to the published number lies in AthenaK's build or in how the paper timed it, not in the chips. Honghu's number is the mean over 10 steps after two warm-up steps, AthenaK's the mean over a run of 100 cycles from its first; each is the best of three runs.

AthenaK is at commit c5a0d7f with Kokkos 4.7.2 (its submodule), built unmodified with Apple clang 21 and CMake in Release (`-O3 -mcpu=native`, which Apple clang 21 resolves to `apple-m4` on the M5 Max, as it does not know the M5, and to `apple-m2` on the M2 Max; floating-point contraction on, the compiler's default, so it fuses multiplies and adds where Honghu does not), with the Kokkos OpenMP backend and Homebrew's libomp 23:

```bash
cmake -S athenak -B athenak/build-omp -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_C_COMPILER=/usr/bin/clang \
  -DAthena_ENABLE_OPENMP=ON -DKokkos_ARCH_NATIVE=ON \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include" \
  -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_omp_LIBRARY=/opt/homebrew/opt/libomp/lib/libomp.dylib
cmake --build athenak/build-omp -j 8
```

Each run is AthenaK's input file without its output blocks, with the mesh and the MeshBlock set to $128^3$ on the command line, 100 cycles (`time/nlim=100`), and 1, 4 or 8 threads from `OMP_NUM_THREADS` (with `OMP_PROC_BIND=spread`, `OMP_PLACES=threads`). macOS does not bind threads to cores and cannot pin a thread to a kind of core, so the scheduler places the threads of both codes. The speed is AthenaK's own `zone-cycles/cpu_second`, which despite its name is the wall time of the cycle loop: it leaves out the setup and the initial output, and includes the final $L_1$ error computation of the linear-wave problem generator, one pass over the grid.

The setups differ in these points:

- MHD: Honghu's constrained transport is Quokka's, the Q26 EMF with LD04 averaging; AthenaK's is Gardiner & Stone's upwind CT. AthenaK's MHD LLF is the same Rusanov flux as Honghu's `LLFMHD`.
- The step: every row runs at a Courant number of 0.3. Honghu's is a sum over directions, $\Delta t = C/\sum_d(s_d/\Delta x_d)$, AthenaK's a minimum, so Honghu's step is the smaller; the benchmark times steps, and the cost of a cell update does not depend on the step size.
- RK2: AthenaK's `rk2` is Heun's method, SSP-RK2, as Honghu's `SSPRK2()`.

The GPU columns of AthenaK's table (V100, A100, MI250, H100, Grace Hopper) have no Honghu counterpart: Honghu runs only the hydrodynamic sweep on a GPU (`hydro_sweep!` with `KABackend`, `test/gpu/gpu_sweep.jl`); the ghost cells, floors, conversions, time step and the MHD sweep of a step are not ported, so it cannot time a whole step there. To measure the table on your machine, Honghu's rows and then AthenaK's (the script builds AthenaK as above if `build-omp/src/athena` is missing, and takes the thread counts and the number of cycles):

```bash
julia --project=. test/benchmarks_athenak.jl                    # 1 and 4 threads
julia --project=. test/benchmarks_athenak.jl --threads=1,8      # chosen thread counts
git clone https://github.com/IAS-Astrophysics/athenak.git ../athenak
git -C ../athenak checkout c5a0d7f9 && git -C ../athenak submodule update --init
notes/performance-experiments/athenak_linear_wave.sh ../athenak 1,4 100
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

## Memory

Buffers scale as roughly `72 * ncells * 8` bytes when grey radiation is enabled and `35 * ncells * 8` without, where `ncells` includes ghost cells. A $128^3$ radiation-hydrodynamics run uses about 1.4 GB; pure hydrodynamics at $128^3$ uses about 0.7 GB. Every radiation buffer has `4 * ngroups` components per cell, so the radiation half of that footprint scales linearly with the number of frequency groups.
