# A hydrodynamic step on an AMD MI250X: what each change bought

The record of bringing Honghu's hydrodynamics to one GCD of an AMD MI250X (Setonix,
Pawsey), from the sweep alone on the device to a whole step at 420 Mcell-updates/s.
The goal was AthenaK's 405 Mcell-updates/s for hydrodynamics on an "AMD MI250"
(Stone et al. 2024, arXiv:2409.16053, Table 1: a linear wave on a 512x256x256 grid in
128^3 MeshBlocks, taken to be one GCD, which the paper does not state, nor the scheme and
precision of that row). `docs/performance.md` has the result; this note has the path, so that the next device (or the next
regression) starts from what is known.

## The problem and the machine

The 3D Sedov blast of `Honghu.Problems.sedov_blast(n = 256, reconstruction = PLM())`:
PLM with the MC limiter, HLLC with the Minoshima & Miyoshi low-dissipation and
carbuncle terms, SSP-RK2, CFL 0.4, outflow boundaries, `Float64`. A step is the
whole step of `step!`, with its time step (a reduction over the grid) and its floor
count. Throughput is interior cells times steps over wall time, after two warm-up
steps, timed over 20 steps with the device synchronised at both ends:

```bash
source env.sh     # ROCm, below
julia --project=test/amdgpu -t 8 test/amdgpu/sedov_gpu.jl 256 20 PLM
```

One GCD of an MI250X (gfx90a, 64 GB HBM2e, 1.6 TB/s peak), ROCm 7.0.1 from the
system (`/opt/rocm-7.0.1`), Julia 1.13.4, AMDGPU.jl 2.13.1, KernelAbstractions 0.10.9.

## The changes, in order

Each row is the state after the change; every state gives the CPU's bits (a 64^3
blast, five steps, `a.U == b.U`).

| # | Change                                                                                                                                           | ms per step | Mcell-updates/s |  gain |
|--:|:-------------------------------------------------------------------------------------------------------------------------------------------------|------------:|----------------:|------:|
| 1 | The whole step on the device: ghosts, floors, `cons2prim`, time step and stage copy made cell kernels (`launch!`, `launch_reduce`), `on_backend` |         355 |              47 |       |
| 2 | Reconstruction and divergence load every row before storing any                                                                                  |         124 |             135 | 2.86x |
| 3 | A launch no longer waits for the device                                                                                                          |        68.4 |             245 | 1.81x |
| 4 | The Riemann kernel reconstructs as it reads (`FaceStates`); no `qL`/`qR` pass                                                                    |        60.2 |             279 | 1.14x |
| 5 | Workgroups of `(32, 2, 4)` cells instead of KernelAbstractions' rows along `i`                                                                   |        50.7 |             331 | 1.19x |
| 6 | One update for all three directions and the stage (Quokka's `PredictStep`)                                                                       |        46.2 |             363 | 1.10x |
| 7 | Floors and `cons2prim` in one kernel; the time step from `U` directly                                                                            |        43.1 |             389 | 1.07x |
| 8 | A workgroup per sweep direction for the Riemann kernel (`MI250X_WORKGROUPS`)                                                                     |        40.0 |             420 | 1.08x |

Changes 2 and 3 are 87% of the time saved (231 and 56 of the 315 ms); both are the
host and the memory system getting out of the kernels' way, not faster arithmetic.

**2. Load before store.** The reconstruction and divergence kernels were loops over
the five variables that loaded a row and stored it, then loaded the next. The device
compiler cannot tell that `qL` is not `q`, so it kept every store before the next
load, and each thread made five round trips to memory one after another: the PLM
reconstruction along `z` took 36 ms, the Riemann solve after it 4.5. Written as
"load every row into registers, compute, store" the reconstruction took 2.3 to 3.2
ms. This is the rule `launch!`'s docstring already set for AVX-512. On the CPU the
tuple form of the reconstruction vectorised four times worse than the loop, so the
CPU keeps its loops (the device no longer runs them, see 4), and the divergence,
which was as fast either way, keeps the tuple form.

**3. No wait per launch.** `launch!` called `KernelAbstractions.synchronize` after
every kernel. Kernels on one stream run in order anyway, and AMDGPU's wait polls and
returns late: a step's 35 launches spent as long waiting as computing (a kernel
trace showed 68 ms of kernels in a 130 ms step, and steps from 150 to 240 ms with
"lock conflicts"). Now a launch on a device returns at once; the host waits only to
read a reduction or copy to the host, and those wait by themselves.

**4. Reconstruction inside the Riemann kernel.** `FaceStates{:L}` and `{:R}` answer
`qL[n, i, j, k]` by computing the edge of the neighbouring cell, with `_edges`, the
arithmetic of `_reconstruct_cell!` for one row. Each edge is computed twice (once
per face it bounds) and twenty numbers per cell per direction are not written and
read back. Bit-identical, because the expressions are the same.

**5, 8. Workgroup boxes.** KernelAbstractions takes a row of 256 cells along `i`, so
a stencil's neighbours along `j` and `k` were fetched by workgroups a plane apart,
out of the 8 MB L2. A scan of shapes (256^3, whole step):

| workgroup                | ms per step |
|:-------------------------|------------:|
| KA's own (256 along `i`) |        60.2 |
| (64, 4, 1)               |        55.1 |
| (64, 2, 2)               |        54.0 |
| (32, 4, 2)               |        51.1 |
| (32, 2, 4)               |        50.7 |
| (16, 4, 4)               |        52.7 |

With a static workgroup AMDGPU.jl also tells the compiler the launch bound
(`maxthreads`), and the Riemann kernel went from 64 registers plus 40 spilled to
accumulation registers to 104 registers and no spill. The Riemann kernel alone, per
direction (ms per call):

| workgroup  |    x |    y |    z |
|:-----------|-----:|-----:|-----:|
| (32, 2, 4) | 3.46 | 4.87 | 4.70 |
| (64, 4, 1) | 3.38 | 5.29 | 6.82 |
| (16, 8, 2) | 3.70 | 3.99 | 5.58 |
| (16, 2, 8) | 3.70 | 4.99 | 3.97 |

so each sweep gets a box longer along its own direction, where the reconstruction
stencil lies: `MI250X_WORKGROUPS`.

**6. One update.** Three sweeps wrote `dU`, read it back and wrote it again, and the
last formed the stage: fifty numbers per cell per stage. On a device the fluxes of the
three directions now go to three arrays (`flux`, and `qL` and `qR`, which 4 freed),
and one kernel takes all three divergences in the order the sweeps did and the stage:
thirty numbers.

**7. Two fusions.** The right-hand side floored `U` and then converted it, reading it
twice; `_floor_cons2prim!` does both from one read. `timestep` converted the whole
array to primitives and then reduced over them; `_hydro_timestep_cons` converts each
cell in registers. Both on the CPU too, where `timestep(sim)` became twice as fast.

## Where the 40 ms go now

A kernel trace of the final state (`rocprofv3 --kernel-trace`, per step, two stages):

| kernel                                               | ms per step | calls |
|:-----------------------------------------------------|------------:|------:|
| update: divergence of three directions and the stage |        10.1 |     2 |
| Riemann, z                                           |         8.1 |     2 |
| Riemann, y                                           |         8.0 |     2 |
| Riemann, x                                           |         6.8 |     2 |
| floors with `cons2prim`, and floors                  |         3.8 |     3 |
| copies (the stage's `U0`, results to the host)       |         1.1 |     5 |
| time step                                            |         0.8 |     1 |
| reductions                                           |         0.5 |     8 |
| ghost cells                                          |         0.7 |    12 |
| **all kernels**                                      |    **39.8** |       |

against 40.0 ms of wall time: the host costs nothing now. The update moves 30
numbers per cell in 5 ms, about 0.8 TB/s; the Riemann kernels are bound by latency at
the occupancy their 104 registers allow (four waves per SIMD).

Not tried: 32-bit indices (every index is 64-bit, two registers and several
instructions per address on gfx90a); the floor count as 32-bit integers or atomics
instead of a buffer; fusing the Riemann solve into the update (each face solved twice).

## Other grids and reconstructions

|           | ms per step | Mcell-updates/s |
|:----------|------------:|----------------:|
| 128^3 PLM |         5.4 |             390 |
| 256^3 PLM |        40.0 |             420 |
| 256^3 PPM |        46.5 |             361 |
| 256^3 PCM |        32.5 |             516 |

384^3 and 512^3 ran out of *host* memory: a one-GCD job gets an eighth of a node, and
the CPU simulation that `on_backend` copies from holds its whole workspace.

## AthenaK's own problem: the linear wave

After merging `Problems.linear_wave` (AthenaK's Table 1 problem) the same device ran it
with no change to the code, with AthenaK's scheme: PLM of the primitives with the van
Leer limiter, LLF, SSP-RK2, Courant number 0.3, periodic boundaries.

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/linear_wave_gpu.jl 50 128,128,128 256,256,256 512,256,256
```

| Grid        | ms/step | Mzcps (two runs) |
|-------------|--------:|-----------------:|
| 128^3       |     5.1 |     412.2, 411.1 |
| 256^3       |    37.1 |     452.7, 452.6 |
| 512x256x256 |    72.7 |     461.4, 461.6 |

A 64x32x32 wave is the CPU's to the bit after five steps. 512x256x256 (AthenaK's GPU
grid, here one uniform block with ghost cells only at the domain boundary; theirs
128^3 MeshBlocks, each with ghost cells filled from its neighbours every stage) beats AthenaK's 405 by 14% per GCD (an MI250X
GCD has 110 compute units, an MI250 GCD 104, 6% more). Its 33.5 M cells
fit the host memory of a one-GCD job where 384^3 (56.6 M) did not. The wave is faster
than the 256^3 Sedov blast (420) because its scheme is cheaper (LLF and van Leer
against HLLC and MC); nothing was tuned for it.

## The CPU path

The device work changed shared kernels, so the CPU was measured before and after on
the same node (96^3, one thread, ms): reconstruction 5.3 / 5.3, Riemann 42.5 / 42.5,
divergence 2.7 / 2.4, `timestep(sim)` 4.5 / 2.4, floors 2.5 / 2.9, a whole step 339 /
338, its allocation 91 / 21 KB. An intermediate state ran the reconstruction as
tuples on the CPU too, and a step was 30-37% slower; that is why the CPU kept its loops.

## Setting up ROCm on Setonix

AMDGPU.jl downloads its own ROCm by default, and has no bundle for gfx90a; it must be
told to use the system's once per environment, which writes `LocalPreferences.toml`
next to `test/amdgpu/Project.toml` (not committed: it is a property of the machine):

```bash
source /opt/cray/pe/cpe/25.03/restore_lmod_system_defaults.sh
module load cpe/25.03 pawseyenv/2025.08 craype-accel-amd-gfx90a rocm/6.4.1
julia --project=test/amdgpu -e 'using AMDGPU; AMDGPU.set_rocm_version!(local_rocm=true)'
```

(after Quokka's `scripts/hpc_profiles/setonix-gpu.profile`). AMDGPU.jl then found
`/opt/rocm-7.0.1`, the system default, whatever the module. A GPU job may not ask for
CPUs (`-c`): each GCD comes with eight cores. Scripts a job runs must sit on a shared
file system, not `/tmp`.
