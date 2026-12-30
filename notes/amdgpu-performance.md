# A hydrodynamic step on an AMD MI250X: what each change bought

This note records bringing Honghu's hydrodynamics to one GCD of an AMD MI250X
(Setonix, Pawsey), from the sweep alone on the device to a whole step at
420 Mcell-updates/s. The target was AthenaK's 405 Mcell-updates/s for
hydrodynamics on an AMD MI250 (Stone et al. 2024, arXiv:2409.16053, Table 1):
a linear wave on a $512\times256\times256$ grid in $128^3$ MeshBlocks. That
row is taken to be one GCD; the paper states neither that, nor the scheme or
precision. `docs/performance.md` has the result; this note has the path, so
that the next device or the next regression starts from what is known.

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

Changes 2 and 3 are 87% of the time saved (231 and 56 of the 315 ms). Both cut
host and memory stalls rather than arithmetic.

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

We verify that a 64x32x32 wave running on a GPU agrees with that on CPUs bit by bit after five steps. On AthenaK's GPU grid ($512\times256\times256$), Honghu uses one uniform block with ghost cells only at the domain boundary; AthenaK uses $128^3$ MeshBlocks and fills each block's ghosts from its neighbours at every stage. Honghu's 461 Mzcps beats AthenaK's 405 by 14% (an MI250X GCD has 110 compute units, an MI250 GCD 104, 6% more). 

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

## MHD

Ideal MHD with constrained transport came to the device on 2026-12-16, with AthenaK's
MHD row as the target: 190 Mcell-updates/s on one MI250 GCD (Table 1). The MHD kernels
were already written for one cell and launched through `launch!`, so the port was
plumbing more than kernels:

- `MagneticField` and `MHDWorkspace` take the array type as a parameter, and
  `on_backend` moves them with the gas; the extension adapts a `MagneticField` to its
  device arrays, as it does `FaceStates`.
- The MHD sweep, the EMF, the induction update and `mhd_prepare!` launch on
  `sim.hw.backend` instead of `CPUThreads()`; on a device the MHD Riemann kernel reads
  the interface states of the gas and of the cell-centred field as `FaceStates`, as the
  hydrodynamic one does, so there are no arrays of the field's interface states (the CPU took the
  same form later).
- Passes that were host loops became cell kernels: the ghost faces of the field on any
  backend but `CPUThreads`, which keeps its slab copies (`_periodic_face!`, which finds
  the face the slab copies leave in one step, and `_outflow_faces!`, one work-item per
  column integrating the normal faces outward with the last face in a register), and on
  every backend `mhd_ghost_energy!`, `pressure_to_eint!` and `divergence_b`.
- The ghost-cell kernel of `fill_ghosts!` spans the array's own size across the face,
  not the grid's, for the face arrays, which have one more face along their direction.

Every state gives the CPU's bits: on the MI250X, five steps of the 64x32x32 wave with
PLM and LLFMHD, the same with PPM and HLLD, and a 32x24x16 blast with outflow
boundaries (`test/amdgpu/linear_wave_gpu.jl --mhd`), with `|div b|` at round-off on the
device (1e-12 for the wave, whose field comes from a vector potential, 2e-14 for the
blast).

The problem is AthenaK's MHD linear wave (`Problems.linear_wave(mhd = true)`, the fast
wave), PLM of the primitives with the van Leer limiter, LLFMHD, SSP-RK2, Courant number
0.3. ROCm 6.4.1 (`module load rocm/6.4.1` after `PrgEnv-cray`, `ROCM_PATH` set to it),
Julia 1.13.4, AMDGPU.jl 2.13.1, KernelAbstractions 0.10.9.

### What each step bought (256^3)

Each pair was measured in one job, on one GCD, 20-30 steps after two warm-up steps; the
absolute numbers move by 2-3% from job to job (GCD and node), so only a pair's ratio is
compared:

| change, against what it replaced                                                                                   | ms per step, before / after | gain                |
|:-------------------------------------------------------------------------------------------------------------------|----------------------------:|:--------------------|
| one update for all three directions and the stage (`_fused_mhd_rhs!`, `_divergence3_cell!`), against three sweeps each with its divergence | 83.3 / 77.9 | 1.07x |
| the cell-centred field stored by the floors-and-conversion kernel, against a pass of its own (`mhd_prepare!`)       |                 74.8 / 75.7 | 0.99x, reverted     |

Both start from the port itself, in which the MHD Riemann kernel already reconstructs as
it reads (`FaceStates`). The first pair was timed in one process with the switch
redefined; the second as two processes, one on a copy of the tree with the fusion off,
alternated twice (224.4 and 224.6 Mcell/s without it, 221.6 and 221.9 with): the floors
kernel, a reduction, ran slower with three more stores than the pass it saved costs, so
the pass stayed.

### Workgroups

`MI250X_WORKGROUPS`, measured for hydrodynamics, were kept. A scan of eleven boxes for
the MHD Riemann kernel of each direction and the EMF kernel of each edge direction
(256^3, ms per call, best of five) found nothing worth a box of its own:

| kernel       | `MI250X_WORKGROUPS` box | best box             | ms, kept / best |
|:-------------|:------------------------|:---------------------|----------------:|
| Riemann, x   | (64, 4, 1)              | (128, 2, 1)          |     4.37 / 4.26 |
| Riemann, y   | (16, 8, 2)              | (32, 8, 1)           |     5.32 / 5.19 |
| Riemann, z   | (16, 2, 8)              | (64, 1, 4)           |     7.02 / 6.68 |
| EMF, w = x   | (32, 2, 4)              | (64, 1, 4)           |     1.91 / 1.75 |
| EMF, w = y   | (32, 2, 4)              | (64, 1, 4)           |     1.91 / 1.79 |
| EMF, w = z   | (32, 2, 4)              | (32, 8, 1)           |     1.70 / 1.54 |

The best boxes would save about 1 ms of a 75 ms step (1.3%), within the job-to-job
spread, and the Riemann differences are within the run-to-run spread of one kernel
(the z kernel took 6.4 ms with the kept box in another run). Gains had levelled off.

### Where the time goes

Per stage at 256^3 (two stages a step), `AMDGPU.@elapsed`, best of five:

| pass                                         |    ms |
|:---------------------------------------------|------:|
| ghost faces of the field                     |  0.33 |
| ghost cells of the gas                       |  0.55 |
| floors with `cons2prim`                      |  2.92 |
| cell-centred field (`mhd_prepare!`)          |  1.86 |
| Riemann, x / y / z                           | 4.34 / 5.15 / 6.40 |
| update: divergence of three directions and the stage | 5.04 |
| EMF (three edge directions)                  |  5.35 |
| induction update (three face directions)     |  2.27 |
| **right-hand side with its stage**           | **34.4** |

and per step the time step (1.5 ms) and `enforce_state!` (1.8 ms). Against the
hydrodynamic Sedov step above ("Where the 40 ms go now", 11.5 ms of Riemann kernels per
stage), the MHD Riemann kernels cost 1.4 times as much (15.9 ms: the transverse field
reconstructed too, the faces solved two rows into the ghosts across each direction, and
the face velocity and the bounding speeds stored), and constrained transport (EMF and
induction, 7.6 ms) adds half as much again. Not tried: storing the EMF corner states in the Riemann kernel
(it reads and writes the face arrays of two directions), fusing the induction update
into the EMF kernel (each face reads four edges, so every EMF would be computed twice).

### Result

`test/amdgpu/linear_wave_gpu.jl --mhd 50 128,128,128 256,256,256 512,256,256`, twice:

| Grid        | ms/step | Mzcps (two runs) |
|-------------|--------:|-----------------:|
| 128^3       |    10.5 |     200.2, 199.8 |
| 256^3       |    76.4 |     219.7, 219.6 |
| 512x256x256 |   152.0 |     220.4, 221.1 |

At 512x256x256, one GCD of an MI250X runs AthenaK's MHD wave at 220 Mzcps against
AthenaK's 190 on an MI250 GCD, 16% faster; hydrodynamics on the same problem is 461 against 405.
The CPU simulation `on_backend` copies from held 512x256x256 MHD in the host memory of
a one-GCD job, with its 62 rows per cell against hydrodynamics' 35.

## Shock flattening

`Simulation(flattening = true)` on the device (PR #57). The coefficients are two cell kernels
per stage, `_flat_dir_cell!` (the coefficient along each direction, into `chid`) and
`_flat_min_cell!` (the smallest over a cell and its neighbours, into `chi`). The Riemann
kernel reads `chi` and flattens each edge as `FaceStates` computes it (`_flat_edge`), so the
fused sweep stays. The case is the 3D Sedov blast at 256^3 with PPM, HLLC and SSP-RK2,
`MI250X_WORKGROUPS`, on one GCD (ROCm 6.4.1, Julia 1.13.4). Mzcps is over 200 steps; the
kernel times come from `rocprofv3 --kernel-trace` over 20 steps and are per launch.

| version                                                          | Mzcps | `_flat_dir_cell!` | `_flat_min_cell!` | Riemann, one direction |
|:-----------------------------------------------------------------|------:|------------------:|------------------:|-----------------------:|
| no flattening                                                    | 357.4 |                 — |                 — |                4.85 ms |
| first port: a loop over a runtime direction `d`                  | 268.9 |           5.64 ms |           1.19 ms |                5.13 ms |
| each direction written out (`Val(D)`)                            | 291.1 |           3.20 ms |           1.20 ms |                5.14 ms |
| ... and the convergence test first, before the jump is computed  | 303.9 |           1.95 ms |           1.20 ms |                5.14 ms |

What was kept:

- **Each direction written out.** With `for d in 1:3` over `idx[d]` and `_unit(d)`, the
  directional kernel took longer than the Riemann solves of a direction. No kernel used scratch
  (`Private_Segment_Size` 0 throughout), so it was not a spill. Taking `Val(D)` per direction
  (`_flat_chi_along`, `_flat_min_along`) cut the kernel by 43%.
- **The convergence test first.** Outside a converging flow the coefficient is 1 whatever the
  jump (Miller & Colella 2002, Eq. 77), so `_flat_chi_dir` now returns before it loads the five
  pressures and computes the two divisions and the sound speed. The bits are the same. In the
  Sedov blast most cells are at rest; a flow converging everywhere would gain less.

After both changes, flattening costs 15% of the step (303.9 Mzcps against 357.4). Per stage
that is 3.15 ms of coefficient kernels and 0.9 ms more of Riemann kernels (the load of `chi`
at both sides of each face, and the select).

What was measured and not kept:

- **A branchless `_flat_edge`** (`ifelse(c < 1, mix, e)`, with the cell's mean always loaded):
  268.6 Mzcps against 268.9.
- **The coefficients in one kernel** (`_flat_chi_cell!`, which computes each directional
  coefficient where it is needed instead of storing `chid`): 271.5 against 268.3 with the
  first port, and 306.9 against 303.9 after both changes, 1%. The directional coefficient is
  then computed three times. In a flow that converges in most cells that triples the work, so
  the two passes stayed.
- **Upper bound on the cost of the `chi` loads:** with `_flat_edge` returning the edge
  unflattened (wrong, measured only), 274.9 against 268.9, 2%.
- **Coefficients only where they are read.** The kernels run over the whole array (262^3
  with PPM's ghosts). The cells whose `chi` the sweeps read are 258^3 for hydrodynamics. The
  difference is 5% of 3.15 ms per stage, under 0.5% of a step, and MHD reads more rows into
  the ghosts. Not tried.

## Dual energy, and stages without a copy

The goal was a step with `DualEnergy` that beats AthenaK's reported speed without one, on
AthenaK's linear wave (512x256x256, PLM, LLF or LLFMHD, SSP-RK2): 405 Mzcps for
hydrodynamics and 190 for MHD. One MI210 (ROCm 10.2, Julia 1.13.5), `MI250X_WORKGROUPS`,
each case in a process of its own (several in one process compete for memory and read low);
the best of three runs of 30 steps, but for the last row.

| version | hydro, off | hydro, `DualEnergy` | MHD, off | MHD, `DualEnergy` |
|:---|---:|---:|---:|---:|
| the entropy as a sixth row of the state, chosen in passes of its own | 450.8 | 232.6 | 214.1 | 101.8 |
| the entropy in an array of its own, chosen in the update kernel | 450.8 | 397.5 | 214.1 | 197.5 |
| ... and no stage copies a state or the entropy | 474.1 | 424.2 | 224.6 | 205.4 |
| the final code, over 500 steps (`linear_wave_gpu.jl`) | 474.5 | 414.3 | 217.4 | 198.7 |

What was kept:

- **The entropy outside the state.** One passive scalar alone takes hydrodynamics from 451 to
  335 Mzcps: a sixth row is read and written by every pass over the state, its primitives,
  its two edges and its flux. The entropy needs none of that. Its flux is the mass flux, in
  memory already, times an edge value reconstructed in the update kernel.
- **The choice in the update kernel,** with the neighbours' energies of the start of the stage.
  With those of its end the choice needs a second pass over the grid.
- **Stages that alternate between two arrays** (`advance_hydro!`). This one speeds up every
  hydrodynamic and MHD run, with `DualEnergy` or without. The step used to copy the state (2.2 ms of 84)
  and refresh a snapshot of the entropy in every cell of every stage (1.6 ms a stage). Now a
  stage reads one array and writes the other, and the refresh visits the ghost cells only,
  but in the first stage.

Without `DualEnergy` the last change took 3.7 ms off a hydrodynamic step of 74 ms and 7 ms off
an MHD step of 157. The copy, 2.2 ms in hydrodynamics, is only a part of that. The rest was
not traced: writing to another array than the one read may be cheaper, and short runs scatter
(over 500 steps MHD gained 2%, 217.4 against the 212.4 of docs/performance.md, measured
earlier). MHD still copies its field to `B0` at the start of a step; whether the same trick
works there was not tried.

The powers of the density cost little: the step is bound by memory traffic.
