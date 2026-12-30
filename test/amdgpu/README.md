# Honghu on an AMD GPU, an NVIDIA GPU, or the CPU

Each `*_gpu.jl` script here runs whole steps on a device against the CPU, which it must
agree with to within its tolerance (`1e-10` of each variable's scale unless the script
states a reason for another, see `CLAUDE.md` here), then measures the throughput (but for
`diagnostics_gpu.jl`, whose cases say nothing about speed). None is
part of the test suite, which never needs a GPU; `test/test_portable.jl` runs the same
device path through KernelAbstractions' CPU backend.

Every script runs unchanged on an AMD GPU, an NVIDIA GPU and the CPU, as AthenaK's one source runs on
every Kokkos backend, chosen by `--backend`:

- `--backend=auto` (the default) takes the GPU on a machine that has one (`/dev/kfd` for
  AMD, `/dev/nvidiactl` for NVIDIA) or in a job given one (`SLURM_JOB_GPUS`,
  `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES`), and the CPU
  otherwise. On a GPU node where the vendor's package cannot use the GPU (ROCm not loaded,
  the other vendor's environment) it stops with an error, rather than pass on the CPU.
- `--backend=amdgpu` runs on the GPU, the case the defaults of each script describe
  below: the agreement check runs the device against `CPUThreads`, the throughput runs
  on the device.
- `--backend=cuda` runs the same on an NVIDIA GPU, in the environment `test/gpu`
  ("CUDA", below).
- `--backend=cpu` runs on the CPU, each in a few minutes on 16 cores: the agreement check
  runs the device path through KernelAbstractions' CPU backend against `CPUThreads`, on
  the same cases and within the same tolerance but for fewer steps (100 by default), and
  the throughput runs `CPUThreads` with its tiling on a smaller grid (the script's header
  gives its sizes). Checks that only mean something on a GPU, such as that the device
  simulation holds device arrays, are skipped. Its JSON records are named `<name>_cpu`,
  so that they are never compared with the GPU's; an NVIDIA GPU's are named `<name>_cuda`.

Each takes `--json=PATH` too, and writes its results there; every record carries
`backend` (`"amdgpu"`, `"cuda"` or `"cpu"`). `common.jl` has the code the scripts share.

```bash
julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'       # once
julia --project=test/amdgpu -t 8 test/amdgpu/sedov_gpu.jl [n] [steps] [PLM|PPM|PCM] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
julia --project=test/amdgpu -t 16 test/amdgpu/sedov_gpu.jl --backend=cpu   # on the CPU
```

To run them all on the GPU, one after the other, in a fresh copy of the working tree and with
one line per record and an exit status for the whole:

```bash
test/ci-gpu.sh                  # every script
test/ci-gpu.sh sedov gravity    # some of them; --help lists the options
```

While developing, `--fast` makes this a smoke test, mostly compilation:

```bash
test/ci-gpu.sh --fast           # every script, or the ones named
```

Each script then takes 10 steps (50 in the MHD case of `sinks_gpu.jl`, which says why), in
the agreement check and in the throughput, on throughput grids of at most 128^3 (so not the
512x256x256 linear wave), against the same tolerances. It misses a slow drift and the
branches rarely taken, and its sinks form but hardly grow, so the full run is the one for a
pull request. Its records are named `<name>_fast`, so that they are never compared with the
full run's. `--fast` works on one script too, on either backend:
`sedov_gpu.jl --fast --backend=cpu`.

The results for a pull request are in `comment.md`, whose path the last line prints: a table of
the scripts, those without a result, and the report. Paste it as it is.

On an AMD GPU it needs ROCm in `$ROCM_PATH` (default `/opt/rocm`) and makes the choice of
ROCm below by itself. On an NVIDIA GPU it takes the environment `test/gpu`, and keeps its
logs and packages apart (`gpu-cuda/`). On a machine with both, `--backend=cuda` picks NVIDIA's.

`sedov_gpu.jl` runs the 3D Sedov blast: 500 steps at 64^3 against the CPU, to `1e-12` of
each variable's scale (the same kernels and arithmetic, so the margin is for round-off alone), then the
throughput at `n^3` (default 256).

`linear_wave_gpu.jl` does the same for AthenaK's 3D linear wave with AthenaK's scheme
(PLM with the van Leer limiter, LLF, SSP-RK2), the GPU rows of the AthenaK table in
`docs/performance.md`; each grid is `nx,ny,nz`, by default 128^3 and, on the GPU,
512x256x256. Both the comparison and the last grid run again with `DualEnergy`, and both
grids in single precision (`T = Float32`) and in mixed precision (`flux_precision = Float32`),
which must also conserve mass and energy to round-off with PPM and HLLC.
With `--mhd` it runs the MHD wave (LLFMHD, constrained transport), and checks the
face-centred field against the CPU's as well, on two more cases: PPM with HLLD, and a
blast with outflow boundaries, whose ghost faces are integrated outward:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/linear_wave_gpu.jl [--mhd] [steps] [nx,ny,nz ...]
```

`linear_wave_mhd_gpu.jl` is `linear_wave_gpu.jl --mhd`, so that the MHD wave too runs
with no arguments, as `CLAUDE.md` here asks of every script.

`boris_gpu.jl` runs the Boris corrections of MHD: a low-beta blast (beta = 0.02, v_A = 1,
`c_B0 = 0.3`, PPM with HLLD, outflow boundaries) at 32^3 for 500 steps on the GPU and on
the CPU with each of `GlobalBoris`, `AdaptiveBoris` and `RempelBoris`, which must agree to
`1e-10` of each variable's scale, the face field included; then the throughput of the
blast with `AdaptiveBoris` and without a correction, at `n^3` (default 256):

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/boris_gpu.jl [n] [steps]
```

`gravity_gpu.jl` runs self-gravity and a uniform external field: Quokka's spherical
collapse at 64^3 in a periodic box (multigrid), with its reflecting walls (isolated,
James's method) and periodic along x between walls, a clump with isolated boundaries at
128^2 and on 256 cells, and the Sedov blast in a uniform field, 500 steps each against the CPU, then the
throughput of a 256^3 Jeans wave, a 128^3 collapse and a 256^3 Sedov blast with self-gravity,
each again with `gravity = nothing` as its baseline, ending with a table of the two rates,
gravity's share of the step and the V-cycles per solve. The multigrid's norms and the
mean of a periodic right-hand side are the device's own reductions, so the potential
agrees with the CPU's to the solver's tolerance, not to the bit: the agreement runs solve
to `reltol = 1e-10` and must agree to `1e-10`; the throughput runs use the default
tolerances.

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/gravity_gpu.jl [steps]
```

`particles_gpu.jl` runs gravitating particles in a self-gravitating gas: Quokka's
spherical collapse at 32^3 with 1000 `Gravitating` particles in the sphere and eight fast
ones near the faces, in a periodic box (multigrid, 500 steps) and with outflow faces
(the default solver, an FFT, the fast particles leaving the box, 100 steps), 100 particles added
and every tenth removed halfway, against the CPU; then the throughput of the periodic collapse at 128^3 with 0, 1000 and
100000 particles. The device deposits the particles' mass by atomic adds, in an order of
its own, so the multigrid's run solves to `reltol = 1e-10`, and both must agree, gas and
particles, to `1e-10`, with the same number of Poisson solves. On an MI210 (ROCm
10.2) the gas agrees to between 2e-15 and 3e-13 of its scale and the particles to 2e-15
(the last bits change from run to run with the order of the atomic adds), with the same
number of solves.

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/particles_gpu.jl [steps]
```

`flattening_gpu.jl` does the same with shock flattening (`flattening = true`): 500 steps
against the CPU of the 64^3 Sedov blast with PPM and with PLM, and of an MHD blast with
outflow boundaries (PPM of the specific internal energy, HLLD) and of a blast with two mass
scalars, then the throughput of an
`n^3` Sedov blast with PPM and flattening (default 256), the case of
`sedov_gpu.jl 256 500 PPM` with flattening on:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/flattening_gpu.jl [n] [steps]
```

`tabulated_eos_gpu.jl` runs a blast in CGS units with the cooling table's temperature
(`TabulatedEOS`), whose table `on_backend` moves to the device: three agreement cases (PLM
with HLLC and PPM with LLF at 64^3, MHD with the internal energy reconstructed at
32x24x16, against a CPU that keeps subnormal numbers as the GPU does), and a kernel that reads
the table itself (`temperature`, `eint_from_temperature`), then the throughput at `n^3`:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/tabulated_eos_gpu.jl [n] [steps]
```

`cooling_gpu.jl` runs a supernova remnant cooling in a uniform medium (`sn_remnant` without
its star: 1e51 erg of thermal energy in a sphere at n_H = 1 cm^-3, CGS, PPM with HLLC,
`TabulatedEOS`), with `cooling_step!` a cell kernel and the cooling table on the device:
four agreement cases (`ExactCooling` at 64^3, `HeunEulerCooling` with a uniform heating
and a power law with an ideal gas at 32^3, MHD at 32x24x16), with the CPU reference run
without flushing subnormals, as the GPU does not; then the throughput at `n^3`, with and
without cooling (it prints the cooling's share of a step), and `cooling_step!` alone:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/cooling_gpu.jl [n] [steps]
```

`radiation_gpu.jl` runs a hot sphere full of radiation in a moving gas: eight agreement
cases (grey and multigroup, both coupling solvers a device takes, dust, the limiters of the
reduced speed of light, MHD with a Boris correction, 8 groups) over 100 steps, each of
several radiation substeps, then the throughput at `n^3` with one group and with four:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/radiation_gpu.jl [n] [steps]
```

`photochemistry_gpu.jl` runs the built-in HII regions (Iliev Tests 2 and 5, the D-type
front) at 16^3 with each chemistry solver a device takes, then the throughput of the D-type
front at `n^3` with each. `RosenbrockChem` is held to its own tolerance, 1e-2, because
round-off steers its step sizes; the script's header has the numbers:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/photochemistry_gpu.jl [n] [steps]
```

`physics_cost.jl` is the table of "On a GPU" in `docs/performance.md`: the nanoseconds per
cell update of hydrodynamics, then with grey and multigroup radiation at 1 and 3 substeps,
photochemistry, and MHD. It is not one of the unattended scripts, and needs the GPU to
itself:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/physics_cost.jl [n] [blocks]
```

`sinks_gpu.jl` runs sinks in a self-gravitating collapse: Quokka's spherical collapse at
32^3, the sphere perturbed by six random plane waves at a pressure that puts its densest
clumps just below the Jeans density, so that nearly all the sinks form in the first few
steps and accrete from then on (17 by step 100 with HLLC and reflecting walls, 11 with
HLLD, a uniform field and outflow faces), each 100 steps against the CPU on either backend; then the throughput of the
collapse at 128^3 (64^3 on the CPU) with no sinks and with 1000, with its Poisson solves, by the default solver. The device adds the sinks'
requests atomically and sums over their zones by its own reductions, so the runs agree
to round-off, not to the bit. On an MI210 (ROCm 10.2) the device forms the same
sinks, the gas agrees to 5e-15 (6e-12 with MHD) and the sinks to 1e-12 (4e-12) of their
scales, and the sinks' step with 1000 sinks takes 0.3 of the 6.7 device ns per cell
update of a whole step. Run it
with 8 CPUs (`srun -c8`), which the CPU reference uses.

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/sinks_gpu.jl [steps]
```

`scalars_bcs_gpu.jl` checks two cases against the CPU, 500 steps at 64^3 each, to
`1e-10` of each variable's scale, then measures each at `n^3` (default 256): a periodic
blast with two mass scalars, and the same gas with an inflow held at a constant state
(`Fixed`), faces held at a state of position and time (`FunctionBC`), outflow and
reflecting faces, and a user source of one cell (`CellSource`):

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/scalars_bcs_gpu.jl [n] [steps]
```

`dual_energy_gpu.jl` runs cold gas with `DualEnergy`: stirred at Mach 1000, and in a strong
field with MHD, on the GPU and on the CPU with two and with three stages a step, the entropy
compared too; then the throughput of gas stirred at up to Mach 21 at `n^3` (default 256),
hydrodynamics and MHD, with and without `DualEnergy`: what it costs where cells use it:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/dual_energy_gpu.jl [n] [steps]
```

`sn_gravity_gpu.jl` runs the project's target: the supernova remnant of `sn_remnant`
(`TabulatedEOS`, `ResampledCooling`, PPM with shock flattening, HLLC) with self-gravity
and its stars gravitating. Agreement: 500 steps at 32^3 (4 pc cells) against a CPU that
keeps subnormals, two more stars exploding on the device at steps 100 and 300, gas and
stars to `1e-10` of their scales (the multigrid's norms and the particles' atomic deposit
are the device's own). Then the throughput at `n^3` (default 256), and where a step's
time goes: each pass (hydro, flattening, cooling, particles, feedback) in a loop of its
own, never with a synchronise between passes, which would slow them, gravity as the
whole step less the others (checked by a solve and a kick timed alone), and one
explosion on the device. `--terminal` instead runs the 64^3 remnant to five
shell-formation times on the GPU and on the CPU, and passes when their largest radial
momenta agree to `1e-10`:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/sn_gravity_gpu.jl [n] [steps]
julia --project=test/amdgpu -t 8 test/amdgpu/sn_gravity_gpu.jl --terminal
```

`turbulence_gpu.jl` runs turbulence driving: Quokka's driven box (`turbulent_box`) at
32^3, compressive driving at Mach 2 with the mass-weighted dispersion at 32^3 (at a Courant
number of 0.4, the script says why), and a
driven MHD box with the adaptive Boris correction at 32x24x16, 500 steps each (100 on the
CPU) with 100 patterns per turnover, against `CPUThreads`, to `1e-10` of each variable's scale (the
dispersion and the mean the kick removes are device reductions); the same patterns and
amplitudes are reported. Then the throughput of the box at `n^3` (default 256, 64 on the CPU) with and
without driving, and a source call and a pattern evaluation timed alone. On an MI210
(ROCm 10.2) the three cases agree to 7.2e-14, 5.3e-13 and 6.0e-15; at 256^3 the box
runs at 274.7 million cell updates per second, 356.1 without driving, a source call
taking 6 ms and a pattern 16 ms:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/turbulence_gpu.jl [n] [steps] [--backend=auto|cpu|amdgpu|cuda]
```

`diagnostics_gpu.jl` checks what reads or sets the state besides a step, with the state on
the device: every `field`, `primitives`, `conserved_totals`, the files of `write_vtk`,
`write_line`, `write_particles`, `save_checkpoint` and `run!` with `outdir` (byte for byte
those of the host), `load_checkpoint!` and `set_initial_conditions!`. It also steps two
cases that no other script does: a single cell, and the Bonnor-Ebert sphere, whose boundary
reads a table. It has no throughput run:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/diagnostics_gpu.jl [--backend=auto|cpu|amdgpu|cuda]
```

`sn_remnant_quokka.jl` is Honghu's side of the benchmark against Quokka in
`docs/performance.md` ("A supernova remnant against Quokka"): `sn_remnant` at 64^3 to
five shell-formation times, and the throughput at 64^3, 128^3 and 256^3. It compares with
another code, not with the CPU, so it is not named `*_gpu.jl` and the collector skips it.
`quokka_SNRemnant/` holds Quokka's side, the same problem as a Quokka problem, and its
README says how to build and run it:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/sn_remnant_quokka.jl [steps] [n ...]
```

## ROCm

AMDGPU.jl downloads a ROCm of its own unless told otherwise, and its download has no
bundle for every architecture (none for the MI250X's gfx90a). On a machine with ROCm
installed, load it and tell AMDGPU.jl to use it, once per environment; this writes
`test/amdgpu/LocalPreferences.toml`, which is not committed, being a property of the
machine:

```bash
julia --project=test/amdgpu -e 'using AMDGPU; AMDGPU.set_rocm_version!(local_rocm=true)'
```

On Setonix (Pawsey), after Quokka's `scripts/hpc_profiles/setonix-gpu.profile`, load the
modules one at a time and in this order: `rocm` needs `gcc-native` loaded again after the
switch to `pawseyenv/2025.08`, and given all on one line it fails to load:

```bash
source /opt/cray/pe/cpe/25.03/restore_lmod_system_defaults.sh
module load cpe/25.03
module load pawseyenv/2025.08
module load gcc-native/14.2
module load craype-accel-amd-gfx90a
module load rocm/6.4.1
srun -A <project>-gpu -p gpu-dev -N1 -n1 --gres=gpu:1 --time=00:20:00 \
    julia --project=test/amdgpu -t 8 test/amdgpu/sedov_gpu.jl 256 20 PLM
```

A GPU job there may not ask for CPUs (each GCD comes with eight cores), and the script
must be on a shared file system, not in `/tmp`. A one-GCD job has an eighth of a node's
memory, which holds the CPU simulation `on_backend` copies from up to about 256^3.

## CUDA

An NVIDIA GPU needs its driver alone: CUDA.jl downloads the toolkit. `test/gpu` is the
environment, with CUDA.jl in the place of AMDGPU.jl, so that neither vendor's machine
installs the other's packages. Every command of this page runs with it:

```bash
julia --project=test/gpu -e 'using Pkg; Pkg.instantiate()'          # once
julia --project=test/gpu -t 8 test/amdgpu/sedov_gpu.jl              # takes the NVIDIA GPU
```

CUDA.jl compiles `a * b + c` into one fused operation, which rounds once where the CPU and
AMDGPU.jl round twice. The agreement checks compile the kernels without it, so that they hold
an NVIDIA GPU to the tolerances of an AMD one; the throughput runs keep it, as a user's run
does. `--fused` compares with it: the two then differ by round-off, which a flow can amplify
(the low-beta MHD blasts of `boris_gpu.jl`), as can a solver whose substeps round-off chooses
(`HeunEulerCooling`, `RosenbrockChem`), so a script may fail. `--perturbed`, on any
machine, gives the scale to read that on: the CPU against itself, one of the two started from
a state whose gas variables are changed in the last bit. `diagnostics_gpu.jl`, the table
lookups at the end of `tabulated_eos_gpu.jl` and `sn_gravity_gpu.jl --terminal` make comparisons
that do not go through `run_pair`, where the change is made, and stop with an error.

WSL2 does not have the device file by which `auto` finds an NVIDIA GPU: pass `--backend=cuda`
there. `test/ci-gpu.sh` does not run on it.

`test/gpu/gpu_sweep.jl` compares the three hydrodynamic sweeps alone, in each of their modes.

## Workgroups

`Honghu.MI250X_WORKGROUPS` are the workgroup boxes measured best on an MI250X:
`(32, 2, 4)` cells for every kernel, and `(64, 4, 1)`, `(16, 8, 2)`, `(16, 2, 8)` for
the Riemann kernels of the sweeps along x, y and z. KernelAbstractions' own choice, a
row along `i`, made a 256^3 step 1.33 times slower (53.8 ms against 40.5), and as much slower on an MI210 (51.6 ms against
38.8). `notes/amdgpu-performance.md` has the scans, made on the MI250X.
On an NVIDIA GPU the scripts leave the choice to KernelAbstractions in `Float64`, and take
`Honghu.BLACKWELL_WORKGROUPS`, `(32, 4, 4)` for every kernel, in single and mixed precision; its
docstring has the numbers, and those of the cases it makes slower.
