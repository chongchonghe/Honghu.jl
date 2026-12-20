# Honghu on an AMD GPU, or on the CPU

`sedov_gpu.jl` runs the 3D Sedov blast on an AMD GPU with `Honghu.on_backend`: 500
steps against the CPU, which it must agree with to within its tolerance (`1e-12` of each
variable's scale here; each script records its own `tolerance`, `1e-10` by default, see
`CLAUDE.md` here), then the device's throughput. Not part of the test suite,
which never needs a GPU; `test/test_portable.jl` runs the same device path through
KernelAbstractions' CPU backend.

Every script here runs on the CPU as well, unchanged, as AthenaK's one source runs on
every Kokkos backend. `--backend=auto` (the default) takes the GPU in a job given one
(`SLURM_JOB_GPUS`, `ROCR_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES`) or on a machine that
has one (`/dev/kfd`), and the CPU otherwise; it stops with an error on a GPU node where
AMDGPU.jl cannot use the GPU (ROCm not loaded), rather than pass on the CPU.
`--backend=cpu` or `--backend=amdgpu` forces one. On the CPU the agreement check runs
the device path through KernelAbstractions' CPU backend against `CPUThreads`, within the
same tolerance, for 100 steps; the throughput runs `CPUThreads` with its tiling on a
128^3 grid for 100 steps, about a minute for each script on 16 cores (two for the MHD
wave). Its JSON records are named `<name>_cpu` and carry `"backend": "cpu"`, so that they
are never compared with the GPU's. `common.jl` has the shared code.

```bash
julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'       # once
julia --project=test/amdgpu -t 8 test/amdgpu/sedov_gpu.jl [n] [steps] [PLM|PPM|PCM] [--backend=auto|cpu|amdgpu]
```

`linear_wave_gpu.jl` does the same for AthenaK's 3D linear wave with AthenaK's scheme
(PLM with the van Leer limiter, LLF, SSP-RK2), the GPU rows of the AthenaK table in
`docs/performance.md`; each grid is `nx,ny,nz`, by default 128^3 and, on the GPU,
512x256x256.
With `--mhd` it runs the MHD wave (LLFMHD, constrained transport), and checks the
face-centred field against the CPU's as well, on two more cases: PPM with HLLD, and a
blast with outflow boundaries, whose ghost faces are integrated outward:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/linear_wave_gpu.jl [--mhd] [steps] [nx,ny,nz ...] [--backend=auto|cpu|amdgpu]
```

`linear_wave_mhd_gpu.jl` is `linear_wave_gpu.jl --mhd`, so that the MHD wave too runs
with no arguments, as `CLAUDE.md` here asks of every script.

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

## Workgroups

`Honghu.MI250X_WORKGROUPS` are the workgroup boxes measured best on an MI250X:
`(32, 2, 4)` cells for every kernel, and `(64, 4, 1)`, `(16, 8, 2)`, `(16, 2, 8)` for
the Riemann kernels of the sweeps along x, y and z. KernelAbstractions' own choice, a
row along `i`, made a 256^3 step 1.33 times slower (53.8 ms against 40.5); `notes/amdgpu-performance.md` has
the scans.
