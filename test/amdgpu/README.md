# Honghu on an AMD GPU

`sedov_gpu.jl` runs the 3D Sedov blast on an AMD GPU with `Honghu.on_backend`: five
steps against the CPU, which must agree to the bit (it exits non-zero past `1e-12` of
each variable's scale), then the device's throughput. Not part of the test suite,
which never needs a GPU; `test/test_portable.jl` runs the same device path through
KernelAbstractions' CPU backend.

```bash
julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'       # once
julia --project=test/amdgpu -t 8 test/amdgpu/sedov_gpu.jl [n] [steps] [PLM|PPM|PCM]
```

`linear_wave_gpu.jl` does the same for AthenaK's 3D linear wave with AthenaK's scheme
(PLM with the van Leer limiter, LLF, SSP-RK2), the GPU rows of the AthenaK table in
`docs/performance.md`; each grid is `nx,ny,nz`, by default 128^3 and 512x256x256:

```bash
julia --project=test/amdgpu -t 8 test/amdgpu/linear_wave_gpu.jl [steps] [nx,ny,nz ...]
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

On Setonix (Pawsey), after Quokka's `scripts/hpc_profiles/setonix-gpu.profile`:

```bash
source /opt/cray/pe/cpe/25.03/restore_lmod_system_defaults.sh
module load cpe/25.03 pawseyenv/2025.08 craype-accel-amd-gfx90a rocm/6.4.1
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

## Nightly GPU CI

`nightly.sh` tests `main` on one MI250X GCD of Setonix every night and reports on
[issue #20](https://github.com/chongchonghe/Honghu.jl/issues/20), "Nightly GPU CI
(Setonix MI250X)"; GitHub Actions has no AMD GPU. Each run, a Slurm job on `gpu-dev`
(account `pawsey0807-gpu`, one GCD, one hour):

1. fetches `origin/main` into its own clone, `$MYSOFTWARE/honghu-nightly/Honghu.jl`
   (cloned if missing; reset hard and cleaned each night, so never a working checkout);
2. if `main` has not moved since the last tested commit, only comments "No code change
   since ..." and stops, without the GPU;
3. otherwise loads ROCm 6.4.1, instantiates `test/amdgpu` afresh against it and runs
   `linear_wave_gpu.jl` (the GPU-against-CPU check at 64x32x32, then 128^3 and
   512x256x256) and `sedov_gpu.jl` (the check at 64^3, then 256^3), each with `--json`;
4. appends one JSON object to `results.jsonl` and comments on the issue: ✅ passed,
   ❌ failed (the GPU state is not bit-identical to the CPU's, a script failed, or the job
   crashed or ran out of time: a trap posts the failure, and the run stops itself after
   50 minutes, inside the Slurm limit), or ⚠️ slower (passed, but a throughput fell by
   more than 10% from the last run that had one).

Install the schedule (02:00 every day, Setonix's local time) once, from a checkout of
`main` that has this script; `crontab` is not available to users there, Slurm's
`scrontab` is. It replaces your whole scrontab: if you have one, add the entry with
`scrontab -e` instead.

```bash
mkdir -p /scratch/pawsey0807/chongchong/honghu-gpu/nightly     # Slurm writes its output there
scrontab test/amdgpu/nightly.scrontab
scrontab -l                     # check; `scrontab -r` removes it
```

The entry runs `nightly.sh` from the nightly clone, so each night's job runs the version
of the script on `main`. Everything lands in `/scratch/pawsey0807/chongchong/honghu-gpu/nightly`:

| File | Contents |
|:--|:--|
| `results.jsonl` | One JSON object per run: `date`, `commit`, `commits_since_last`, `status` (`passed`, `failed`, `slower` or `unchanged`), `reason`, `node`, `rocm`, `julia`, `duration_s`, `log`, and `tests`, one object per result: `test`, `kind` (`agreement` or `throughput`), `grid`, `scheme`, `mzcps`, `bit_identical`, `max_rel_diff` |
| `<date>-<sha>.log` | The full log of a run that tested a commit |
| `slurm-<jobid>.out` | Slurm's output of every job, the no-change runs included |

Scratch is purged of files untouched for 21 days; `results.jsonl` is written every night,
but copy it elsewhere to keep it through a long pause.

To run it once by hand (Setonix's `SBATCH_EXPORT=NONE` drops your environment unless
`--export` passes it):

```bash
sbatch test/amdgpu/nightly.sh                            # as the schedule does
sbatch --export=ALL,FORCE=1 test/amdgpu/nightly.sh       # test even if main has not moved
sbatch --export=ALL,NO_COMMENT=1,OUTDIR=$MYSCRATCH/nightly-try,CLONE=$MYSCRATCH/nightly-try/clone,\
SOURCE=$PWD,BRANCH=my-branch test/amdgpu/nightly.sh      # try a local branch; nothing posted
```

`NO_COMMENT=1` writes the comment to the output folder instead of posting it. `SOURCE`
(a URL or a local repository) and `BRANCH` choose what to test, and `CLONE` and `OUTDIR`
keep such a trial away from the nightly clone and results. The scripts' `--json=PATH`
writes their results as a JSON array, for this job or any other.
