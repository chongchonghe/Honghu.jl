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
(Setonix MI250X)"; GitHub Actions has no AMD GPU. Each run, a Slurm job of one GCD and
one hour:

1. fetches `origin/main` into a clone of its own, `CLONE` (cloned if missing; reset hard
   and cleaned each night, so never a working checkout);
2. if `main` has not moved since the last tested commit, only comments "No code change
   since ..." and stops, without the GPU; a commit whose first run failed is run once
   more, the next night, in case the cause was the machine;
3. otherwise sets up ROCm and Julia, instantiates `test/amdgpu` afresh against that ROCm
   and runs `linear_wave_gpu.jl` (the GPU-against-CPU check at 64x32x32, then 128^3 and
   512x256x256) and `sedov_gpu.jl` (the check at 64^3, then 256^3), each with `--json`;
4. appends one JSON object to `OUTDIR/results.jsonl` and comments on the issue:
   ✅ passed, ❌ failed (the GPU state is not bit-identical to the CPU's, a script failed,
   or the job crashed or ran out of time: a trap posts the failure, and the run stops
   itself after 50 minutes, inside the Slurm limit), or ⚠️ slower (passed, but a
   throughput fell by more than 10% from the last run that had one).

### Setting it up

What depends on the machine and the user stays out of the repository, in a config file
that `NIGHTLY_CONFIG` names, a bash file the script sources. It may set `OUTDIR` (default
`$MYSCRATCH/honghu-nightly`), `CLONE` (default `$MYSOFTWARE/honghu-nightly/Honghu.jl`),
`GH` (the `gh` command) and `GH_TOKEN_FILE`, and define
`nightly_environment`, which makes ROCm and Julia available and exports `ROCM_PATH` and
`ROCM_VERSION`. `GH_TOKEN_FILE` is a file holding the token the comments are posted
with: a fine-grained token limited to this repository's issues and pull requests, in a
file only you can read (`chmod 600`). The script reads it for the `gh` call alone, so it
is not in the environment of the tests; without it, `gh` uses its own login. On Setonix,
with ROCm 6.4.1 as Quokka's `setonix-gpu.profile` loads it:

```bash
OUTDIR=/scratch/<project>/<user>/honghu-nightly
GH=/path/to/gh
GH_TOKEN_FILE=$HOME/.config/honghu-nightly/gh-token

nightly_environment() {
    source /opt/cray/pe/cpe/25.03/restore_lmod_system_defaults.sh
    module load cpe/25.03 pawseyenv/2025.08 PrgEnv-cray craype-x86-trento craype-accel-amd-gfx90a
    module load rocm/6.4.1                      # after a compiler, in a load of its own
    export PATH=/path/to/juliaup/bin:$PATH
    [ -n "$CRAY_ROCM_DIR" ] || return 1
    # AMDGPU.jl looks at ROCM_PATH; without it, at the system's /opt/rocm, another version
    export ROCM_PATH=$CRAY_ROCM_DIR ROCM_VERSION=$CRAY_ROCM_VERSION
}
```

The schedule is a Slurm `scrontab` entry (`crontab` is not available to users on
Setonix): copy `nightly.scrontab` out of the repository, fill in its `<account>`
(`<project>-gpu`), `<partition>` (`gpu-dev`), `<outdir>`, `<clone>` and `<config>`, make
`<outdir>` (Slurm writes its output there before the script runs), and install the copy:

```bash
scrontab my-nightly.scrontab     # replaces the whole scrontab; `scrontab -e` to merge
scrontab -l                      # check; `scrontab -r` removes it
```

It runs at 02:00 every day, Setonix's local time. Slurm starts the `nightly.sh` the
nightly clone held; once it has fetched `main`, that script hands over to the version of
the commit under test, so a change to the script applies the same night.

### Results

| File in `OUTDIR` | Contents |
|:--|:--|
| `results.jsonl` | One JSON object per run: `date`, `commit`, `commits_since_last`, `status` (`passed`, `failed`, `slower` or `unchanged`), `reason`, `node`, `rocm`, `julia`, `duration_s`, `log`, and `tests`, one object per result: `test`, `kind` (`agreement` or `throughput`), `grid`, `scheme`, `mzcps`, `bit_identical`, `max_rel_diff` |
| `<date>-<sha>.log` | The full log of a run that tested a commit |
| `slurm-<jobid>.out` | Slurm's output of every job, the no-change runs included |
| `unposted-<date>-<jobid>.md` | A comment that `gh` failed to post, to post by hand |

Scratch is purged of files untouched for 21 days; `results.jsonl` is written every night,
but copy it elsewhere to keep it through a long pause.

### Running it by hand

Pass Slurm what the scrontab entry would, and the environment with `--export`
(Setonix's `SBATCH_EXPORT=NONE` drops it otherwise):

```bash
sbatch -A <project>-gpu -p gpu-dev -o <outdir>/slurm-%j.out \
    --export=ALL,NIGHTLY_CONFIG=<config> test/amdgpu/nightly.sh
```

More variables in `--export` change the run: `FORCE=1` tests even if `main` has not
moved; `NO_COMMENT=1` writes the comment to `OUTDIR` instead of posting it; `SOURCE` (a
URL or a local repository) and `BRANCH` test another branch, and `CLONE` and `OUTDIR`
keep such a trial away from the nightly clone and results. The scripts' `--json=PATH`
writes their results as a JSON array, for this job or any other.
