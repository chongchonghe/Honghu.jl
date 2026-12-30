# test/amdgpu

Scripts that run Honghu on an AMD or an NVIDIA GPU against the CPU and measure its throughput, and run the same checks on the CPU when there is no GPU (`--backend=auto|cpu|amdgpu|cuda`). A tool outside the repository runs every `*_gpu.jl` here unattended, with no argument but `--json=PATH`, and reads the records it writes, so a new GPU test is one new script here. `README.md` says how to run them by hand.

Start a new script from `sedov_gpu.jl`: it `include`s `common.jl`, which reads the arguments, picks the backend and writes the JSON with only the packages of `test/amdgpu/Project.toml`, or on NVIDIA of `test/gpu/Project.toml`: a package that a script needs goes in both. `physics_cost.jl` and `sn_remnant_quokka.jl` are benchmarks run by hand: they share `common.jl`, but not the rules below.

`common.jl` takes the lock of the GPU and waits while another Honghu program has it, so a script includes it before it uses the device.

Each script must:

- **Be named `<name>_gpu.jl`** and run with no positional arguments. Its defaults are the standard case, sized to finish in minutes on one MI250X GCD: all the scripts share a budget of under an hour.
- **Run on every backend.** Name no vendor: `common.jl` has `DEVICE`, `DEVICE_ARRAY`, `disallow_scalar()` and `synchronize()`, and `ON_CUDA` is for a difference with its reason in a comment. Take its positional arguments from `ARGS_POS`, size its defaults with `throughput_steps()` and `throughput_grid(gpu=..., cpu=...)` (on the CPU, a case that finishes in minutes on 16 cores), and build what it times with `BUILD_KW...`. On the GPU the agreement check runs `DEVICE` (the GPU) against `CPUThreads`; on the CPU it runs `DEVICE` (KernelAbstractions' CPU backend, the device path) against `CPUThreads`, and the throughput runs `CPUThreads` with its tiling. A check that cannot apply on the CPU, such as that the device simulation holds device arrays, runs only `if ON_GPU`, with the reason in a comment.
- **Run an agreement check first,** on a small grid for `NAGREE` steps (500 on the GPU), then a long throughput run (unless its cases say nothing about speed, as in `diagnostics_gpu.jl`). Use `common.jl`'s `agreement`, or `run_pair`, `state_diff` and `record_agreement!` for a case of its own. Exit non-zero when `max_rel_diff` exceeds `tolerance`, or when the long run leaves a state that is not finite. The collector fails the same records.
- **Honour `--fast`,** the smoke test of `test/ci-gpu.sh --fast`: 10 steps and throughput grids of at most 128^3. `NAGREE` and the two functions above do; a number of steps of the script's own goes through `agreement_steps(n)` (`fast=m` where 10 steps would compare only round-off, with the reason). An event at some step (a supernova, a particle leaving) is placed by the number of steps, so that it still happens within 10, or its check is skipped under `FAST` with the reason in a comment. The tolerance stays. `--fast` never changes a run without it, and it is not the check for a pull request.
- **Keep subnormals on both sides of a comparison** (`flush_subnormals = false`) wherever a run makes them: a GPU does not flush them, and a CPU that does differs from it by round-off far below any tolerance, which hides real differences.
- **Take `--json=PATH`** anywhere among its arguments and write a JSON array of records there through `record!`, rewritten after each record, so that a crash keeps what came before.

A record has `test` (the script's `<name>`, `<name>_cpu` on the CPU, `<name>_cuda` on an NVIDIA GPU, and any of them with `_fast`, `_fused` or `_perturbed` added under that flag, so that these never share a series), `kind`, `grid`, `scheme` and `backend` (`"amdgpu"`, `"cuda"` or `"cpu"`). Records with the same `test`, `grid` and `scheme` are compared from run to run, so keep these stable for the same case. By `kind` it also has:

| `kind` | Field | Meaning |
|:---|:---|:---|
| `"agreement"`, the same steps on the device and the CPU | `bit_identical` | `a == b` of the states; reported, not required (`src/CLAUDE.md`, "On a device") |
| | `max_rel_diff` | the largest difference over each variable's scale, `null` if not finite |
| | `max_rel_diff_<name>` | optional: a second measure held to the same `tolerance`, by the script's exit status and by `test/ci-gpu.sh`; a number for information only takes another name |
| | `tolerance` | the largest `max_rel_diff` accepted: `1e-10`, unless the case states a reason for another |
| `"throughput"` | `mzcps` | million cell updates per second |
| | `steps` | 500 by default on the GPU |
| | `finite` | whether the final state is finite |
