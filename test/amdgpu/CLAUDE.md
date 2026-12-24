# test/amdgpu

Scripts that run Honghu on an AMD GPU against the CPU and measure its throughput. A tool outside the repository runs every `*_gpu.jl` here unattended, with no argument but `--json=PATH`, and reads the records it writes, so a new GPU test is one new script here. `README.md` says how to run them by hand.

Start a new script from `sedov_gpu.jl`, whose `record!` writes the JSON with only the packages of `test/amdgpu/Project.toml`. Each script must:

- **Be named `<name>_gpu.jl`** and run with no positional arguments. Its defaults are the standard case, sized to finish in minutes on one MI250X GCD: all the scripts share a budget of under an hour.
- **Run an agreement check first,** on a small grid for 500 steps, then a long throughput run. Exit non-zero when `max_rel_diff` exceeds `tolerance`, or when the long run leaves a state that is not finite. The collector fails the same records.
- **Take `--json=PATH`** anywhere among its arguments and write a JSON array of records there, rewritten after each record, so that a crash keeps what came before.

A record has `test` (the script's `<name>`), `kind`, `grid` and `scheme`. Records with the same `test`, `grid` and `scheme` are compared from run to run, so keep these stable for the same case. By `kind` it also has:

| `kind` | Field | Meaning |
|:---|:---|:---|
| `"agreement"`, the same steps on the GPU and the CPU | `bit_identical` | `a == b` of the states; reported, not required (`src/CLAUDE.md`, "On a device") |
| | `max_rel_diff` | the largest difference over each variable's scale, `null` if not finite |
| | `tolerance` | the largest `max_rel_diff` accepted: `1e-10`, unless the case states a reason for another |
| `"throughput"` | `mzcps` | million cell updates per second |
| | `steps` | 500 by default |
| | `finite` | whether the final state is finite |
