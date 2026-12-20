# test/amdgpu

Scripts that run Honghu on an AMD GPU against the CPU and measure its throughput, and run
the same checks on the CPU when there is no GPU (`--backend=auto|cpu|amdgpu`). A tool
outside the repository runs every `*_gpu.jl` here unattended, with no arguments but
`--json=PATH`, and reads the records each one writes, so a new GPU test is a new script here
and nothing else. Each script must therefore:

- **Be named `<name>_gpu.jl`** and run with no positional arguments. Its defaults are
  the standard case, sized to finish in minutes on one MI250X GCD: all the scripts here
  share a budget of under an hour.
- **Take `--json=PATH`** anywhere among its arguments, and write PATH as a JSON array of
  records, rewritten after each record, so a crash keeps what came before. A record has
  `test` (the script's `<name>`), `kind`, `grid` and `scheme`, and then:
  - for `kind = "agreement"` (the same steps on the GPU and on the CPU):
    `bit_identical` (`a == b` of the states), `max_rel_diff` (the largest difference
    over each variable's scale, `null` if not finite) and `tolerance` (the largest
    `max_rel_diff` the script accepts, `1e-10` unless the case states a reason for another);
  - for `kind = "throughput"`: `mzcps` (million cell updates per second), `steps`
    (500 by default: a long run, which must leave the state finite) and `finite`.

  Records of the same `test`, `grid` and `scheme` are compared from run to run, so keep
  them stable for the same case.
- **Run on both backends** by `include`-ing `common.jl` and calling its `agreement`
  (with the case's `tol`), `throughput` and `finish`; size the defaults by `ON_GPU` (on
  the CPU, a 128^3 grid and 100 steps, so the script finishes in a minute or two) and build
  the throughput problem with `BUILD_KW...`. `common.jl` names the CPU's records
  `<name>_cpu`, so that they never share a `test` with the GPU's.
- **Run an agreement check first**, on a small grid and for 500 steps, and exit non-zero when
  `max_rel_diff` exceeds `tolerance`, or when a long run leaves a state that is not finite.
  The collector fails the same records. Bit-identity is reported, not required: performance
  and portability come first, so a kernel may use device atomics, device reductions or
  another summation order where that is faster or more portable, as long as the GPU stays
  within the tolerance.

Start from `sedov_gpu.jl`: `common.jl` writes the JSON with no package beyond those of
`test/amdgpu/Project.toml`, and every record also carries `backend` (`"amdgpu"` or `"cpu"`). `README.md` here says how to run the scripts by hand.
