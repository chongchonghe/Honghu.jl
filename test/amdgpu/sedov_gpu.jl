#!/usr/bin/env julia
#
# The 3D Sedov blast on an AMD GPU: whole steps on the device against the CPU, then
# the device's throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/sedov_gpu.jl [n] [steps] [PLM|PPM|PCM] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# First a 64^3 blast runs 500 steps on the CPU (`CPUThreads`) and 500 on the GPU
# (`on_backend(sim, KABackend(ROCBackend()))`), each taking its own time step, and the
# states are compared variable by variable, the largest difference over the largest
# `|value|` of that variable. The cell kernels are the same functions on both, so a
# difference can only be the device's compilation of the arithmetic (fused
# multiply-adds); the script exits non-zero if it exceeds `TOL`, 1e-12. Then an `n^3` blast
# (default 256) is stepped `steps` times (default 500) on the GPU after two warm-up
# steps, and the throughput printed in Mcell-updates per second: interior cells times
# steps over the wall time, each step a full SSP-RK2 step with its time step. The state
# must then still be finite, or the script exits non-zero: the long run checks that
# nothing breaks over many steps.

using Honghu, AMDGPU, KernelAbstractions, Printf

# `--json=PATH` (anywhere among the arguments) also writes each result to PATH as a JSON
# array of records, rewritten after each one, for a script that collects the results.
jsonarg = findfirst(startswith("--json="), ARGS)
jsonpath = jsonarg === nothing ? nothing : ARGS[jsonarg][(length("--json=") + 1):end]
args = [a for a in ARGS if !startswith(a, "--json=")]
records = String[]
jsonval(x::Nothing) = "null"
jsonval(x::Bool) = string(x)
jsonval(x::Integer) = string(x)
jsonval(x::Real) = isfinite(x) ? string(Float64(x)) : "null"
jsonval(x::AbstractString) = "\"" * escape_string(x) * "\""
function record!(; kw...)
    push!(records, "{" * join(("\"$k\": $(jsonval(v))" for (k, v) in kw), ", ") * "}")
    jsonpath === nothing || write(jsonpath, "[\n  " * join(records, ",\n  ") * "\n]\n")
    return nothing
end

AMDGPU.functional() || error("AMDGPU is not functional on this machine")
n = length(args) >= 1 ? parse(Int, args[1]) : 256
nsteps = length(args) >= 2 ? parse(Int, args[2]) : 500
const NAGREE = 500   # steps of the agreement check, long enough for a late difference to show
const TOL = 1e-12      # the agreement tolerance: the same kernels, so only fused multiply-adds differ
recon = length(args) >= 3 ? getfield(Honghu, Symbol(args[3]))() : PLM()
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)
P = Honghu.Problems

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads())

# --- agreement ---------------------------------------------------------------
cpu, _ = P.sedov_blast(; n=64, reconstruction=recon)
dev = Honghu.on_backend(cpu, gpu)
for _ in 1:NAGREE
    step!(cpu)
    step!(dev)
end
a, b = Array(dev.U), cpu.U
worst = maximum(maximum(abs, a[v, :, :, :] .- b[v, :, :, :]) / maximum(abs, b[v, :, :, :])
                for v in axes(b, 1))
@printf("64^3, %d steps: identical %s, max diff / scale %.2e, t = %.6e vs %.6e\n", NAGREE,
        a == b, worst, dev.t, cpu.t)
scheme = join((nameof(typeof(x)) for x in (cpu.reconstruction, cpu.riemann, cpu.integrator)), " ")
record!(; test="sedov", kind="agreement", grid="64^3", scheme, steps=NAGREE, mzcps=nothing,
        bit_identical=a == b, max_rel_diff=worst, tolerance=TOL)

# --- throughput --------------------------------------------------------------
sim, _ = P.sedov_blast(; n, reconstruction=recon, tile=nothing)
dev = Honghu.on_backend(sim, gpu)
sim = nothing
GC.gc()
step!(dev)
step!(dev)
AMDGPU.synchronize()
t = @elapsed begin
    for _ in 1:nsteps
        step!(dev)
    end
    AMDGPU.synchronize()
end
finite = isfinite(dev.t) && all(isfinite, dev.U)   # reduced on the device
@printf("%d^3 %s, %d steps: %.4f s per step, %.1f Mcell-updates/s, floors %d, finite %s, t = %.6e\n",
        n, nameof(typeof(recon)), nsteps, t / nsteps, n^3 * nsteps / t / 1e6, nrepaired(dev),
        finite, dev.t)
record!(; test="sedov", kind="throughput", grid="$(n)^3", scheme, steps=nsteps,
        mzcps=n^3 * nsteps / t / 1e6, s_per_step=t / nsteps, floors=nrepaired(dev), finite)
println(worst <= TOL ? "GPU AGREES WITH CPU" : "GPU DIFFERS FROM CPU")
finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS")
exit(worst <= TOL && finite ? 0 : 1)
