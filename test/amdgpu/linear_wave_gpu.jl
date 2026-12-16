#!/usr/bin/env julia
#
# AthenaK's 3D linear wave (Stone et al. 2024, Table 1) on an AMD GPU, hydrodynamics, with
# the scheme of AthenaK's input file and of test/benchmarks_athenak.jl: PLM of the primitive
# variables with the van Leer limiter, LLF, SSP-RK2, Courant number 0.3. Not part of the
# test suite:
#
#   julia --project=test/amdgpu -t 8 test/amdgpu/linear_wave_gpu.jl [steps] [nx,ny,nz ...] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# First a 64 x 32 x 32 wave runs five steps on the CPU and five on the GPU and the states
# are compared (the script exits non-zero if they differ by more than 1e-12 of each
# variable's scale). Then each grid (by default 128^3, AthenaK's CPU block, and
# 512 x 256 x 256, AthenaK's GPU mesh, run here as one block) is stepped `steps` times
# (default 20) after two warm-up steps, and the throughput printed in million cell
# updates per second (Mzcps), each step a full SSP-RK2 step with its time step.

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
nsteps = length(args) >= 1 ? parse(Int, args[1]) : 20
grids = length(args) >= 2 ? [Tuple(parse.(Int, split(a, ","))) for a in args[2:end]] :
        [(128, 128, 128), (512, 256, 256)]
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)
P = Honghu.Problems
const SCHEME = "PLM(VanLeer) LLF SSPRK2"
wave(nx, ny, nz; kw...) = first(P.linear_wave(; nx, ny, nz, reconstruction=PLM(VanLeer()),
                                              riemann=LLF(), integrator=SSPRK2(), cfl=0.3, kw...))

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads())

# --- agreement ---------------------------------------------------------------
cpu = wave(64, 32, 32)
dev = Honghu.on_backend(cpu, gpu)
for _ in 1:5
    step!(cpu)
    step!(dev)
end
a, b = Array(dev.U), cpu.U
worst = maximum(maximum(abs, a[v, :, :, :] .- b[v, :, :, :]) / maximum(abs, b[v, :, :, :])
                for v in axes(b, 1))
@printf("64x32x32, 5 steps: identical %s, max diff / scale %.2e, t = %.6e vs %.6e\n",
        a == b, worst, dev.t, cpu.t)
record!(; test="linear_wave", kind="agreement", grid="64x32x32", scheme=SCHEME, steps=5,
        mzcps=nothing, bit_identical=a == b, max_rel_diff=worst)

# --- throughput --------------------------------------------------------------
for (nx, ny, nz) in grids
    local sim = wave(nx, ny, nz; tile=nothing)
    local dev = Honghu.on_backend(sim, gpu)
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
    @printf("%dx%dx%d, %d steps: %.4f s per step, %.1f Mzcps, floors %d\n", nx, ny, nz, nsteps,
            t / nsteps, nx * ny * nz * nsteps / t / 1e6, nrepaired(dev))
    record!(; test="linear_wave", kind="throughput", grid="$(nx)x$(ny)x$(nz)", scheme=SCHEME,
            steps=nsteps, mzcps=nx * ny * nz * nsteps / t / 1e6, s_per_step=t / nsteps,
            floors=nrepaired(dev))
    dev = nothing
    GC.gc()
end
println(worst <= 1e-12 ? "GPU AGREES WITH CPU" : "GPU DIFFERS FROM CPU")
exit(worst <= 1e-12 ? 0 : 1)
