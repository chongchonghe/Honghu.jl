#!/usr/bin/env julia
#
# AthenaK's 3D linear wave (Stone et al. 2024, Table 1) on an AMD GPU, hydrodynamics or,
# with `--mhd`, ideal MHD with constrained transport, with the scheme of AthenaK's input
# file and of test/benchmarks_athenak.jl: PLM of the primitive variables with the van Leer
# limiter, LLF (LLFMHD), SSP-RK2, Courant number 0.3. Not part of the test suite:
#
#   julia --project=test/amdgpu -t 8 test/amdgpu/linear_wave_gpu.jl [--mhd] [steps] [nx,ny,nz ...] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# First a 64 x 32 x 32 wave runs 500 steps on the CPU and 500 on the GPU and the states
# are compared (the script exits non-zero if they differ by more than `TOL`, 1e-12, of each
# variable's scale; with `--mhd` the face-centred field too, and the same check is made
# with PPM and HLLD, and on a blast with outflow boundaries). Then each grid (by default 128^3, AthenaK's CPU block, and
# 512 x 256 x 256, AthenaK's GPU mesh, run here as one block) is stepped `steps` times
# (default 500) after two warm-up steps, and the throughput printed in million cell
# updates per second (Mzcps), each step a full SSP-RK2 step with its time step. The
# state must then still be finite (the field too, with `--mhd`), or the script exits
# non-zero: the long run checks that nothing breaks over many steps.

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
const MHD = "--mhd" in args
args = filter(!=("--mhd"), args)
nsteps = length(args) >= 1 ? parse(Int, args[1]) : 500
# Steps of each agreement check: long enough that a difference in a branch that is
# rarely taken shows, or that a round-off difference grows past round-off.
const NAGREE = 500
const TOL = 1e-12      # the agreement tolerance: the same kernels, so only fused multiply-adds differ
grids = length(args) >= 2 ? [Tuple(parse.(Int, split(a, ","))) for a in args[2:end]] :
        [(128, 128, 128), (512, 256, 256)]
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)
P = Honghu.Problems
const SCHEME = MHD ? "PLM(VanLeer) LLFMHD SSPRK2" : "PLM(VanLeer) LLF SSPRK2"
# The `test` of the JSON records: the name of the script that runs each case
# (`linear_wave_mhd_gpu.jl` runs this one with `--mhd`).
const TEST = MHD ? "linear_wave_mhd" : "linear_wave"
wave(nx, ny, nz; kw...) = first(P.linear_wave(; nx, ny, nz, mhd=MHD, reconstruction=PLM(VanLeer()),
                                              riemann=MHD ? LLFMHD() : LLF(), integrator=SSPRK2(),
                                              cfl=0.3, kw...))

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads(), "   ",
        MHD ? "MHD" : "hydrodynamics")

# --- agreement ---------------------------------------------------------------
# The largest difference of any variable (and with MHD of any field component) over
# its scale, after NAGREE steps on each.
function agreement(name, mk; scheme=SCHEME)
    cpu = mk()
    dev = Honghu.on_backend(mk(), gpu)
    for _ in 1:NAGREE
        step!(cpu)
        step!(dev)
    end
    host = Honghu.on_backend(dev, Honghu.CPUThreads())
    a, b = host.U, cpu.U
    w = maximum(maximum(abs, a[v, :, :, :] .- b[v, :, :, :]) / maximum(abs, b[v, :, :, :])
                for v in axes(b, 1))
    same = a == b
    if MHD
        for d in 1:3
            w = max(w, maximum(abs, host.B[d] .- cpu.B[d]) / max(maximum(abs, cpu.B[d]), eps()))
            same &= host.B[d] == cpu.B[d]
        end
        @printf("%s: max |div b| %.2e on the GPU\n", name, maximum(abs, Honghu.divergence_b(dev)))
    end
    @printf("%s, %d steps: identical %s, max diff / scale %.2e, t = %.6e vs %.6e\n",
            name, NAGREE, same, w, dev.t, cpu.t)
    record!(; test=TEST, kind="agreement", grid=name, scheme, steps=NAGREE,
            mzcps=nothing, bit_identical=same, max_rel_diff=w, tolerance=TOL)
    return w
end

function mhd_blast()
    sim = Simulation(; n=(32, 24, 16), mhd=true, boundaries=Boundaries(Outflow()),
                     reconstruction=PLM())
    set_initial_conditions!(sim; vector_potential=(x, y, z) -> (0.1sinpi(2y), 0.05cospi(2z), 0.1sinpi(2x))) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2
        (rho=1.0 + 0.3x, vx=0.2, vz=-0.1, p=r2 < 0.04 ? 10.0 : 0.1, bx=0.5, by=0.2)
    end
    return sim
end

worst = agreement("64x32x32", () -> wave(64, 32, 32))
if MHD
    worst = max(worst, agreement("64x32x32 PPM HLLD",
                                 () -> wave(64, 32, 32; reconstruction=PPM(), riemann=HLLD());
                                 scheme="PPM HLLD SSPRK2"))
    worst = max(worst, agreement("outflow blast 32x24x16", mhd_blast;
                                 scheme="PLM(MC) HLLD SSPRK2, outflow"))
end

# --- throughput --------------------------------------------------------------
healthy = true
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
    # reduced on the device: no copy of the state to the host
    finite = isfinite(dev.t) && all(isfinite, dev.U) && (!MHD || all(d -> all(isfinite, dev.B[d]), 1:3))
    global healthy &= finite
    @printf("%dx%dx%d, %d steps: %.4f s per step, %.1f Mzcps, floors %d, finite %s, t = %.6e\n",
            nx, ny, nz, nsteps, t / nsteps, nx * ny * nz * nsteps / t / 1e6, nrepaired(dev), finite, dev.t)
    record!(; test=TEST, kind="throughput", grid="$(nx)x$(ny)x$(nz)", scheme=SCHEME,
            steps=nsteps, mzcps=nx * ny * nz * nsteps / t / 1e6, s_per_step=t / nsteps,
            floors=nrepaired(dev), finite)
    dev = nothing
    GC.gc()
end
println(worst <= TOL ? "GPU AGREES WITH CPU" : "GPU DIFFERS FROM CPU")
healthy || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS")
exit(worst <= TOL && healthy ? 0 : 1)
