#!/usr/bin/env julia
#
# The Boris corrections of MHD on an AMD GPU: whole steps on the device against the CPU,
# then the device's throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/boris_gpu.jl [n] [steps] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# The problem is a low-beta blast (beta = 0.02 outside the blast): a uniform field along a
# diagonal with v_A = 1 in gas of density 1 +- 0.5, a hot sphere at the centre, outflow
# boundaries, PPM with HLLD, and the reduced speed c_B0 = 0.3, so that rho_A > 0 in most
# cells and every Boris kernel is at work (the inertia of the step over the ghosts too, the
# two-inertia HLLD, the stage update in the Boris variables, the step's bound).
#
# First a 32^3 blast runs 500 steps on the CPU (`CPUThreads`) and 500 on the GPU
# (`on_backend(sim, KABackend(ROCBackend()))`), each taking its own time step, once with
# each correction (`GlobalBoris`, `AdaptiveBoris`, `RempelBoris`), and the states are
# compared variable by variable, the largest difference over the largest `|value|` of that
# variable (the face field too); the script exits non-zero past `TOL = 1e-10`. The kernels
# are the CPU's, so the states have so far been identical to the bit. Then an `n^3`
# blast (default 256) with `AdaptiveBoris` is stepped `steps` times (default 500) on the GPU
# after two warm-up steps, and the throughput printed in Mcell-updates per second; the same
# blast without a correction (ideal MHD, a step of its own rule) is timed beside it, so the
# cost of the correction shows. The states must then still be finite.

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
const TOL = 1e-10    # the largest relative difference the agreement check accepts
const CB0 = 0.3      # the reduced speed, below v_A = 1 and the fast speed of the blast
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads())

function low_beta_blast(n, boris; kw...)
    sim = Simulation(; n=(n, n, n), mhd=true, boris, reconstruction=PPM(), riemann=HLLD(),
                     boundaries=Boundaries(Outflow()), kw...)
    b0 = 1 / sqrt(3)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2
        (rho=1.0 + 0.5sinpi(2x) * sinpi(2y), p=r2 < 0.01 ? 1.0 : 0.01, bx=b0, by=b0, bz=b0)
    end
    return sim
end

schemestr(sim) = join((nameof(typeof(x)) for x in (sim.reconstruction, sim.riemann, sim.integrator)), " ") *
                 " " * (sim.boris === nothing ? "ideal" : string(nameof(typeof(sim.boris))))

# --- agreement ---------------------------------------------------------------
agree = true
for boris in (GlobalBoris(CB0), AdaptiveBoris(CB0), RempelBoris(CB0))
    # the CPU keeps subnormals as the GPU does, so that a flushed 1e-310 hides no real difference
    cpu = low_beta_blast(32, boris; flush_subnormals=false)
    dev = Honghu.on_backend(cpu, gpu)
    for _ in 1:NAGREE
        step!(cpu)
        step!(dev)
    end
    a, b = Array(dev.U), cpu.U
    same = a == b && all(d -> Array(dev.B[d]) == cpu.B[d], 1:3)
    worst = maximum(maximum(abs, a[v, :, :, :] .- b[v, :, :, :]) / maximum(abs, b[v, :, :, :])
                    for v in axes(b, 1))
    worst = max(worst, maximum(maximum(abs, Array(dev.B[d]) .- cpu.B[d]) / maximum(abs, cpu.B[d])
                               for d in 1:3))
    gmax = maximum(1 .+ cpu.mw.rhoA[1, :, :, :] ./ cpu.U[Honghu.IRHO, :, :, :])
    @printf("32^3 %s, %d steps: identical %s, max diff / scale %.2e, t = %.6e vs %.6e, max gamma_A %.3g\n",
            nameof(typeof(boris)), NAGREE, same, worst, dev.t, cpu.t, gmax)
    record!(; test="boris", kind="agreement", grid="32^3", scheme=schemestr(cpu), steps=NAGREE,
            mzcps=nothing, bit_identical=same, max_rel_diff=worst, tolerance=TOL)
    global agree &= worst <= TOL   # NaN fails
end

# --- throughput --------------------------------------------------------------
finite_all = true
for boris in (AdaptiveBoris(CB0), nothing)
    dev = Honghu.on_backend(low_beta_blast(n, boris), gpu)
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
    finite = isfinite(dev.t) && all(isfinite, dev.U) && all(d -> all(isfinite, dev.B[d]), 1:3)   # reduced on the device
    @printf("%d^3 %s, %d steps: %.4f s per step, %.1f Mcell-updates/s, floors %d, finite %s, t = %.6e\n",
            n, boris === nothing ? "ideal MHD" : nameof(typeof(boris)), nsteps, t / nsteps,
            n^3 * nsteps / t / 1e6, nrepaired(dev), finite, dev.t)
    record!(; test="boris", kind="throughput", grid="$(n)^3", scheme=schemestr(dev), steps=nsteps,
            mzcps=n^3 * nsteps / t / 1e6, s_per_step=t / nsteps, floors=nrepaired(dev), finite)
    global finite_all &= finite
    finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS")
end
println(agree ? "GPU AGREES WITH CPU" : "GPU DIFFERS FROM CPU")
exit(agree && finite_all ? 0 : 1)
