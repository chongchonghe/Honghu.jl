#!/usr/bin/env julia
#
# Mass scalars, held boundaries and a user source of one cell on an AMD GPU: whole steps
# on the device against the CPU, then the device's throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/scalars_bcs_gpu.jl [n] [steps] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# Two cases, each first run 500 steps at 64^3 on the CPU (`CPUThreads`) and on the GPU
# (`on_backend(sim, KABackend(ROCBackend()))`), each taking its own time step, and compared
# variable by variable, the largest difference over the largest `|value|` of that variable;
# the script exits non-zero past 1e-10. Then each is stepped `steps` times (default 500)
# at `n^3` (default 256) on the GPU after two warm-up steps, and its throughput printed in
# Mcell-updates per second, the state then checked to be finite.
#
#   - `scalars`: the Sedov-like blast of `test_portable.jl` with two mass scalars on a
#     periodic box (PPM, HLLC, SSP-RK2): the scalar fluxes and the scalar floors.
#   - `held`: the same gas with two scalars, an inflow held at a constant state on the
#     low x face (`Fixed`), a state of position and time on the y faces (`FunctionBC`),
#     outflow on the high x face, reflecting walls along z, and a `CellSource` that kicks
#     the gas along -z and decays the first scalar.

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
const RTOL = 1e-10   # the agreement asked of the device, per variable's scale
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads(),
        "   ROCm: ", get(ENV, "ROCM_VERSION", "?"))

blast(x, y, z) = (r2 = (x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2;
                  (rho=1.0 + 0.2y, vx=0.2, p=r2 < 0.01 ? 10.0 : 0.6, X=(r2 < 0.01 ? 1.0 : 0.0, 0.5)))

# the y faces: a gas moving along y faster as time goes on, its density varying along x
held_y(x, y, z, t) = (1.0 + 0.1x, 0.0, 0.2 * (1 + t), 0.0, 1.5 + 0.02 * (1 + t)^2 / (1.0 + 0.1x),
                      0.3 * (1.0 + 0.1x), 0.7 * (1.0 + 0.1x))
kick_decay(u, x, y, z, t, dt, order) = (u[1], u[2], u[3], u[4] - u[1] * dt,
                                        u[5] - u[4] * dt + u[1] * dt^2 / 2,
                                        u[6] * (order == SourceForward ? 1 - dt : 1 - 2dt), u[7])

function make(case, m; flush_subnormals=true)
    if case == "scalars"
        sim = Simulation(; n=(m, m, m), nscalars=2, boundaries=Boundaries(Periodic()), tile=nothing,
                         flush_subnormals)
    else
        inflow = Fixed((1.0, 0.5, 0.0, 0.0, 1.5 + 0.125, 0.9, 0.1))
        b = Boundaries((inflow, Outflow()), (FunctionBC(held_y), FunctionBC(held_y)),
                       (Reflecting(), Reflecting()))
        sim = Simulation(; n=(m, m, m), nscalars=2, boundaries=b, tile=nothing,
                         strang_sources=CellSource(kick_decay), flush_subnormals)
    end
    set_initial_conditions!(blast, sim)
    return sim
end

ok = true
for case in ("scalars", "held")
    global ok
    # --- agreement -----------------------------------------------------------
    # the CPU keeps its subnormals for the comparison, as the device does: flushed to
    # zero (the default) they differ from the device's in momenta of order 1e-160
    cpu = make(case, 64; flush_subnormals=false)
    dev = Honghu.on_backend(cpu, gpu)
    cpu = make(case, 64; flush_subnormals=false)
    for _ in 1:NAGREE
        step!(cpu)
        step!(dev)
    end
    a, b = Array(dev.U), cpu.U
    worst = maximum(maximum(abs, a[v, :, :, :] .- b[v, :, :, :]) /
                    max(maximum(abs, b[v, :, :, :]), floatmin(Float64))
                    for v in axes(b, 1))
    @printf("%s, 64^3, %d steps: identical %s, max diff / scale %.2e, t = %.6e vs %.6e\n", case,
            NAGREE, a == b, worst, dev.t, cpu.t)
    scheme = join((nameof(typeof(x)) for x in (cpu.reconstruction, cpu.riemann, cpu.integrator)), " ") *
             (case == "scalars" ? " + 2 scalars" : " + 2 scalars, Fixed/FunctionBC/Reflecting, CellSource")
    record!(; test="scalars_bcs", kind="agreement", grid="64^3", scheme, steps=NAGREE,
            mzcps=nothing, bit_identical=a == b, max_rel_diff=worst, tolerance=RTOL)
    agree = worst <= RTOL
    ok &= agree

    # --- throughput ----------------------------------------------------------
    dev = Honghu.on_backend(make(case, n), gpu)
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
    @printf("%s, %d^3, %d steps: %.4f s per step, %.1f Mcell-updates/s, floors %d, finite %s\n",
            case, n, nsteps, t / nsteps, n^3 * nsteps / t / 1e6, nrepaired(dev), finite)
    record!(; test="scalars_bcs", kind="throughput", grid="$(n)^3", scheme, steps=nsteps,
            mzcps=n^3 * nsteps / t / 1e6, s_per_step=t / nsteps, floors=nrepaired(dev), finite)
    finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS ($case)")
    ok &= finite
    println(agree ? "GPU AGREES WITH CPU ($case)" : "GPU DIFFERS FROM CPU ($case)")
end
exit(ok ? 0 : 1)
