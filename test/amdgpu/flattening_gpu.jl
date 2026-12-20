#!/usr/bin/env julia
#
# Shock flattening (`Simulation(flattening = true)`) on an AMD GPU: whole steps on the
# device against the CPU, then the device's throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/flattening_gpu.jl [n] [steps] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# Four cases run 500 steps on the CPU (`CPUThreads`) and 500 on the GPU (`on_backend(sim,
# KABackend(ROCBackend()))`), each taking its own time step, and the states are compared
# variable by variable, the largest difference over the largest `|value|` of that variable:
# the 64^3 Sedov blast with PPM and with PLM, and an MHD blast with outflow boundaries
# (32x24x16, PPM of the specific internal energy, HLLD), the settings of the Boris tests and
# of Quokka, and a 64^3 blast with two mass scalars. On the CPU the sweep flattens the face
# states in a pass of its own (`_flatten_cell!`); on the GPU the Riemann kernel flattens
# them as it reads them (`FaceStates` with `chi`), with the same arithmetic. The agreement
# runs set `flush_subnormals = false`: flattening makes subnormal numbers ahead of the
# blast, which the CPU flushes to zero by default and a device keeps, a difference of 1e-240
# of the scale after 500 steps that says nothing of the device's arithmetic; without it the
# two are the same to the bit. The script exits non-zero past 1e-10 of a variable's scale.
# Then an `n^3` Sedov blast with PPM and flattening (default 256) is stepped `steps` times
# (default 500) on the GPU after two warm-up steps, and the throughput printed in
# Mcell-updates per second; the state must then still be finite. `sedov_gpu.jl 256 500 PPM`
# is the same run without flattening.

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
const TOL = 1e-10    # the largest difference allowed, over each variable's scale
const TEST = "flattening"
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)
P = Honghu.Problems

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads())

scheme_of(sim) = join((nameof(typeof(x)) for x in (sim.reconstruction, sim.riemann, sim.integrator)), " ") *
                 " flattening"

# --- agreement ---------------------------------------------------------------
function agreement(name, mk; suffix="")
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
    if cpu.B !== nothing
        for d in 1:3
            w = max(w, maximum(abs, host.B[d] .- cpu.B[d]) / max(maximum(abs, cpu.B[d]), eps()))
            same &= host.B[d] == cpu.B[d]
        end
    end
    acted = minimum(cpu.hw.chi) < 1
    @printf("%s, %d steps: identical %s, max diff / scale %.2e, t = %.6e vs %.6e, flattening acted %s\n",
            name, NAGREE, same, w, dev.t, cpu.t, acted)
    record!(; test=TEST, kind="agreement", grid=name, scheme=scheme_of(cpu) * suffix, steps=NAGREE,
            mzcps=nothing, bit_identical=same, max_rel_diff=w, tolerance=TOL)
    return w
end

function mhd_blast()
    sim = Simulation(; n=(32, 24, 16), mhd=true, boundaries=Boundaries(Outflow()), riemann=HLLD(),
                     reconstruction=PPM(), reconstruct_eint=true, flattening=true, flush_subnormals=false)
    set_initial_conditions!(sim; vector_potential=(x, y, z) -> (0.1sinpi(2y), 0.05cospi(2z), 0.1sinpi(2x))) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2
        (rho=1.0 + 0.3x, vx=0.2, vz=-0.1, p=r2 < 0.04 ? 10.0 : 0.1, bx=0.5, by=0.2)
    end
    return sim
end

blast(recon) = P.sedov_blast(; n=64, reconstruction=recon, flattening=true, flush_subnormals=false)[1]
worst = agreement("64^3", () -> blast(PPM()))
worst = max(worst, agreement("64^3", () -> blast(PLM())))
worst = max(worst, agreement("MHD outflow blast 32x24x16", mhd_blast; suffix=" eint"))

# two mass scalars, which the Riemann kernel flattens with the gas (`_hydro_scalar_flux_cell!`)
function scalar_blast()
    sim = Simulation(; n=(64, 64, 64), nscalars=2, reconstruction=PPM(), flattening=true,
                     boundaries=Boundaries(Outflow()), flush_subnormals=false)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2
        (rho=1.0, p=r2 < 0.01 ? 10.0 : 0.1, X=(r2 < 0.01 ? 0.9 : 0.2, r2 < 0.01 ? 0.1 : 0.8))
    end
    return sim
end
worst = max(worst, agreement("64^3 outflow blast", scalar_blast; suffix=", two mass scalars"))

# --- throughput --------------------------------------------------------------
sim, _ = P.sedov_blast(; n, reconstruction=PPM(), flattening=true, tile=nothing)
scheme = scheme_of(sim)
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
@printf("%d^3 PPM flattening, %d steps: %.4f s per step, %.1f Mcell-updates/s, floors %d, finite %s, t = %.6e\n",
        n, nsteps, t / nsteps, n^3 * nsteps / t / 1e6, nrepaired(dev), finite, dev.t)
record!(; test=TEST, kind="throughput", grid="$(n)^3", scheme, steps=nsteps,
        mzcps=n^3 * nsteps / t / 1e6, s_per_step=t / nsteps, floors=nrepaired(dev), finite)
println(worst <= TOL ? "GPU AGREES WITH CPU" : "GPU DIFFERS FROM CPU")
finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS")
exit(worst <= TOL && finite ? 0 : 1)
