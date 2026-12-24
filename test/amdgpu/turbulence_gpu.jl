#!/usr/bin/env julia
#
# Turbulence driving on an AMD GPU: Quokka's driven box, whole steps on the device against
# the CPU, then the device's throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/turbulence_gpu.jl [n] [steps] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# The box is `turbulent_box`: gas of density 1 and sound speed 1 at rest in a periodic unit
# box, stirred by `TurbulentDriving` with Quokka's parameters (a paraboloid spectrum
# between k = 2 and 3, the natural mix, the amplitude adjusted towards a dispersion of
# 0.2); PPM, HLLC, SSP-RK2. `on_backend` moves the cached acceleration field, the mode
# tables and the coefficients to the device; the OU process runs on the host, and its
# coefficients are copied over at each new pattern. The pattern and the kick are cell
# kernels, and the dispersion and the mean the kick removes are device reductions, summed
# in the device's order. Three cases run 500 steps on the CPU (`CPUThreads`) and 500 on the
# GPU, each taking its own time step, with 100 patterns per turnover so that the run sees
# about 20 of them: the box at 32^3; at 32^3 compressive driving at Mach 2, its amplitude
# adjusted from the mass-weighted dispersion; and at 32x24x16 with a magnetic field (PLM,
# HLLD) and the adaptive Boris correction. The states (and the face field) are compared
# variable by variable, the largest difference over the largest `|value|` of that
# variable; the script exits non-zero past `TOL`. Then the box at `n^3` (default 256) is
# stepped `steps` times (default 500) on the GPU after two warm-up steps, the throughput
# printed in Mcell-updates per second (the state must still be finite), and a source call
# and a pattern evaluation timed alone; then the same box without driving, so that the two
# throughput records give the driving's share of a step on the device.

using Honghu, AMDGPU, KernelAbstractions, Printf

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
const NAGREE = 500
# The agreement asked of the device: the pattern and the kick are the CPU's arithmetic per
# cell, but the dispersion and the mean acceleration the kick removes are sums in the
# device's order, which differ from the CPU's in the last bits, and the flow is turbulent,
# which grows a difference. 1e-10 of each variable's scale is the project's margin.
const TOL = 1e-10
const TEST = "turbulence"
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads())

const P = Honghu.Problems
# no flush of subnormals: a GPU does not flush them, and the CPU reference must not either
box(nn; kw...) = P.turbulent_box(; n=nn, flush_subnormals=false, kw...)[1]
function box_mhd()
    sim = Simulation(; n=(32, 24, 16), xhi=(1.0, 0.75, 0.5), eos=IdealGas(gamma=1.001), mhd=true,
                     boris=AdaptiveBoris(2.0), reconstruction=PLM(), riemann=HLLD(),
                     boundaries=Boundaries(Periodic()), flush_subnormals=false,
                     turbulence=TurbulentDriving(velocity_dispersion=0.5, wavenumbers=(2, 3),
                                                 updates_per_turnover=100))
    set_initial_conditions!((x, y, z) -> (rho=1.0, p=1 / 1.001, bx=0.5), sim)
    return sim
end

schemename(s) = join((nameof(typeof(x)) for x in (s.reconstruction, s.riemann, s.integrator)), " ") *
                (Honghu.has_mhd(s) ? " MHD" : "") *
                (s.turbulence === nothing ? " no driving" :
                 @sprintf(" driven, Mach %g, weight %g, %s", s.turbulence.params.velocity_dispersion,
                          s.turbulence.params.solenoidal_weight, s.turbulence.params.dispersion_weighting))

# --- agreement ---------------------------------------------------------------
function agreement(grid, mk)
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
    if Honghu.has_mhd(cpu)
        for d in 1:3
            w = max(w, maximum(abs, host.B[d] .- cpu.B[d]) / max(maximum(abs, cpu.B[d]), floatmin()))
            same &= host.B[d] == cpu.B[d]
        end
    end
    patterns = dev.turbulence.step == cpu.turbulence.step
    da = maximum(abs.(dev.turbulence.amplitude ./ cpu.turbulence.amplitude .- 1))
    scheme = schemename(cpu)
    @printf("%s %s, %d steps: identical %s, max diff / scale %.2e, %d patterns (equal %s), amplitude rel diff %.1e, bias %.1e, t = %.6e vs %.6e\n",
            grid, scheme, NAGREE, same, w, cpu.turbulence.step, patterns, da,
            maximum(abs, dev.turbulence.bias), dev.t, cpu.t)
    record!(; test=TEST, kind="agreement", grid, scheme, steps=NAGREE, mzcps=nothing,
            bit_identical=same, max_rel_diff=w, tolerance=TOL, patterns_equal=patterns,
            amplitude_rel_diff=da)
    return isfinite(w) && patterns ? w : Inf
end

worst = max(agreement("32^3", () -> box(32; updates_per_turnover=100)),
            agreement("32^3", () -> box(32; velocity_dispersion=2.0, solenoidal_weight=0.0,
                                        dispersion_weighting=:mass, updates_per_turnover=100)),
            agreement("32x24x16", box_mhd))

# --- throughput --------------------------------------------------------------
# The box at n^3 with its driving, then the same gas without it. Each run takes its own
# time steps; the throughput is per cell update, so the two need not step alike.
function throughput(; driven)
    sim = if driven
        box(n; tile=nothing)
    else
        s = Simulation(; n=(n, n, n), eos=IdealGas(gamma=1.001), boundaries=Boundaries(Periodic()),
                       tile=nothing, flush_subnormals=false)
        # the driven box's state a few steps in would be fairer; a uniform sound wave keeps
        # the sweep's work the same without driving
        set_initial_conditions!((x, y, z) -> (rho=1.0, vx=0.2sinpi(2y), vy=0.2sinpi(2z),
                                              vz=0.2sinpi(2x), p=1 / 1.001), s)
        s
    end
    scheme = schemename(sim)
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
    finite = isfinite(dev.t) && all(isfinite, dev.U)
    mzcps = n^3 * nsteps / t / 1e6
    @printf("%d^3 %s, %d steps: %.4f s per step, %.1f Mcell-updates/s, floors %d, finite %s, t = %.6e\n",
            n, scheme, nsteps, t / nsteps, mzcps, nrepaired(dev), finite, dev.t)
    ts = tp = nothing
    if driven
        d = dev.turbulence
        @printf("  %d modes, %d patterns, dispersion %.4f\n", length(d.modes), d.step,
                sqrt(sum(abs2, velocity_dispersion(dev))))
        ncall = 100
        call() = turbulence_step!(dev, dev.t, dev.dt / 2)
        pattern() = (d.valid = false; turbulence_step!(dev, dev.t, 0.0))
        call()
        pattern()
        AMDGPU.synchronize()
        ts = @elapsed (for _ in 1:ncall; call(); end; AMDGPU.synchronize())
        tp = @elapsed (for _ in 1:10; pattern(); end; AMDGPU.synchronize())
        ts /= ncall
        tp = tp / 10 - ts
        finite &= all(isfinite, dev.U)
        @printf("  a source call: %.5f s (%.1f Mcell/s); a pattern evaluation: %.5f s (%.1f Mcell/s)\n",
                ts, n^3 / ts / 1e6, tp, n^3 / tp / 1e6)
    end
    record!(; test=TEST, kind="throughput", grid="$(n)^3", scheme, steps=nsteps, mzcps,
            s_per_step=t / nsteps, floors=nrepaired(dev), finite, source_s_per_call=ts,
            pattern_s=tp)
    return (; mzcps, finite)
end

with = throughput(; driven=true)
without = throughput(; driven=false)
finite = with.finite && without.finite
@printf("driving costs %.1f%% of a step at %d^3: %.1f Mcell-updates/s with it, %.1f without\n",
        100 * (1 - with.mzcps / without.mzcps), n, with.mzcps, without.mzcps)
println(worst <= TOL ? "GPU AGREES WITH CPU" : "GPU DIFFERS FROM CPU")
finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS")
exit(worst <= TOL && finite ? 0 : 1)
