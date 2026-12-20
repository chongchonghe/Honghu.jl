#!/usr/bin/env julia
#
# Sink particles in a collapsing, self-gravitating gas on an AMD GPU: whole steps on
# the device against the CPU, then the device's throughput with sinks. Not part of the
# test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/sinks_gpu.jl [steps] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# The collapse: Quokka's spherical collapse (a sphere of radius 0.5 and mean density 10
# in the box [-0.6, 0.6]^3, reflecting walls, isolated gravity by James's method, G = 1,
# gamma = 5/3), PLM, its density perturbed by 30% with six plane waves of random
# direction and phase (fixed seed), so that it has no symmetry, and so no ties for a
# sink to break by round-off, and at a pressure of 1, so that the Jeans density at 32^3,
# 14, is just above the densest clumps: a few form sinks in the first steps, and more
# form as the sphere contracts (16 to 18 by step 100 with hydro, 11 with MHD), all
# of them accreting.
# `Sink()` (r_acc = 3, Gaussian kernel, formation from the start).
#
# Agreement, each case `NAGREE` steps on the CPU (`CPUThreads`) and on the GPU
# (`on_backend(sim, KABackend(ROCBackend()))`), each taking its own time step, at 32^3:
#
#   - `hydro`: HLLC, reflecting walls;
#   - `mhd`: HLLD with a uniform field (`b_x = 0.3`, beta ~ 20), outflow faces, the
#     uniform kernel and `max_alfven_speed = 3`.
#
# On the device the requests of overlapping zones add atomically and the sums over each
# zone are the device's reductions, each in an order of its own, and the multigrid's
# norms are its own reductions: the sinks and the gas agree to round-off and to the
# solver's tolerance, not to the bit. The runs therefore solve to `reltol = 1e-10,
# abstol = 0`, and the gas and the sinks (count, positions, velocities, masses) must
# agree to 1e-10 of each variable's scale. The CPU keeps subnormals
# (`flush_subnormals = false`), as the device does.
#
# Then the throughput: the hydro collapse at 128^3 with the default tolerances, with
# no sinks to start with and with 1000 sinks placed in the sphere (mass 1e-4 each, at
# rest), `steps` steps each (default 500) after two warm-up steps, in Mcell-updates per
# second, with the Poisson solves and their V-cycles (with particles the solver starts
# cold, `warm_start = :auto`, so a solve takes about 11 V-cycles with isolated
# boundaries: the step's cost is mostly gravity's), and the time of the sinks' own step
# alone (`sink_step!` with the run's time step, 20 times). The state must then still be
# finite.

using Honghu, AMDGPU, KernelAbstractions, Printf, Random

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
nsteps = length(args) >= 1 ? parse(Int, args[1]) : 500
# 100 steps, not 500: the CPU reference of the tight solve costs about 0.8 s a step, and
# by step 100 sinks have formed and grown in both cases.
const NAGREE = 100
const TOL = 1e-10
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads(),
        "   ROCm: ", get(ENV, "ROCM_VERSION", "?"))

function collapse(n; mhd=false, sink=Sink(), tight=true, bc=Reflecting(), kw...)
    gravity = tight ? SelfGravity(G=1.0, reltol=1e-10, abstol=0.0) : SelfGravity(G=1.0)
    sim = Simulation(; n=(n, n, n), xlo=(-0.6, -0.6, -0.6), xhi=(0.6, 0.6, 0.6), mhd,
                     riemann=mhd ? HLLD() : HLLC(), reconstruction=PLM(),
                     eos=IdealGas(gamma=5 / 3), boundaries=Boundaries(bc), gravity,
                     cfl=0.25, particles=(sink,), kw...)
    rng = Random.Xoshiro(3)
    modes = [(2pi .* rand(rng, 3) .+ 1, 2pi * rand(rng)) for _ in 1:6]
    set_initial_conditions!(sim) do x, y, z
        r = sqrt(x^2 + y^2 + z^2)
        f = sum(sin(k[1] * 5x + k[2] * 5y + k[3] * 5z + ph) for (k, ph) in modes) / 6
        merge((rho=max(1e-3, 10 * (1 + 0.3f) * (tanh((0.5 - r) / 0.025) + 1) / 2), p=1.0),
              mhd ? (bx=0.3, by=0.0, bz=0.0) : (;))
    end
    return sim
end

# `np` sinks of mass 1e-4 at rest, uniform in the sphere of radius 0.4
function add_sinks!(sim, np; seed=1)
    rng = Random.Xoshiro(seed)
    r = 0.4 .* cbrt.(rand(rng, np))
    u = 2 .* rand(rng, np) .- 1
    phi = 2pi .* rand(rng, np)
    s = sqrt.(1 .- u .^ 2)
    add_particles!(sim, :sink; x=r .* s .* cos.(phi), y=r .* s .* sin.(phi), z=r .* u,
                   mass=fill(1e-4, np))
    return sim
end

schemeof(sim) = join((nameof(typeof(x)) for x in (sim.reconstruction, sim.riemann, sim.integrator)), " ")
reldiff(a, b) = (s = maximum(abs, b; init=0.0); s == 0 ? maximum(abs, a; init=0.0) : maximum(abs, a .- b) / s)

const COMPS = (:x, :y, :z, :vx, :vy, :vz, :mass, :mdot, :Lx, :Ly, :Lz)
ok = true
# --- agreement ---------------------------------------------------------------
for (name, mhd, bc, sink) in (("hydro", false, Reflecting(), Sink()),
                              ("mhd", true, Outflow(), Sink(kernel=:uniform, max_alfven_speed=3.0)))
    cpu = collapse(32; mhd, bc, sink, flush_subnormals=false)
    dev = Honghu.on_backend(cpu, gpu)
    tc = tg = 0.0
    for _ in 1:NAGREE
        tc += @elapsed step!(cpu)
        tg += @elapsed (step!(dev); AMDGPU.synchronize())
    end
    a, b = Array(dev.U), cpu.U
    worst = maximum(reldiff(a[v, :, :, :], b[v, :, :, :]) for v in axes(b, 1))
    if mhd
        worst = max(worst, maximum(reldiff(Array(dev.B.b[d]), cpu.B.b[d]) for d in 1:3))
    end
    pa, pb = dev.particles.sink, cpu.particles.sink
    same_count = length(pa) == length(pb)
    sworst = same_count ? maximum(reldiff(Array(getproperty(pa, c)), getproperty(pb, c)) for c in COMPS) : Inf
    bit = a == b && same_count && all(c -> Array(getproperty(pa, c)) == getproperty(pb, c), COMPS)
    @printf("%-6s 32^3, %d steps: sinks %d vs %d (formed %d vs %d), accreted %.6e vs %.6e, identical %s, max diff / scale gas %.2e sinks %.2e, t = %.6e vs %.6e, solves %d vs %d, CPU %.1f s, GPU %.1f s\n",
            name, NAGREE, length(pa), length(pb), dev.diag.sinks_formed, cpu.diag.sinks_formed,
            dev.diag.mass_accreted, cpu.diag.mass_accreted, bit, worst, sworst, dev.t, cpu.t,
            dev.diag.gravity_solves, cpu.diag.gravity_solves, tc, tg)
    same_count || println("SINK COUNTS DIFFER: GPU $(length(pa)), CPU $(length(pb))")
    length(pb) > 0 || println("NO SINK FORMED: the case tests nothing")
    record!(; test="sinks", kind="agreement", grid="32^3", scheme="collapse $name " * schemeof(cpu),
            steps=NAGREE, mzcps=nothing, bit_identical=bit, max_rel_diff=max(worst, sworst),
            tolerance=TOL, sinks=length(pb))
    global ok &= length(pb) > 0 && isfinite(worst) && isfinite(sworst) && max(worst, sworst) <= TOL
end

# --- throughput --------------------------------------------------------------
n = 128
for np in (0, 1000)
    sim = collapse(n; tight=false)
    np > 0 && add_sinks!(sim, np)
    dev = Honghu.on_backend(sim, gpu)
    scheme = "collapse $np sinks " * schemeof(sim)
    sim = nothing
    GC.gc()
    step!(dev)
    step!(dev)
    AMDGPU.synchronize()
    s0, c0 = dev.diag.gravity_solves, dev.diag.gravity_cycles
    t = @elapsed begin
        for _ in 1:nsteps
            step!(dev)
        end
        AMDGPU.synchronize()
    end
    solves = dev.diag.gravity_solves - s0
    cycles = (dev.diag.gravity_cycles - c0) / max(solves, 1)
    # the sinks' own step, alone, with the run's time step, on the state the run left
    dt = Honghu.timestep(dev)
    Honghu.sink_step!(dev, dt)
    AMDGPU.synchronize()
    ts = @elapsed (for _ in 1:20; Honghu.sink_step!(dev, dt); end; AMDGPU.synchronize())
    ps = dev.particles.sink
    finite = isfinite(dev.t) && all(isfinite, dev.U) &&
             all(c -> all(isfinite, getproperty(ps, c)), COMPS)
    @printf("collapse %d^3, %4d sinks at the start, %4d at the end, %d steps: %.4f s per step, %.1f Mcell-updates/s, %d solves, %.1f V-cycles per solve, sink step %.2f ms, finite %s, t = %.6e\n",
            n, np, length(ps), nsteps, t / nsteps, n^3 * nsteps / t / 1e6, solves, cycles,
            ts / 20 * 1e3, finite, dev.t)
    record!(; test="sinks", kind="throughput", grid="$(n)^3", scheme, steps=nsteps,
            mzcps=n^3 * nsteps / t / 1e6, s_per_step=t / nsteps, sink_step_ms=ts / 20 * 1e3,
            sinks=length(ps), solves, vcycles_per_solve=cycles, finite)
    finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS ($np sinks)")
    global ok &= finite
end
println(ok ? "GPU AGREES WITH CPU" : "GPU DIFFERS FROM CPU OR A RUN IS NOT FINITE")
exit(ok ? 0 : 1)
