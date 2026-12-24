#!/usr/bin/env julia
#
# Gravitating particles in a self-gravitating gas on an AMD GPU: whole steps on the
# device against the CPU, then the device's throughput with and without particles. Not
# part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/particles_gpu.jl [steps] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# Agreement, the same steps on the CPU (`CPUThreads`) and on the GPU
# (`on_backend(sim, KABackend(ROCBackend()))`), each taking its own time step: Quokka's
# spherical collapse at 32^3 with 1000 `Gravitating` particles inside the sphere, a
# fifth of the gas's mass, moving at random, and eight fast ones near the walls, moving
# out. Halfway, 100 more particles are added on both, and every tenth particle is removed
# (`remove_particles!`, through the device branch of `_edit_on_host!`). The two runs must
# take the same number of Poisson solves: the device redeposits only when a particle has
# changed, and a deposit redone for nothing would, by the order of its atomic adds, miss
# the density cache and cost a solve. The cases differ in the boundaries:
#
#   - `periodic`, 500 steps: the multigrid, particles wrapping across the faces;
#   - `outflow`, 100 steps: isolated gravity by James's method, and outflow faces, where
#     the eight fast particles, started 0.001 from the faces, leave within about 20 steps
#     and are removed on the device. 100 steps, not 500: James's method on the CPU
#     costs 0.8 s a step at 32^3, and 500 steps took seven of the script's ten minutes
#     while the removal, the one kernel this case adds, is over by step 20. Reflecting
#     walls, which `test/test_portable.jl` covers, would add minutes for no kernel of
#     their own.
#
# Before stepping, the script checks that the device simulation's particle vectors and
# particle mesh (`pm.rhop`, `pm.deposited`) are device arrays, not host ones that a
# kernel on the CPU backend would also accept.
#
# The device deposits the particles' mass with atomic adds, in an order of its own, and
# the multigrid's norms are its own reductions: the potentials agree to the solver's
# tolerance, not to the bit. The runs therefore solve to `reltol = 1e-10, abstol = 0`,
# as `gravity_gpu.jl`'s, and the gas and the particles (positions, velocities, masses)
# must agree to 1e-10 of each variable's scale. The CPU keeps subnormals
# (`flush_subnormals = false`), as the device does.
#
# Then the throughput: the periodic collapse at 128^3 with 0, 1000 and 100000 particles
# and the default tolerances, `steps` steps each (default 500) after two warm-up steps,
# in Mcell-updates per second (interior cells times steps over the wall time); the
# differences come mostly from the V-cycles a cold-started solve takes for each density
# (printed), the particles' own passes costing about 1 ms of a 21 ms step. The state must
# then still be finite.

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
const NAGREE = 500
const TOL = 1e-10
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)
P = Honghu.Problems

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads(),
        "   ROCm: ", get(ENV, "ROCM_VERSION", "?"))

# `np` particles uniform in the sphere of radius 0.45, of total mass a fifth of the gas's
# sphere (10 x 4/3 pi 0.5^3), at random velocities of 0.5, and eight fast ones near the
# walls of the box [-0.6, 0.6]^3, moving out
function add_cluster!(sim, np; seed=1, fast=true, e=0.59)
    rng = Random.Xoshiro(seed)
    r = 0.45 .* cbrt.(rand(rng, np))
    u = 2 .* rand(rng, np) .- 1
    phi = 2pi .* rand(rng, np)
    s = sqrt.(1 .- u .^ 2)
    x, y, z = r .* s .* cos.(phi), r .* s .* sin.(phi), r .* u
    vx, vy, vz = (0.5 .* randn(rng, np) for _ in 1:3)
    if fast
        x = [x; e; -e; 0; 0; 0; 0; e; -e]
        y = [y; 0; 0; e; -e; 0; 0; e; -e]
        z = [z; 0; 0; 0; 0; e; -e; 0; 0]
        vx = [vx; 2; -2; 0; 0; 0; 0; 2; -2]
        vy = [vy; 0; 0; 2; -2; 0; 0; 2; -2]
        vz = [vz; 0; 0; 0; 0; 2; -2; 0; 0]
    end
    m = 0.2 * 10 * 4pi / 3 * 0.5^3 / np
    add_particles!(sim, :gravitating; x, y, z, vx, vy, vz, mass=fill(m, length(x)))
    return sim
end

function cluster(n, bc; np=1000, tight=true, kw...)
    gravity = tight ? SelfGravity(G=1.0, reltol=1e-10, abstol=0.0) : SelfGravity(G=1.0)
    sim = P.spherical_collapse(; n, gravity, boundaries=Boundaries(bc),
                               particles=(Gravitating(),), kw...)[1]
    np > 0 && add_cluster!(sim, np)
    return sim
end

schemeof(sim) = join((nameof(typeof(x)) for x in (sim.reconstruction, sim.riemann, sim.integrator)), " ")
reldiff(a, b) = (s = maximum(abs, b); s == 0 ? maximum(abs, a) : maximum(abs, a .- b) / s)

ok = true
# --- agreement ---------------------------------------------------------------
function cluster_at(n, bc, e; kw...)
    sim = cluster(n, bc; np=0, kw...)
    return add_cluster!(sim, 1000; e)
end
for (name, bc, nst, e) in (("periodic", Periodic(), NAGREE, 0.59), ("outflow", Outflow(), 100, 0.599))
    cpu = cluster_at(32, bc, e; flush_subnormals=false)
    dev = Honghu.on_backend(cpu, gpu)
    pd = dev.particles.gravitating
    ondev = all(c -> !(getproperty(pd, c) isa Array), Honghu.components(pd)) &&
            !(dev.gw.pm.rhop isa Array) && !(dev.gw.pm.deposited isa Array)
    ondev || println("THE DEVICE SIMULATION HOLDS HOST ARRAYS ($name)")
    global ok &= ondev
    tc = tg = 0.0
    for step in 1:nst
        tc += @elapsed step!(cpu)
        tg += @elapsed (step!(dev); AMDGPU.synchronize())
        if step == nst ÷ 2
            add_cluster!(cpu, 100; seed=2, fast=false)
            add_cluster!(dev, 100; seed=2, fast=false)
            for s in (cpu, dev)
                ps = s.particles.gravitating
                remove_particles!(ps, [i % 10 != 0 for i in 1:length(ps)])   # keep nine in ten
            end
        end
    end
    a, b = Array(dev.U), cpu.U
    worst = maximum(reldiff(a[v, :, :, :], b[v, :, :, :]) for v in axes(b, 1))
    pa, pb = dev.particles.gravitating, cpu.particles.gravitating
    same_count = length(pa) == length(pb)
    pworst = same_count ? maximum(reldiff(Array(getproperty(pa, c)), getproperty(pb, c))
                                  for c in (:x, :y, :z, :vx, :vy, :vz, :mass)) : Inf
    bit = a == b && same_count &&
          all(c -> Array(getproperty(pa, c)) == getproperty(pb, c), (:x, :y, :z, :vx, :vy, :vz, :mass))
    @printf("%-10s 32^3, %d steps, %d particles (%d lost): identical %s, max diff / scale gas %.2e particles %.2e, t = %.6e vs %.6e, solves %d vs %d, CPU %.1f s, GPU %.1f s\n",
            name, nst, length(pb), cpu.diag.particles_lost, bit, worst, pworst, dev.t, cpu.t,
            dev.diag.gravity_solves, cpu.diag.gravity_solves, tc, tg)
    same_count || println("PARTICLE COUNTS DIFFER: GPU $(length(pa)), CPU $(length(pb))")
    same_solves = dev.diag.gravity_solves == cpu.diag.gravity_solves
    same_solves || println("POISSON SOLVES DIFFER: GPU $(dev.diag.gravity_solves), CPU $(cpu.diag.gravity_solves)")
    global ok &= same_solves
    record!(; test="particles", kind="agreement", grid="32^3", scheme="$name 1000 particles " * schemeof(cpu),
            steps=nst, mzcps=nothing, bit_identical=bit, max_rel_diff=max(worst, pworst), tolerance=TOL)
    global ok &= isfinite(worst) && isfinite(pworst) && max(worst, pworst) <= TOL
end

# --- throughput --------------------------------------------------------------
n = 128
for np in (0, 1000, 100_000)
    sim = cluster(n, Periodic(); np, tight=false)
    dev = Honghu.on_backend(sim, gpu)
    scheme = "periodic $np particles " * schemeof(sim)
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
    finite = isfinite(dev.t) && all(isfinite, dev.U) &&
             all(c -> all(isfinite, getproperty(dev.particles.gravitating, c)), (:x, :y, :z, :vx, :vy, :vz))
    solves, cycles = dev.diag.gravity_solves - s0, dev.diag.gravity_cycles - c0
    @printf("%-8s %d^3, %6d particles, %d steps: %.4f s per step, %.1f Mcell-updates/s, %d solves, %.2f cycles per solve, finite %s, t = %.6e\n",
            "periodic", n, np, nsteps, t / nsteps, n^3 * nsteps / t / 1e6, solves, cycles / max(solves, 1),
            finite, dev.t)
    record!(; test="particles", kind="throughput", grid="$(n)^3", scheme, steps=nsteps,
            mzcps=n^3 * nsteps / t / 1e6, s_per_step=t / nsteps, finite)
    finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS ($np particles)")
    global ok &= finite
end
println(ok ? "GPU AGREES WITH CPU" : "GPU DIFFERS FROM CPU OR A RUN IS NOT FINITE")
exit(ok ? 0 : 1)
