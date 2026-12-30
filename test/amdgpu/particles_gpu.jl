#!/usr/bin/env julia
#
# Gravitating particles in a self-gravitating gas on a GPU, or on the CPU: whole
# steps on the device path against `CPUThreads`, then the throughput with and without
# particles. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/particles_gpu.jl [steps] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# Agreement, the same steps on `CPUThreads` and on the device, each taking its own time
# step: Quokka's
# spherical collapse at 32^3 with 1000 `Gravitating` particles inside the sphere, a
# fifth of the gas's mass, moving at random, and eight fast ones near the walls, moving
# out. Halfway, 100 more particles are added on both, and every tenth particle is removed
# (`remove_particles!`, through the device branch of `_edit_on_host!`). The two runs must
# take the same number of Poisson solves: the device redeposits only when a particle has
# changed, and a deposit redone for nothing would, by the order of its atomic adds, miss
# the density cache and cost a solve. The cases differ in the boundaries:
#
#   - `periodic`, NAGREE steps (500 on the GPU, 100 on the CPU): the multigrid, particles wrapping across the faces;
#   - `outflow`, 100 steps: isolated gravity by the default solver, an FFT, and outflow faces, where
#     the eight fast particles, started 0.001 from the faces, leave within about 20 steps
#     and are removed on the device. 100 steps, not 500: the removal, the one kernel
#     this case adds, is over by step 20. Reflecting
#     walls, which `test/test_portable.jl` covers, would add minutes for no kernel of
#     their own.
#
# Before stepping, the script checks on the GPU that the device simulation's particle
# vectors and particle mesh (`pm.rhop`, `pm.deposited`) are device arrays, not host ones
# that a kernel on the CPU backend would also accept. On the CPU there is no such check:
# KernelAbstractions' CPU backend holds them in host `Array`s by design.
#
# The device deposits the particles' mass with atomic adds, in an order of its own, and
# the multigrid's norms are its own reductions: the potentials agree to the solver's
# tolerance, not to the bit. The multigrid's run therefore solves to `reltol = 1e-10,
# abstol = 0`, as `gravity_gpu.jl`'s; the FFT solves to round-off at any tolerance. In both the gas and the particles (positions, velocities, masses)
# must agree to 1e-10 of each variable's scale. The CPU keeps subnormals
# (`flush_subnormals = false`), as the device does.
#
# Then the throughput: the periodic collapse at 128^3 (64^3 on the CPU) with 0, 1000 and
# 100000 particles and the default tolerances, `steps` steps each (default 500 on the GPU,
# 100 on the CPU) after two warm-up steps,
# in Mcell-updates per second (interior cells times steps over the wall time); the
# solver is the default, an FFT for each density, so the differences are the particles'
# own passes. The state must
# then still be finite.

include(joinpath(@__DIR__, "common.jl"))
using Random

nsteps = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_steps()
const TOL = 1e-10
P = Honghu.Problems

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

const TIGHT = SelfGravity(G=1.0, reltol=1e-10, abstol=0.0, solver=:multigrid)
function cluster(n, bc; np=1000, gravity=SelfGravity(G=1.0), kw...)
    sim = P.spherical_collapse(; n, gravity, boundaries=Boundaries(bc),
                               particles=(Gravitating(),), kw...)[1]
    np > 0 && add_cluster!(sim, np)
    return sim
end

# the records of the multigrid keep the name they had before there was a choice of solver
schemeof(sim) = join((nameof(typeof(x)) for x in (sim.reconstruction, sim.riemann, sim.integrator)), " ") *
                (sim.gw.params.solver === :multigrid ? "" : " $(sim.gw.params.solver)")

ok = true
# --- agreement ---------------------------------------------------------------
function cluster_at(n, bc, e; kw...)
    sim = cluster(n, bc; np=0, kw...)
    return add_cluster!(sim, 1000; e)
end
const PCOMPS = (:x, :y, :z, :vx, :vy, :vz, :mass)
# halfway, 100 more particles on both, and every tenth removed
function edit_halfway(nst)
    return (step, cpu, dev) -> begin
        step == nst ÷ 2 || return
        add_cluster!(cpu, 100; seed=2, fast=false)
        add_cluster!(dev, 100; seed=2, fast=false)
        for s in (cpu, dev)
            ps = s.particles.gravitating
            remove_particles!(ps, [i % 10 != 0 for i in 1:length(ps)])   # keep nine in ten
        end
    end
end
# the fast particles of `outflow` cross 0.001 in about 20 steps; the 10 of `--fast` start
# them ten times closer, so that they still leave
# the default solver, an FFT every step with particles, and the multigrid
for (name, bc, nst, e, gravity) in (("periodic", Periodic(), NAGREE, 0.59, TIGHT),
                                    ("outflow", Outflow(), agreement_steps(100), FAST ? 0.5999 : 0.599, SelfGravity(G=1.0)))
    mk = () -> cluster_at(32, bc, e; gravity, flush_subnormals=false)
    if ON_GPU
        dev = Honghu.on_backend(mk(), DEVICE)
        pd = dev.particles.gravitating
        ondev = all(c -> !(getproperty(pd, c) isa Array), Honghu.components(pd)) &&
                !(dev.gw.pm.rhop isa Array) && !(dev.gw.pm.deposited isa Array)
        ondev || println("THE DEVICE SIMULATION HOLDS HOST ARRAYS ($name)")
        global ok &= ondev
        dev = nothing
    end
    cpu, dev, tc, tg = run_pair(mk; nsteps=nst, after=edit_halfway(nst))
    host = host_sim(dev)
    worst, gas_same = state_diff(host, cpu)
    pa, pb = host.particles.gravitating, cpu.particles.gravitating
    same_count = length(pa) == length(pb)
    pworst = same_count ? maximum(reldiff(getproperty(pa, c), getproperty(pb, c)) for c in PCOMPS) : Inf
    bit = gas_same && same_count && all(c -> getproperty(pa, c) == getproperty(pb, c), PCOMPS)
    @printf("%-10s 32^3, %d steps, %d particles (%d lost): identical %s, max diff / scale gas %.2e particles %.2e, t = %.6e vs %.6e, solves %d vs %d, CPU %.1f s, %s %.1f s\n",
            name, nst, length(pb), cpu.diag.particles_lost, bit, worst, pworst, dev.t, cpu.t,
            dev.diag.gravity_solves, cpu.diag.gravity_solves, tc, DEVICE_LABEL, tg)
    same_count || println("PARTICLE COUNTS DIFFER: DEVICE $(length(pa)), CPU $(length(pb))")
    # the device path redeposits only when a particle has changed, on any backend: a
    # deposit redone for nothing would miss the density cache and cost a solve
    same_solves = dev.diag.gravity_solves == cpu.diag.gravity_solves
    same_solves || println("POISSON SOLVES DIFFER: DEVICE $(dev.diag.gravity_solves), CPU $(cpu.diag.gravity_solves)")
    global ok &= same_solves
    if name == "outflow" &&cpu.diag.particles_lost != 8
        println("THE FAST PARTICLES DID NOT LEAVE: the case tests nothing")
        global ok = false
    end
    global ok &= record_agreement!("particles", "32^3", "$name 1000 particles " * schemeof(cpu), nst, bit,
                                   max(worst, pworst), TOL)
end

# --- throughput --------------------------------------------------------------
n = throughput_grid(gpu=128, cpu=64)
for np in (0, 1000, 100_000)
    dev = device_sim(() -> cluster(n, Periodic(); np))
    scheme = "periodic $np particles " * schemeof(dev)
    step!(dev)
    step!(dev)
    synchronize()
    s0, c0 = dev.diag.gravity_solves, dev.diag.gravity_cycles
    t = timed_steps!(dev, nsteps; warmup=0)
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
    dev = nothing
    GC.gc()
end
println(ok ? "$DEVICE_LABEL AGREES WITH CPU" : "$DEVICE_LABEL DIFFERS FROM CPU OR A RUN IS NOT FINITE")
exit(ok ? 0 : 1)
