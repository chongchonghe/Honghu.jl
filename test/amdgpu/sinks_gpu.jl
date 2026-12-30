#!/usr/bin/env julia
#
# Sink particles in a collapsing, self-gravitating gas on a GPU, or on the CPU: whole
# steps on the device path against `CPUThreads`, then the throughput with sinks. Not part
# of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/sinks_gpu.jl [steps] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# The collapse: Quokka's spherical collapse (a sphere of radius 0.5 and mean density 10
# in the box [-0.6, 0.6]^3, reflecting walls, isolated gravity, G = 1,
# gamma = 5/3), PLM, its density perturbed by 30% with six plane waves of random
# direction and phase (fixed seed), so that it has no symmetry, and so no ties for a
# sink to break by round-off, and at a pressure of 1, so that the Jeans density at 32^3,
# 14, is just above the densest clumps: nearly all the sinks form in the first few steps
# (16 to 18 by step 100 with hydro, 11 with MHD), and they accrete from then on.
# `Sink()` (r_acc = 3, Gaussian kernel, formation from the start).
#
# Agreement, each case 100 steps on `CPUThreads` and as many on the device, each taking
# its own time step, at 32^3:
#
#   - `hydro`: HLLC, reflecting walls, the default solver (an FFT);
#   - `mhd`: HLLD with a uniform field (`b_x = 0.3`, beta ~ 20), outflow faces, the
#     uniform kernel and `max_alfven_speed = 3`, the multigrid with James's method.
#
# On the device the requests of overlapping zones add atomically and the sums over each
# zone are the device's reductions, each in an order of its own, and the multigrid's
# norms are its own reductions: the sinks and the gas agree to round-off and to the
# solver's tolerance, not to the bit. The multigrid's run therefore solves to `reltol = 1e-10,
# abstol = 0` (the FFT solves to round-off at any tolerance), and the gas and the sinks (count, positions, velocities, masses) must
# agree to 1e-10 of each variable's scale. The CPU keeps subnormals
# (`flush_subnormals = false`), as the device does.
#
# Then the throughput: the hydro collapse at 128^3 (64^3 on the CPU) with the default
# tolerances, with no sinks to start with and with 1000 sinks placed in the sphere (mass
# 1e-4 each, at rest), `steps` steps each (default 500 on the GPU, 100 on the CPU) after
# two warm-up steps, in Mcell-updates per second, with the Poisson solves (the
# default solver, an FFT for every density with particles), and
# the time of the sinks' own step alone (`sink_step!` with the run's time step, 20 times).
# The state must then still be finite.

include(joinpath(@__DIR__, "common.jl"))
using Random

nsteps = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_steps()
# 100 steps on both backends, not `NAGREE`: the CPU reference of the tight solve is costly,
# and by step 100 sinks have formed and grown in both cases. `--fast` takes 50 with MHD,
# not 10: the transverse field starts at zero, and while it is still 1e-5 of `b_x` the
# round-off of `b_x` is 1e-10 of its scale, which would test nothing but that ratio.
sink_steps(mhd) = agreement_steps(100; fast=mhd ? 50 : FAST_STEPS)
const TOL = 1e-10

function collapse(n; mhd=false, sink=Sink(), gravity=SelfGravity(G=1.0), bc=Reflecting(), kw...)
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

# the records of the multigrid keep the name they had before there was a choice of solver
schemeof(sim) = join((nameof(typeof(x)) for x in (sim.reconstruction, sim.riemann, sim.integrator)), " ") *
                (sim.gw.params.solver === :multigrid ? "" : " $(sim.gw.params.solver)")

const COMPS = (:x, :y, :z, :vx, :vy, :vz, :mass, :mdot, :Lx, :Ly, :Lz)
agrees = true
# --- agreement ---------------------------------------------------------------
# the default solver, an FFT every step with sinks, and the multigrid
for (name, mhd, bc, sink, gravity) in (("hydro", false, Reflecting(), Sink(), SelfGravity(G=1.0)),
                                       ("mhd", true, Outflow(), Sink(kernel=:uniform, max_alfven_speed=3.0),
                                        SelfGravity(G=1.0, reltol=1e-10, abstol=0.0, solver=:multigrid)))
    nst = sink_steps(mhd)
    cpu, dev, tc, tg = run_pair(() -> collapse(32; mhd, bc, sink, gravity, flush_subnormals=false); nsteps=nst)
    host = host_sim(dev)
    worst, gas_same = state_diff(host, cpu)
    pa, pb = host.particles.sink, cpu.particles.sink
    same_count = length(pa) == length(pb)
    sworst = same_count ? maximum(reldiff(getproperty(pa, c), getproperty(pb, c)) for c in COMPS) : Inf
    bit = gas_same && same_count && all(c -> getproperty(pa, c) == getproperty(pb, c), COMPS)
    @printf("%-6s 32^3, %d steps: sinks %d vs %d (formed %d vs %d), accreted %.6e vs %.6e, identical %s, max diff / scale gas %.2e sinks %.2e, t = %.6e vs %.6e, solves %d vs %d, CPU %.1f s, %s %.1f s\n",
            name, nst, length(pa), length(pb), dev.diag.sinks_formed, cpu.diag.sinks_formed,
            dev.diag.mass_accreted, cpu.diag.mass_accreted, bit, worst, sworst, dev.t, cpu.t,
            dev.diag.gravity_solves, cpu.diag.gravity_solves, tc, DEVICE_LABEL, tg)
    same_count || println("SINK COUNTS DIFFER: DEVICE $(length(pa)), CPU $(length(pb))")
    length(pb) > 0 || println("NO SINK FORMED: the case tests nothing")
    global agrees &= length(pb) > 0
    global agrees &= record_agreement!("sinks", "32^3", "collapse $name " * schemeof(cpu), nst, bit,
                                       max(worst, sworst), TOL; sinks=length(pb))
end

# --- throughput --------------------------------------------------------------
n = throughput_grid(gpu=128, cpu=64)
finite = true
for np in (0, 1000)
    dev = device_sim() do
        sim = collapse(n; BUILD_KW...)
        np > 0 && add_sinks!(sim, np)
        return sim
    end
    scheme = "collapse $np sinks " * schemeof(dev)
    step!(dev)
    step!(dev)
    synchronize()
    s0, c0 = dev.diag.gravity_solves, dev.diag.gravity_cycles
    t = timed_steps!(dev, nsteps; warmup=0)
    solves = dev.diag.gravity_solves - s0
    cycles = (dev.diag.gravity_cycles - c0) / max(solves, 1)
    # the sinks' own step, alone, with the run's time step, on the state the run left
    dt = Honghu.timestep(dev)
    Honghu.sink_step!(dev, dt)
    synchronize()
    ts = @elapsed (for _ in 1:20; Honghu.sink_step!(dev, dt); end; synchronize())
    ps = dev.particles.sink
    fin = isfinite(dev.t) && all(isfinite, dev.U) &&
          all(c -> all(isfinite, getproperty(ps, c)), COMPS)
    @printf("collapse %d^3, %4d sinks at the start, %4d at the end, %d steps: %.4f s per step, %.1f Mcell-updates/s, %d solves, %.1f V-cycles per solve, sink step %.2f ms, finite %s, t = %.6e\n",
            n, np, length(ps), nsteps, t / nsteps, n^3 * nsteps / t / 1e6, solves, cycles,
            ts / 20 * 1e3, fin, dev.t)
    record!(; test="sinks", kind="throughput", grid="$(n)^3", scheme, steps=nsteps,
            mzcps=n^3 * nsteps / t / 1e6, s_per_step=t / nsteps, sink_step_ms=ts / 20 * 1e3,
            sinks=length(ps), solves, vcycles_per_solve=cycles, finite=fin)
    fin || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS ($np sinks)")
    global finite &= fin
    dev = nothing
    GC.gc()
end
finish(agrees, finite, nsteps)
