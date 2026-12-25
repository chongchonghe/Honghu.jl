#!/usr/bin/env julia
#
# Self-gravity and a uniform external field on an AMD GPU, or on the CPU: whole steps on
# the device path against `CPUThreads`, then the throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/gravity_gpu.jl [steps] [--backend=auto|cpu|amdgpu] [--json=PATH]
#
# On a GPU, ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# Agreement, each case NAGREE steps (500 on the GPU, 100 on the CPU) on `CPUThreads` and
# on the device, each taking its own time step:
#
#   - `periodic`: Quokka's spherical collapse at 64^3 in a periodic box: the multigrid
#     with the mean of the right-hand side removed (a Jeans wave would not do: its
#     right-hand side passes through zero twice a period, where no relative tolerance
#     can be met above the round-off of the background density);
#   - `collapse`: the same collapse with its reflecting walls, so isolated gravity by
#     James's method (two multigrid solves, the boundary moments, the node potentials
#     and their interpolation);
#   - `mixed`: the collapse periodic along x and between reflecting walls along y and z
#     (multigrid, phi = 0 on the walls);
#   - `isolated2d`, `isolated1d`: a self-gravitating clump at 128^2 and on 256 cells with
#     outflow boundaries (James's method in 2D, the direct sum of the face charges with
#     ln r; in 1D the exact boundary values of one Dirichlet solve);
#   - `external`: the Sedov blast in a uniform field (0, 0, -1), with outflow boundaries.
#
# The multigrid's norms and the mean of a periodic right-hand side are the device's own
# reductions, which add in an order of their own: the potentials agree to the solver's
# tolerance, not to the bit, and the cycle count may differ. The agreement runs therefore
# solve to `reltol = 1e-10, abstol = 0`, five times the round-off floor of a 64^3 solve
# (the default, 1e-5, would let two correct answers differ by 1e-5 of the potential),
# and must agree to 1e-10 of each variable's scale; the external kick has no reduction.
# They keep subnormals on the CPU (`flush_subnormals = false`), as the device does;
# flushed, the two differ by 1e-158 of a scale. Then the throughput: on the GPU a 256^3
# Jeans wave, a 128^3 collapse and `sedov_gpu.jl`'s 256^3 Sedov blast with self-gravity
# added (on the CPU each at 64^3), each with the default tolerances and again without
# gravity (the baseline, no CPU reference), `steps` steps each (default 500 on the GPU, 100
# on the CPU) after two warm-up steps, in Mcell-updates per second,
# interior cells times steps over the wall time, each step a full SSP-RK2 step with its
# time step, its two gravity half-kicks and the solve of the closing one. The script ends
# with a table of the two rates, gravity's share of the step and the V-cycles per solve.
# The state must then still be finite.

include(joinpath(@__DIR__, "common.jl"))

nsteps = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_steps()
const TOL = 1e-10
P = Honghu.Problems
tight = SelfGravity(G=1.0, reltol=1e-10, abstol=0.0)

collapse(n; tol=true, kw...) = tol ? P.spherical_collapse(; n, gravity=tight, kw...)[1] :
                               P.spherical_collapse(; n, kw...)[1]
# a Gaussian clump at rest, its pressure a tenth of its density's, in an outflow box
function clump(n; kw...)
    sim = Simulation(; n, boundaries=Boundaries(Outflow()), reconstruction=PLM(), gravity=tight, kw...)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.45)^2 + (n[2] > 1 ? (y - 0.55)^2 : 0.0)
        rho = 1e-2 + exp(-r2 / 0.01)
        (rho=rho, p=0.1rho)
    end
    return sim
end
external(n; kw...) = P.sedov_blast(; n, reconstruction=PLM(), external_gravity=(0.0, 0.0, -1.0), kw...)[1]

schemeof(sim) = join((nameof(typeof(x)) for x in (sim.reconstruction, sim.riemann, sim.integrator)), " ")

ok = true
# --- agreement ---------------------------------------------------------------
# the CPU keeps subnormals, as the device does
for (name, mk) in (("periodic", () -> collapse(64; boundaries=Boundaries(Periodic()), flush_subnormals=false)),
                   ("collapse", () -> collapse(64; flush_subnormals=false)),
                   ("mixed", () -> collapse(64; flush_subnormals=false,
                                             boundaries=Boundaries(; x=(Periodic(), Periodic()),
                                                                   y=(Reflecting(), Reflecting())))),
                   ("isolated2d", () -> clump((128, 128, 1); flush_subnormals=false)),
                   ("isolated1d", () -> clump((256, 1, 1); flush_subnormals=false)),
                   ("external", () -> external(64; flush_subnormals=false)))
    cpu, dev, tc, tg = run_pair(mk; nsteps=NAGREE)
    host = host_sim(dev)
    worst, same = state_diff(host, cpu)
    phidiff = cpu.gw === nothing ? 0.0 :
              reldiff(Honghu.gravitational_potential(dev), Honghu.gravitational_potential(cpu))
    gs = join(filter(>(1), collect(cpu.grid.n)), "x")
    @printf("%-10s %s, %d steps: identical %s, max diff / scale %.2e (potential %.2e), t = %.6e vs %.6e, solves %d vs %d, cycles %d vs %d, CPU %.1f s, %s %.1f s\n",
            name, gs, NAGREE, same, worst, phidiff, dev.t, cpu.t, dev.diag.gravity_solves,
            cpu.diag.gravity_solves, dev.diag.gravity_cycles, cpu.diag.gravity_cycles, tc, DEVICE_LABEL, tg)
    global ok &= record_agreement!("gravity", gs == "64x64x64" ? "64^3" : gs, "$name " * schemeof(cpu),
                                   NAGREE, same, worst, TOL)
end

# --- throughput --------------------------------------------------------------
# Each problem runs twice, with self-gravity and without (`gravity = nothing`: the same
# initial state, boundaries, scheme and grid, but no solve and no kicks), so that the
# difference is what gravity costs. The Sedov blast is `sedov_gpu.jl`'s throughput run
# (PLM, 256^3, outflow boundaries) with self-gravity at G = 1 added, isolated as an
# outflow box is, so its "no gravity" partner lines up with that script's number.
function gravity_throughput(name, mk, n, withgravity)
    dev = device_sim(() -> mk(n, withgravity))
    scheme = "$name " * schemeof(dev) * (withgravity ? "" : " no gravity")
    step!(dev)
    step!(dev)
    synchronize()
    s0, c0 = dev.diag.gravity_solves, dev.diag.gravity_cycles
    t = timed_steps!(dev, nsteps; warmup=0)
    finite = isfinite(dev.t) && all(isfinite, dev.U)
    solves, cycles = dev.diag.gravity_solves - s0, dev.diag.gravity_cycles - c0
    cps = withgravity ? cycles / max(solves, 1) : nothing
    @printf("%-9s %-10s %d^3, %d steps: %.2f ms per step, %.1f Mcell-updates/s, %d solves, %s cycles per solve, finite %s, t = %.6e\n",
            name, withgravity ? "gravity" : "no gravity", n, nsteps, 1e3t / nsteps,
            n^3 * nsteps / t / 1e6, solves, cps === nothing ? "-" : @sprintf("%.1f", cps), finite, dev.t)
    record!(; test="gravity", kind="throughput", grid="$(n)^3", scheme, steps=nsteps,
            mzcps=n^3 * nsteps / t / 1e6, s_per_step=t / nsteps, ms_per_step=1e3t / nsteps,
            cycles_per_solve=cps, finite)
    finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS ($name)")
    global ok &= finite
    dev = nothing
    GC.gc()
    return t / nsteps, cps
end

g_or_not(sg, w) = w ? sg : nothing
cases = (("jeans", (n, w) -> P.jeans_wave(; n=(n, n, n), kJ_over_k=0.5, amplitude=1e-2,
                                          gravity=g_or_not(SelfGravity(G=3pi / 4), w))[1],
          throughput_grid(gpu=256, cpu=64)),
         ("collapse", (n, w) -> P.spherical_collapse(; n, gravity=g_or_not(SelfGravity(G=1.0), w))[1],
          throughput_grid(gpu=128, cpu=64)),
         ("sedov", (n, w) -> P.sedov_blast(; n, reconstruction=PLM(), BUILD_KW...,
                                           gravity=g_or_not(SelfGravity(G=1.0), w))[1],
          throughput_grid(gpu=256, cpu=64)))
summary = []
for (name, mk, n) in cases
    t0, _ = gravity_throughput(name, mk, n, false)
    t1, cps = gravity_throughput(name, mk, n, true)
    push!(summary, (name, n, n^3 / t0 / 1e6, n^3 / t1 / 1e6, 1 - t0 / t1, cps))
end
println("\n| problem | grid | Mzcps, no gravity | Mzcps, gravity | gravity's share of the step | V-cycles per solve |")
println("|:--|:--|--:|--:|--:|--:|")
for (name, n, m0, m1, share, cps) in summary
    @printf("| %s | %d^3 | %.1f | %.1f | %.0f%% | %.1f |\n", name, n, m0, m1, 100share, cps)
end

println(ok ? "$DEVICE_LABEL AGREES WITH CPU" : "$DEVICE_LABEL DIFFERS FROM CPU OR A RUN IS NOT FINITE")
exit(ok ? 0 : 1)
