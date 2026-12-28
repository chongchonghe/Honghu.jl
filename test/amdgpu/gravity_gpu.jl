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
#   - `fft_periodic`, `fft_collapse`, `fft_mixed`: the first three with `solver = :fft`, the
#     device's transforms against FFTW's;
#   - `auto_collapse`: the collapse with `solver = :auto`, which keeps a potential over some
#     of the steps (its count of solves is printed);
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
#
# With `--courant` the script does something else, and checks nothing: what the default
# multigrid adds to the Jeans wave and the blast at a Courant number of 0.9, over `steps`
# steps, and at 0.4, over the same simulated time.

include(joinpath(@__DIR__, "common.jl"))
import FFTW                                    # the transforms of the CPU's side

const COURANT = "--courant" in ARGS_POS
args = filter(!=("--courant"), ARGS_POS)
nsteps = length(args) >= 1 ? parse(Int, args[1]) : throughput_steps()
const TOL = 1e-10
P = Honghu.Problems
tight = SelfGravity(G=1.0, reltol=1e-10, abstol=0.0)
fft = SelfGravity(G=1.0, solver=:fft)
# `:auto` at the default tolerance: whether a potential is kept is decided by a density, the
# same to round-off on both sides, so the two keep the same ones
auto = SelfGravity(G=1.0, solver=:auto)

collapse(n; gravity=tight, kw...) = P.spherical_collapse(; n, gravity, kw...)[1]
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

self_gravity(G, solver) = solver === nothing ? nothing : SelfGravity(; G, solver)
jeans(n, s; kw...) = P.jeans_wave(; n=(n, n, n), kJ_over_k=0.5, amplitude=1e-2,
                                  gravity=self_gravity(3pi / 4, s), kw...)[1]
sedov(n, s; kw...) = P.sedov_blast(; n, reconstruction=PLM(), BUILD_KW...,
                                   gravity=self_gravity(1.0, s), kw...)[1]

# --- the Courant number -------------------------------------------------------
if COURANT
    n = throughput_grid(gpu=256, cpu=64)
    for (name, mk) in (("jeans", jeans), ("sedov", sedov))
        tend = 0.0
        for cfl in (0.9, 0.4)
            total = Float64[]
            for solver in (nothing, :multigrid)
                dev = device_sim(() -> mk(n, solver; cfl))
                step!(dev)
                step!(dev)
                synchronize()
                s0, c0, n0 = dev.diag.gravity_solves, dev.diag.gravity_cycles, dev.step
                seconds = @elapsed begin
                    while cfl == 0.9 ? dev.step - n0 < nsteps : dev.t < tend
                        step!(dev)
                    end
                    synchronize()
                end
                cfl == 0.9 && (tend = dev.t)
                steps = dev.step - n0
                push!(total, seconds)
                solver === nothing ||
                    @printf("%s %d^3, cfl %.1f: %d steps to t = %.4e, %.2f V-cycles per solve, gravity %.2f ns per cell update, %.1f s in all\n",
                            name, n, cfl, steps, dev.t,
                            (dev.diag.gravity_cycles - c0) / (dev.diag.gravity_solves - s0),
                            1e9 * (total[2] - total[1]) / steps / n^3, total[2] - total[1])
                dev = nothing
                GC.gc()
            end
        end
    end
    exit()
end

ok = true
# --- agreement ---------------------------------------------------------------
# the CPU keeps subnormals, as the device does
for (name, mk) in (("periodic", () -> collapse(64; boundaries=Boundaries(Periodic()), flush_subnormals=false)),
                   ("collapse", () -> collapse(64; flush_subnormals=false)),
                   ("mixed", () -> collapse(64; flush_subnormals=false,
                                             boundaries=Boundaries(; x=(Periodic(), Periodic()),
                                                                   y=(Reflecting(), Reflecting())))),
                   ("fft_periodic", () -> collapse(64; gravity=fft, boundaries=Boundaries(Periodic()),
                                                   flush_subnormals=false)),
                   ("fft_collapse", () -> collapse(64; gravity=fft, flush_subnormals=false)),
                   ("fft_mixed", () -> collapse(64; gravity=fft, flush_subnormals=false,
                                                boundaries=Boundaries(; x=(Periodic(), Periodic()),
                                                                      y=(Reflecting(), Reflecting())))),
                   ("auto_collapse", () -> collapse(64; gravity=auto, flush_subnormals=false)),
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
# Each problem runs without self-gravity (`gravity = nothing`: the same initial state,
# boundaries, scheme and grid, but no solve and no kicks) and with each solver, so that the
# difference is what gravity costs. The Sedov blast is `sedov_gpu.jl`'s throughput run
# (PLM, 256^3, outflow boundaries) with self-gravity at G = 1 added, isolated as an
# outflow box is, so its "no gravity" partner lines up with that script's number.
function gravity_throughput(name, mk, n, solver)
    dev = device_sim(() -> mk(n, solver))
    # the multigrid keeps the name its records have had since before there was a choice
    scheme = "$name " * schemeof(dev) *
             (solver === nothing ? " no gravity" : solver === :multigrid ? "" : " $solver")
    step!(dev)
    step!(dev)
    synchronize()
    s0, c0 = dev.diag.gravity_solves, dev.diag.gravity_cycles
    t = timed_steps!(dev, nsteps; warmup=0)
    finite = isfinite(dev.t) && all(isfinite, dev.U)
    solves, cycles = dev.diag.gravity_solves - s0, dev.diag.gravity_cycles - c0
    cps = solver === :multigrid ? cycles / max(solves, 1) : nothing
    @printf("%-9s %-10s %d^3, %d steps: %.2f ms per step, %.1f Mcell-updates/s, %d solves, %s cycles per solve, finite %s, t = %.6e\n",
            name, something(solver, "no gravity"), n, nsteps, 1e3t / nsteps,
            n^3 * nsteps / t / 1e6, solves, cps === nothing ? "-" : @sprintf("%.1f", cps), finite, dev.t)
    record!(; test="gravity", kind="throughput", grid="$(n)^3", scheme, steps=nsteps,
            mzcps=n^3 * nsteps / t / 1e6, s_per_step=t / nsteps, ms_per_step=1e3t / nsteps,
            cycles_per_solve=cps, solves, finite)
    finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS ($name)")
    global ok &= finite
    dev = nothing
    GC.gc()
    return t / nsteps, solves / nsteps, cps
end

cases = (("jeans", jeans, throughput_grid(gpu=256, cpu=64)),
         ("collapse", (n, s) -> P.spherical_collapse(; n, gravity=self_gravity(1.0, s))[1],
          throughput_grid(gpu=128, cpu=64)),
         ("sedov", sedov, throughput_grid(gpu=256, cpu=64)))
summary = []
for (name, mk, n) in cases
    t0, _, _ = gravity_throughput(name, mk, n, nothing)
    push!(summary, @sprintf("| %s | %d^3 | none | %.1f | | | | |", name, n, n^3 / t0 / 1e6))
    for solver in (:multigrid, :fft, :auto)
        t1, sps, cps = gravity_throughput(name, mk, n, solver)
        push!(summary, @sprintf("| %s | %d^3 | %s | %.1f | %.2f | %.0f%% | %.2f | %s |", name, n, solver,
                                n^3 / t1 / 1e6, 1e9 * (t1 - t0) / n^3, 100 * (1 - t0 / t1), sps,
                                cps === nothing ? "" : @sprintf("%.1f", cps)))
    end
end
println("\n| problem | grid | solver | Mzcps | gravity, ns per cell update | its share of the step | solves per step | V-cycles per solve |")
println("|:--|:--|:--|--:|--:|--:|--:|--:|")
foreach(println, summary)

println(ok ? "$DEVICE_LABEL AGREES WITH CPU" : "$DEVICE_LABEL DIFFERS FROM CPU OR A RUN IS NOT FINITE")
exit(ok ? 0 : 1)
