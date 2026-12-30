#!/usr/bin/env julia
#
# The project's target on a GPU, or on the CPU: a supernova remnant (`sn_remnant`: `TabulatedEOS`,
# `ResampledCooling` integrated by `ExactCooling`, PPM with shock flattening, HLLC, SSP-RK2)
# with self-gravity added and its stars gravitating, whole steps on the device path
# against `CPUThreads`, then the throughput and where a step's time goes. Not part of the
# test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/sn_gravity_gpu.jl [n] [steps] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#   julia --project=test/amdgpu -t 8 test/amdgpu/sn_gravity_gpu.jl --terminal [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# Agreement: the remnant at n_H = 1 cm^-3 on a periodic box of 128 pc at 32^3 (4 pc
# cells, as at 64^3 on 256 pc), its star exploding in the setup on the host, then 500
# steps (on the CPU too, to keep both explosions) on `CPUThreads` (keeping subnormals as
# the device does) and on the device, each taking its own time step. Two more stars, one moving at 100 km/s, are added on both
# at steps 100 and 300 with death times half a step ahead, so that each explodes in the
# next step on the device: its 7^3 block gathered by a kernel, the deposit computed on the
# host, the limiter a kernel over the touched cells. The multigrid's norms and the mean of
# the periodic right-hand side are the device's reductions, and so is the particles'
# atomic deposit, so the runs solve to `reltol = 1e-10, abstol = 0` and the gas and the
# stars must agree to 1e-10 of each variable's scale.
#
# On the GPU the script first checks that the stars' components are device arrays; on the
# CPU there is no such check, KernelAbstractions' CPU backend holding them in host
# `Array`s by design.
#
# Throughput: the remnant at `n^3` (default 256 on the GPU, 64 on the CPU, on 256 pc),
# `steps` steps (default 500 on the GPU, 100 on the CPU)
# after two warm-up steps, in Mcell-updates per second, the state then finite. Then where
# a step's time goes: 20 whole steps, and each pass of `step!` in a loop of 20 calls of
# its own with one synchronise at the end (hydro, cooling, the particles' drift, the
# feedback, the rest), never a synchronise between passes, which would slow them;
# gravity is the whole step less the others, checked by a solve and a kick timed alone.
# Then the hydro alone without flattening to price the flattening, the particles'
# deposit and kick alone, and one explosion on the device.
#
# `--terminal` instead runs the 64^3 remnant on 256 pc to `tmax` (five shell-formation
# times) on the device and then on `CPUThreads`, each solved to `reltol = 1e-10, abstol = 0`,
# records the largest radial momentum over the terminal momentum (`radial_momentum`,
# `sn_terminal_momentum`) of each, and passes when the two agree to 1e-10.

include(joinpath(@__DIR__, "common.jl"))

const terminal = "--terminal" in ARGS_POS
terminal && FAST && error("--fast shortens the default run; --terminal always runs to its end time")
args = filter(!=("--terminal"), ARGS_POS)
n = length(args) >= 1 ? parse(Int, args[1]) : throughput_grid(gpu=256, cpu=64)
nsteps = length(args) >= 2 ? parse(Int, args[2]) : throughput_steps()
# the agreement's steps, on both backends: past the second added star (step 300), so that
# both explosions on the device path are compared. `--fast` keeps both, at the same
# fractions of its run.
const nagree = agreement_steps(500)
const STAR_STEPS = (nagree ÷ 5, 3nagree ÷ 5)   # 100 and 300
const TOL = 1e-10
const TEST = "sn_gravity"
const CGS = Honghu.CGS
const PC = CGS.parsec
const TABLE = read_cooling_table()
P = Honghu.Problems

# The target: `sn_remnant` at 4 pc with self-gravity and a gravitating star, at a Courant
# number of 0.3 as in `cooling_gpu.jl`.
function target(nc; L=nc * 4PC, tight=true, kw...)
    gravity = tight ? SelfGravity(G=CGS.G_grav, reltol=1e-10, abstol=0.0, solver=:multigrid) : SelfGravity(G=CGS.G_grav)
    return P.sn_remnant(; n=nc, L, table=TABLE, gravity, gravitating=true, cfl=0.3, kw...)
end
# the records of the multigrid keep the name they had before there was a choice of solver
schemeof(s) = join((nameof(typeof(x)) for x in (s.reconstruction, s.riemann, s.integrator)), " ") *
              " flattening SelfGravity" * (s.gw.params.solver === :multigrid ? "" : " $(s.gw.params.solver)") * " MassiveStar"

# A star of 15 M_sun at `where` (fractions of the box), moving at `v` along x, dying at `tdeath`.
function add_star!(sim, where, v, tdeath)
    g = sim.grid
    x = ntuple(d -> g.xlo[d] + where[d] * (g.xhi[d] - g.xlo[d]), 3)
    add_particles!(sim, :star; x=x[1], y=x[2], z=x[3], mass=15CGS.M_sun,
                   vx=v, death_time=tdeath)
end

# --- the remnant to tmax, on the device and on the CPU ---------------------------------
function remnant_pmax(onto)
    sim, tmax = P.sn_remnant(; n=64, table=TABLE, gravity=SelfGravity(G=CGS.G_grav, reltol=1e-10, abstol=0.0, solver=:multigrid),
                             gravitating=true, cfl=0.3, flush_subnormals=false)
    c = P.sn_center(sim)
    rs = onto === nothing ? sim : Honghu.on_backend(sim, onto)
    pmax = 0.0
    t = @elapsed while rs.t < tmax
        step!(rs, min(timestep(rs), tmax - rs.t))
        pmax = max(pmax, radial_momentum(rs, c))
    end
    return rs, pmax, t
end
if terminal
    check_perturbed()
    pterm = P.sn_terminal_momentum(1.0)
    res = Dict{String,Float64}()
    for (name, onto) in ((ON_GPU ? "gpu" : "kacpu", DEVICE), ("cpu", nothing))
        rs, pmax, t = remnant_pmax(onto)
        @printf("terminal %s: 64^3, %d steps to t = %.6e s, max p_r = %.10e g cm/s = %.6f p_term, %.1f s, supernovae %d, finite %s\n",
                name, rs.step, rs.t, pmax, pmax / pterm, t, rs.diag.supernovae, all(isfinite, rs.U))
        record!(; test=TEST, kind="terminal", grid="64^3", scheme="$name " * schemeof(rs), steps=rs.step,
                p_max=pmax, p_over_terminal=pmax / pterm, seconds=t)
        res[name] = pmax
    end
    # the pass criterion: the largest radial momentum the same on both, to the tolerance
    # of the agreement test
    rel = abs(res[ON_GPU ? "gpu" : "kacpu"] - res["cpu"]) / abs(res["cpu"])
    pass = isfinite(rel) && rel <= TOL
    @printf("terminal: |dP/P| = %.2e (tolerance %.0e): %s\n", rel, TOL,
            pass ? "$DEVICE_LABEL AGREES WITH CPU" : "$DEVICE_LABEL DIFFERS FROM CPU")
    exit(pass ? 0 : 1)
end

ok = true
# --- agreement ---------------------------------------------------------------
mk = () -> target(32; flush_subnormals=false)[1]
if ON_GPU
    # the stars live on the device, every component of them
    let dev = Honghu.on_backend(mk(), DEVICE)
        all(c -> getproperty(dev.particles.star, c) isa DEVICE_ARRAY, Honghu.components(dev.particles.star)) ||
            error("the stars' components are not device arrays")
    end
end
# two more stars, exploding in the next step on both (death half a step ahead of each
# one's own clock, so that round-off in the time steps cannot split them), added before
# steps `STAR_STEPS`
function add_stars(step, cpu, dev)
    step == STAR_STEPS[1] - 1 && for s in (cpu, dev)
        add_star!(s, (0.30, 0.55, 0.62), 0.0, s.t + s.dt / 2)
    end
    step == STAR_STEPS[2] - 1 && for s in (cpu, dev)
        add_star!(s, (0.70, 0.35, 0.40), 1e7, s.t + s.dt / 2)
    end
end
cpu, dev, tc, tg = run_pair(mk; nsteps=nagree, after=add_stars)
host = host_sim(dev)
worst, gas_same = state_diff(host, cpu)
pa, pb = host.particles.star, cpu.particles.star
pc = (:x, :y, :z, :vx, :vy, :vz, :mass, :stage)
pworst = maximum(reldiff(getproperty(pa, c), getproperty(pb, c)) for c in pc)
bit = gas_same && all(c -> getproperty(pa, c) == getproperty(pb, c), pc)
@printf("32^3, %d steps, supernovae %d vs %d: identical %s, max diff / scale gas %.2e stars %.2e, t = %.6e vs %.6e, solves %d vs %d, CPU %.1f s, %s %.1f s\n",
        nagree, dev.diag.supernovae, cpu.diag.supernovae, bit, worst, pworst, dev.t, cpu.t,
        dev.diag.gravity_solves, cpu.diag.gravity_solves, tc, DEVICE_LABEL, tg)
same_sn = dev.diag.supernovae == cpu.diag.supernovae == 3
same_sn || println("SUPERNOVA COUNTS DIFFER OR ARE NOT 3")
worst = max(worst, pworst)
ok &= record_agreement!(TEST, "32^3", schemeof(cpu), nagree, bit, worst, TOL;
                        supernovae=dev.diag.supernovae) && same_sn
cpu = dev = host = nothing
GC.gc()

# --- throughput --------------------------------------------------------------
sync() = synchronize()
dev = device_sim(() -> target(n; L=256PC, tight=false, BUILD_KW...)[1])
scheme = schemeof(dev)
step!(dev)
step!(dev)
sync()
solves0, cycles0 = dev.diag.gravity_solves, dev.diag.gravity_cycles
t = @elapsed begin
    for _ in 1:nsteps
        step!(dev)
    end
    sync()
end
finite = isfinite(dev.t) && all(isfinite, dev.U)
nsolve = dev.diag.gravity_solves - solves0
@printf("%d^3 %s, %d steps: %.4f s per step, %.1f Mcell-updates/s, %.2f solves per step, %.2f V-cycles per solve, floors %d, finite %s, t = %.6e\n",
        n, scheme, nsteps, t / nsteps, n^3 * nsteps / t / 1e6, nsolve / nsteps,
        (dev.diag.gravity_cycles - cycles0) / max(nsolve, 1), nrepaired(dev), finite, dev.t)

# Where a step's time goes. A synchronise between the passes of a step slows the passes
# it separates (the solve most), so each pass is timed in a loop of its own, `k` calls
# with one synchronise at the end, on the state the throughput run left, and the
# gravity pass (two kicks, one solve) is the whole step less the others. A forced solve
# and a kick timed alone check it: with gravitating particles every solve starts from
# zero (`warm_start = :auto`), so a forced solve on the same density does the cycles of
# a step's.
function looped(f, k)
    f()                                           # warm-up: compiles, and the first call's copies
    sync()
    t = @elapsed begin
        for _ in 1:k
            f()
        end
        sync()
    end
    return t / k
end
k = 20
Tdev = eltype(dev.U)
dtk = Tdev(timestep(dev))
s1, c1 = dev.diag.gravity_solves, dev.diag.gravity_cycles
twhole = looped(() -> step!(dev), k)
wsolves = (dev.diag.gravity_solves - s1) / (k + 1)
wcycles = (dev.diag.gravity_cycles - c1) / max(dev.diag.gravity_solves - s1, 1)
tm = Dict{Symbol,Float64}()
tm[:hydro] = looped(() -> Honghu.advance_hydro!(dev, dtk), k)
tm[:cooling] = looped(() -> (Honghu.apply_strang_sources!(dev, dev.t, dtk / 2, Honghu.SourceForward);
                             Honghu.apply_strang_sources!(dev, dev.t + dtk, dtk / 2, Honghu.SourceReverse)), k)
tm[:particles] = looped(() -> Honghu.drift_particles!(dev, dtk), k)
tm[:feedback] = looped(() -> Honghu.particle_feedback!(dev, dev.t, dtk), k)
tm[:rest] = looped(() -> (Honghu.enforce_state!(dev); timestep(dev)), k)
tm[:gravity] = twhole - sum(values(tm))
s2, c2 = dev.diag.gravity_solves, dev.diag.gravity_cycles
tsolve = looped(() -> (dev.gw.solved = false; Honghu.update_potential!(dev)), k)
scycles = (dev.diag.gravity_cycles - c2) / max(dev.diag.gravity_solves - s2, 1)
tkicks = looped(() -> Honghu.apply_gravity!(dev, dtk / 2), k)   # no solve: the density is that solved
const PASSES = (:hydro, :cooling, :gravity, :particles, :feedback, :rest)
# the hydro without flattening, on the same state
h = 128PC
noflat = device_sim() do
    Simulation(; n=(n, n, n), xlo=(-h, -h, -h), xhi=(h, h, h), eos=TabulatedEOS(TABLE),
               cooling=Cooling(ResampledCooling(TABLE)), boundaries=Boundaries(Periodic()),
               reconstruction=PPM(), riemann=HLLC(), integrator=SSPRK2(), cfl=0.3,
               floors=Floors(rho=1e-30, pressure=1e-20), BUILD_KW...)
end
# the interiors: without flattening the ghost layers are thinner
view(noflat.U, :, Honghu.interior_box(noflat.grid)...) .= view(dev.U, :, Honghu.interior_box(dev.grid)...)
for _ in 1:2                                      # warm-up: compiles its kernels
    Honghu.advance_hydro!(noflat, eltype(noflat.U)(timestep(noflat)))
end
view(noflat.U, :, Honghu.interior_box(noflat.grid)...) .= view(dev.U, :, Honghu.interior_box(dev.grid)...)
th = looped(() -> Honghu.advance_hydro!(noflat, dtk), k)
noflat = nothing
# the particles' deposit and kick alone, inside the gravity pass
pm = dev.gw.pm
Honghu.deposit_particles!(pm, dev)
Honghu.kick_particles!(pm, dev, dev.dt / 2)
sync()
tdep = @elapsed (for _ in 1:k; Honghu.deposit_particles!(pm, dev); end; sync())
tkick = @elapsed (for _ in 1:k; Honghu.kick_particles!(pm, dev, dev.dt / 2); end; sync())
# one explosion on the device: a star at the centre, due now
add_particles!(dev, :star; x=0.0, y=0.0, z=0.0, mass=20CGS.M_sun, death_time=dev.t)
Honghu.particle_feedback!(dev, dev.t, dev.dt)      # compiles nothing new, but warms the copies
add_particles!(dev, :star; x=0.0, y=0.0, z=0.0, mass=20CGS.M_sun, death_time=dev.t)
texp = @elapsed (Honghu.particle_feedback!(dev, dev.t, dev.dt); sync())
finite &= all(isfinite, dev.U)
@printf("  per step at %d^3 (%d whole steps: %.4f s, %.2f solves per step of %.2f V-cycles), each pass in a loop of its own:\n",
        n, k, twhole, wsolves, wcycles)
for p in PASSES
    @printf("    %-10s %.5f s  %5.1f%%%s\n", p, tm[p], 100 * tm[p] / twhole, p === :gravity ? "  (the whole step less the others)" : "")
end
@printf("    of the gravity, timed alone: a solve %.5f s (%.2f V-cycles), a kick %.5f s, so one solve and two kicks %.5f s\n",
        tsolve, scycles, tkicks, tsolve + 2tkicks)
@printf("    of the hydro: flattening %.5f s (the hydro alone without it %.5f s)\n", tm[:hydro] - th, th)
@printf("    of the gravity: the particles' deposit %.6f s and kick %.6f s per call\n", tdep / k, tkick / k)
@printf("  one explosion on the device: %.5f s\n", texp)
record!(; test=TEST, kind="throughput", grid="$(n)^3", scheme, steps=nsteps, mzcps=n^3 * nsteps / t / 1e6,
        s_per_step=t / nsteps, s_per_step_whole_after=twhole, finite,
        gravity_solve_s=tsolve, gravity_kick_s=tkicks, gravity_cycles_per_solve=wcycles, hydro_s=tm[:hydro], flattening_s=tm[:hydro] - th, cooling_s=tm[:cooling],
        gravity_s=tm[:gravity], particles_s=tm[:particles] + tdep / k + tkick / k, feedback_s=tm[:feedback],
        rest_s=tm[:rest], explosion_s=texp)
finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS")
ok &= finite
println(ok ? "$DEVICE_LABEL AGREES WITH CPU" : "$DEVICE_LABEL DIFFERS FROM CPU OR A RUN IS NOT FINITE")
exit(ok ? 0 : 1)
