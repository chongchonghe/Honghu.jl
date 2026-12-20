#!/usr/bin/env julia
#
# Self-gravity and a uniform external field on an AMD GPU: whole steps on the device
# against the CPU, then the device's throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/gravity_gpu.jl [steps] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# Agreement, each case 500 steps on the CPU (`CPUThreads`) and on the GPU
# (`on_backend(sim, KABackend(ROCBackend()))`), each taking its own time step:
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
# flushed, the two differ by 1e-158 of a scale. Then the throughput: a 256^3 Jeans wave,
# a 128^3 collapse and `sedov_gpu.jl`'s 256^3 Sedov blast with self-gravity added, each
# with the default tolerances and again without gravity (the baseline, no CPU reference),
# `steps` steps each (default 500) after two warm-up steps, in Mcell-updates per second,
# interior cells times steps over the wall time, each step a full SSP-RK2 step with its
# time step, its two gravity half-kicks and the solve of the closing one. The script ends
# with a table of the two rates, gravity's share of the step and the V-cycles per solve.
# The state must then still be finite.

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
nsteps = length(args) >= 1 ? parse(Int, args[1]) : 500
const NAGREE = 500
const TOL = 1e-10
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)
P = Honghu.Problems
tight = SelfGravity(G=1.0, reltol=1e-10, abstol=0.0)

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads(),
        "   ROCm: ", get(ENV, "ROCM_VERSION", "?"))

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
    cpu = mk()
    dev = Honghu.on_backend(cpu, gpu)
    tc = @elapsed for _ in 1:NAGREE
        step!(cpu)
    end
    tg = @elapsed begin
        for _ in 1:NAGREE
            step!(dev)
        end
        AMDGPU.synchronize()
    end
    a, b = Array(dev.U), cpu.U
    # a variable that is zero everywhere (a momentum across a 1D or 2D run) has no scale:
    # its difference is then taken as it is
    worst = maximum(axes(b, 1)) do v
        d, sc = maximum(abs, a[v, :, :, :] .- b[v, :, :, :]), maximum(abs, b[v, :, :, :])
        sc > 0 ? d / sc : d
    end
    phidiff = cpu.gw === nothing ? 0.0 :
              (pa = Honghu.gravitational_potential(dev); pb = Honghu.gravitational_potential(cpu);
               maximum(abs, pa .- pb) / maximum(abs, pb))
    gs = join(filter(>(1), collect(cpu.grid.n)), "x")
    @printf("%-10s %s, %d steps: identical %s, max diff / scale %.2e (potential %.2e), t = %.6e vs %.6e, solves %d vs %d, cycles %d vs %d, CPU %.1f s, GPU %.1f s\n",
            name, gs, NAGREE, a == b, worst, phidiff, dev.t, cpu.t, dev.diag.gravity_solves,
            cpu.diag.gravity_solves, dev.diag.gravity_cycles, cpu.diag.gravity_cycles, tc, tg)
    record!(; test="gravity", kind="agreement", grid=gs == "64x64x64" ? "64^3" : gs, scheme="$name " * schemeof(cpu),
            steps=NAGREE, mzcps=nothing, bit_identical=a == b, max_rel_diff=worst, tolerance=TOL)
    global ok &= isfinite(worst) && worst <= TOL
end

# --- throughput --------------------------------------------------------------
# Each problem runs twice, with self-gravity and without (`gravity = nothing`: the same
# initial state, boundaries, scheme and grid, but no solve and no kicks), so that the
# difference is what gravity costs. The Sedov blast is `sedov_gpu.jl`'s throughput run
# (PLM, 256^3, outflow boundaries) with self-gravity at G = 1 added, isolated as an
# outflow box is, so its "no gravity" partner lines up with that script's number.
function throughput(name, mk, n, withgravity)
    sim = mk(n, withgravity)
    dev = Honghu.on_backend(sim, gpu)
    scheme = "$name " * schemeof(sim) * (withgravity ? "" : " no gravity")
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
    return t / nsteps, cps
end

g_or_not(sg, w) = w ? sg : nothing
cases = (("jeans", (n, w) -> P.jeans_wave(; n=(n, n, n), kJ_over_k=0.5, amplitude=1e-2,
                                          gravity=g_or_not(SelfGravity(G=3pi / 4), w))[1], 256),
         ("collapse", (n, w) -> P.spherical_collapse(; n, gravity=g_or_not(SelfGravity(G=1.0), w))[1], 128),
         ("sedov", (n, w) -> P.sedov_blast(; n, reconstruction=PLM(), tile=nothing,
                                           gravity=g_or_not(SelfGravity(G=1.0), w))[1], 256))
summary = []
for (name, mk, n) in cases
    t0, _ = throughput(name, mk, n, false)
    t1, cps = throughput(name, mk, n, true)
    push!(summary, (name, n, n^3 / t0 / 1e6, n^3 / t1 / 1e6, 1 - t0 / t1, cps))
end
println("\n| problem | grid | Mzcps, no gravity | Mzcps, gravity | gravity's share of the step | V-cycles per solve |")
println("|:--|:--|--:|--:|--:|--:|")
for (name, n, m0, m1, share, cps) in summary
    @printf("| %s | %d^3 | %.1f | %.1f | %.0f%% | %.1f |\n", name, n, m0, m1, 100share, cps)
end

println(ok ? "GPU AGREES WITH CPU" : "GPU DIFFERS FROM CPU OR A RUN IS NOT FINITE")
exit(ok ? 0 : 1)
