#!/usr/bin/env julia
#
# Radiative cooling on an AMD GPU: a supernova remnant cooling in a uniform medium, whole
# steps on the device against the CPU, then the device's throughput. Not part of the test
# suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/cooling_gpu.jl [n] [steps] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# The remnant is `sn_remnant`'s without its star: a periodic box 256 pc across of gas at
# n_H = 1 cm^-3 at its equilibrium temperature, with 1e51 erg of thermal energy in a sphere
# of three cells' radius at the centre, cooled and heated by the resampled table
# (`ResampledCooling`, integrated by `ExactCooling`) with the table's temperature
# (`TabulatedEOS`); PPM, HLLC, SSP-RK2, Courant number 0.3, but without shock flattening.
# `on_backend` moves both tables to the device, and `cooling_step!` runs as a cell kernel
# there, its work counted by a device reduction. Four cases run 500 steps on the CPU
# (`CPUThreads`) and 500 on the GPU, each taking its own time step: the remnant at 64^3;
# at 32^3 the same integrated by `HeunEulerCooling` with a uniform heating; at 32^3 a power
# law (`PowerLawCooling`, `HeunEulerCooling`) with an ideal gas, PLM; and at 32x24x16 the
# remnant with a magnetic field (PLM, HLLD). The states (and the face field) are compared
# variable by variable, the largest difference over the largest `|value|` of that
# variable; the script exits non-zero past `TOL`. The largest relative difference of one
# cell's internal energy, and whether the cooling's work counts match, are reported too.
# Then the remnant at `n^3` (default 256) is stepped `steps` times (default 500) on the
# GPU after two warm-up steps, the throughput printed in Mcell-updates per second (the
# state must still be finite), and `cooling_step!` alone timed over 100 calls; then the
# same remnant without cooling, so the two throughput records give the cooling's share of
# a step on the device.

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
# The agreement asked of the device: the cell kernels are the CPU's, but the device's
# `log1p` (in `ExactCooling`) and `^` (in the power law) are its own library's, which
# differ from Julia's in the last bit for some arguments. `ExactCooling` turns that into
# round-off; `HeunEulerCooling` can turn it into a different substep sequence, a
# difference of the pair's own error, small for the smooth power law here. 500 steps of
# a shock may grow either; 1e-10 of each variable's scale is the project's margin.
const TOL = 1e-10
const TEST = "cooling"
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)
const TABLE = read_cooling_table()   # the cooling table that comes with Honghu
const EOS = TabulatedEOS(TABLE)
const LAW = ResampledCooling(TABLE)

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads())

# `sn_remnant` without its star: its thermal energy put in by hand.
function remnant(nn; mhd=false, eos=EOS, cooling=Cooling(LAW), kw...)
    CGS = Honghu.CGS
    nn = nn isa Integer ? (nn, nn, nn) : nn
    L = 256 * CGS.parsec
    h = L / 2
    # no flush of subnormals: a GPU does not flush them, and the CPU reference must not either
    sim = Simulation(; n=nn, xlo=(-h, -h, -h), xhi=(h, h, h), eos, cooling, mhd, flush_subnormals=false,
                     boundaries=Boundaries(Periodic()), reconstruction=PPM(), riemann=HLLC(),
                     integrator=SSPRK2(), cfl=0.3, floors=Floors(rho=1e-30, pressure=1e-20), kw...)
    rho = CGS.m_u / Honghu._SN_X_H                       # n_H = 1
    p = rho * CGS.k_B * Honghu.Problems.sn_ambient_temperature(1.0) / CGS.m_u
    r0 = 3 * maximum(sim.grid.dx)
    psn = (5 / 3 - 1) * 1e51 / (4pi / 3 * r0^3)
    ic = (x, y, z) -> (rho=rho, p=x^2 + y^2 + z^2 < r0^2 ? psn : p)
    if mhd
        # a uniform field along z of about 1 microgauss
        set_initial_conditions!(ic, sim; vector_potential=(x, y, z) -> (0.0, 1e-6 * x, 0.0))
    else
        set_initial_conditions!(ic, sim)
    end
    return sim
end

schemename(s) = join((nameof(typeof(x)) for x in (s.reconstruction, s.riemann, s.integrator)), " ") *
                (Honghu.has_mhd(s) ? " MHD" : "") * " " * string(nameof(typeof(s.cooling.f))) * "/" *
                string(nameof(typeof(s.cooling.solver)))
coolwork(s) = (s.diag.cool_cells, s.diag.cool_steps, s.diag.cool_max, s.diag.cool_failures)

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
    # what the cooling acts on, cell by cell: the largest relative difference of the
    # internal energy, which a variable's scale would hide in the cold gas
    ea, eb = first(field(host, :internal_energy)), first(field(cpu, :internal_energy))
    we = maximum(abs.(ea .- eb) ./ max.(abs.(eb), floatmin()))
    # the work of a solver that walks a table can differ by a piece where round-off moves
    # an energy across a node; reported, and judged only through the state
    work = coolwork(dev) == coolwork(cpu)
    scheme = schemename(cpu)
    @printf("%s %s, %d steps: identical %s, max diff / scale %.2e, eint per cell %.2e, cooling work equal %s (%s vs %s), t = %.6e vs %.6e\n",
            grid, scheme, NAGREE, same, w, we, work, coolwork(dev), coolwork(cpu), dev.t, cpu.t)
    record!(; test=TEST, kind="agreement", grid, scheme, steps=NAGREE, mzcps=nothing,
            bit_identical=same, max_rel_diff=w, tolerance=TOL, cooling_work_equal=work,
            max_rel_diff_eint_cell=we)
    # the run passes on both measures: the state against its scale, and each cell's energy
    worst = max(w, we)
    return isfinite(worst) ? worst : Inf
end

const IDEAL = IdealGas(; gamma=5 / 3, cv=cv_from_mu(1.0, 5 / 3))
worst = max(agreement("64^3", () -> remnant(64)),
            agreement("32^3", () -> remnant(32; cooling=Cooling(LAW; solver=HeunEulerCooling(),
                                                                heating_rate=1e-26))),
            agreement("32^3", () -> remnant(32; eos=IDEAL, reconstruction=PLM(),
                                            cooling=Cooling(PowerLawCooling(; Lambda0=1e-22, T0=1e6,
                                                                            alpha=0.5)))),
            agreement("32x24x16", () -> remnant((32, 24, 16); mhd=true, reconstruction=PLM(),
                                                riemann=HLLD())))

# --- throughput --------------------------------------------------------------
# The remnant at n^3 with its cooling, then the same remnant without it, so the cost of the
# cooling on the device is read off two records of the same grid and scheme. Each run takes
# its own time steps; the throughput is per cell update, so the two need not step alike.
function throughput(; cooling)
    sim = remnant(n; tile=nothing, cooling)
    scheme = cooling === nothing ? schemename_nocool(sim) : schemename(sim)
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
    tc = nothing
    if cooling !== nothing
        @printf("  cooling: %.2f pieces per cell, %d worst case, %d failures\n",
                dev.diag.cool_steps / dev.diag.cool_cells, dev.diag.cool_max, dev.diag.cool_failures)
        # `cooling_step!` alone, over half the last step, as `step!` calls it
        ncool = 100
        cooling_step!(dev, dev.dt / 2)
        AMDGPU.synchronize()
        tc = @elapsed begin
            for _ in 1:ncool
                cooling_step!(dev, dev.dt / 2)
            end
            AMDGPU.synchronize()
        end
        tc /= ncool
        finite &= all(isfinite, dev.U)
        @printf("  cooling_step! alone: %.5f s per call, %.1f Mcell/s\n", tc, n^3 / tc / 1e6)
    end
    record!(; test=TEST, kind="throughput", grid="$(n)^3", scheme, steps=nsteps, mzcps,
            s_per_step=t / nsteps, floors=nrepaired(dev), finite, cooling_s_per_call=tc)
    return (; mzcps, s_per_step=t / nsteps, finite)
end

schemename_nocool(s) = join((nameof(typeof(x)) for x in (s.reconstruction, s.riemann, s.integrator)), " ") *
                       " no cooling"

with = throughput(; cooling=Cooling(LAW))
without = throughput(; cooling=nothing)
finite = with.finite && without.finite
@printf("cooling costs %.1f%% of a step at %d^3: %.1f Mcell-updates/s with it, %.1f without\n",
        100 * (1 - with.mzcps / without.mzcps), n, with.mzcps, without.mzcps)
println(worst <= TOL ? "GPU AGREES WITH CPU" : "GPU DIFFERS FROM CPU")
finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS")
exit(worst <= TOL && finite ? 0 : 1)
