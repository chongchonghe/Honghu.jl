#!/usr/bin/env julia
#
# Radiative cooling on a GPU, or on the CPU: a supernova remnant cooling in a uniform
# medium, whole steps on the device path against `CPUThreads`, then the throughput. Not
# part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/cooling_gpu.jl [n] [steps] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# The remnant is `sn_remnant`'s without its star: a periodic box 256 pc across of gas at
# n_H = 1 cm^-3 at its equilibrium temperature, with 1e51 erg of thermal energy in a sphere
# of three cells' radius at the centre, cooled and heated by the resampled table
# (`ResampledCooling`, integrated by `ExactCooling`) with the table's temperature
# (`TabulatedEOS`); PPM, HLLC, SSP-RK2, Courant number 0.3, but without shock flattening.
# `on_backend` moves both tables to the device, and `cooling_step!` runs as a cell kernel
# there, its work counted by a device reduction. Four cases run NAGREE steps (500 on the
# GPU, 100 on the CPU) on `CPUThreads` and as many on the device, each taking its own time
# step: the remnant at 64^3; at 32^3 the same integrated by `HeunEulerCooling` with a
# uniform heating; at 32^3 a power law (`PowerLawCooling`, `HeunEulerCooling`) with an
# ideal gas, PLM; and at 32x24x16 the remnant with a magnetic field (PLM, HLLD). The states (and the face field) are compared
# variable by variable, the largest difference over the largest `|value|` of that
# variable, and so is each cell's internal energy, over its own value or 1e-5 of the cell's
# total energy, whichever is larger; the script exits non-zero when either is past `TOL`. Whether the cooling's work counts match is reported too.
# Then the remnant at `n^3` (default 256 on the GPU, 128 on the CPU) is stepped `steps`
# times (default 500 on the GPU, 100 on the CPU) after two warm-up steps, the throughput
# printed in Mcell-updates per second (the state must still be finite), and
# `cooling_step!` alone timed over 100 calls; then the same remnant without cooling, so
# the two throughput records give the cooling's share of a step.

include(joinpath(@__DIR__, "common.jl"))

n = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_grid(gpu=256, cpu=128)
nsteps = length(ARGS_POS) >= 2 ? parse(Int, ARGS_POS[2]) : throughput_steps()
# The agreement asked of the device: the cell kernels are the CPU's, but the device's
# `log1p` (in `ExactCooling`) and `^` (in the power law) are its own library's, which
# differ from Julia's in the last bit for some arguments. `ExactCooling` turns that into
# round-off; `HeunEulerCooling` can turn it into a different substep sequence, a
# difference of the pair's own error, small for the smooth power law here. 500 steps of
# a shock may grow either, the more so the longer the steps (`notes/cfl-sweep/twins.jl`),
# so the runs take a Courant number of 0.3; 1e-10 of each variable's scale is the project's margin.
const TOL = 1e-10
const TEST = "cooling"
const TABLE = read_cooling_table()   # the cooling table that comes with Honghu
const EOS = TabulatedEOS(TABLE)
const LAW = ResampledCooling(TABLE)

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
function cooling_agreement(grid, mk)
    cpu, dev, _, _ = run_pair(mk)
    host = host_sim(dev)
    w, same = state_diff(host, cpu)
    # what the cooling acts on, cell by cell: the largest relative difference of the
    # internal energy, which a variable's scale would hide in the cold gas. The step takes it
    # as the total energy less the kinetic, so in cold gas that moves fast it is known only
    # to round-off of the total: no cell is asked for more than TOL * 1e-5 = 1e-15 of its
    # total energy, 4.5 units in the last place. (At 64^3 the coldest such cells hold 2e-7 of
    # their energy as heat; an NVIDIA GPU's `log1p` moves them by 2 units, 2e-9 of the heat,
    # and is the whole difference: with Julia's `log1p` and `expm1` the states are identical.)
    ea, eb = first(field(host, :internal_energy)), first(field(cpu, :internal_energy))
    E = view(cpu.U, 5, Honghu.interior_box(cpu.grid)...)
    we = maximum(abs.(ea .- eb) ./ max.(abs.(eb), 1e-5 .* E))
    # the work of a solver that walks a table can differ by a piece where round-off moves
    # an energy across a node; reported, and judged only through the state
    work = coolwork(dev) == coolwork(cpu)
    scheme = schemename(cpu)
    @printf("%s %s, %d steps: identical %s, max diff / scale %.2e, eint per cell %.2e, cooling work equal %s (%s vs %s), t = %.6e vs %.6e\n",
            grid, scheme, NAGREE, same, w, we, work, coolwork(dev), coolwork(cpu), dev.t, cpu.t)
    # the run passes on both measures: the state against its scale, and each cell's energy
    return record_agreement!(TEST, grid, scheme, NAGREE, same, w, TOL; cooling_work_equal=work,
                             max_rel_diff_eint_cell=we) && we <= TOL
end

const IDEAL = IdealGas(; gamma=5 / 3, cv=cv_from_mu(1.0, 5 / 3))
agrees = all((cooling_agreement("64^3", () -> remnant(64)),
             cooling_agreement("32^3", () -> remnant(32; cooling=Cooling(LAW; solver=HeunEulerCooling(),
                                                                heating_rate=1e-26))),
             cooling_agreement("32^3", () -> remnant(32; eos=IDEAL, reconstruction=PLM(),
                                            cooling=Cooling(PowerLawCooling(; Lambda0=1e-22, T0=1e6,
                                                                            alpha=0.5)))),
             cooling_agreement("32x24x16", () -> remnant((32, 24, 16); mhd=true, reconstruction=PLM(),
                                                         riemann=HLLD()))))

# --- throughput --------------------------------------------------------------
# The remnant at n^3 with its cooling, then the same remnant without it, so the cost of the
# cooling on the device is read off two records of the same grid and scheme. Each run takes
# its own time steps; the throughput is per cell update, so the two need not step alike.
function cooling_throughput(; cooling)
    dev = device_sim(() -> remnant(n; BUILD_KW..., cooling))
    scheme = cooling === nothing ? schemename_nocool(dev) : schemename(dev)
    t = timed_steps!(dev, nsteps)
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
        synchronize()
        tc = @elapsed begin
            for _ in 1:ncool
                cooling_step!(dev, dev.dt / 2)
            end
            synchronize()
        end
        tc /= ncool
        finite &= all(isfinite, dev.U)
        @printf("  cooling_step! alone: %.5f s per call, %.1f Mcell/s\n", tc, n^3 / tc / 1e6)
    end
    record!(; test=TEST, kind="throughput", grid="$(n)^3", scheme, steps=nsteps, mzcps,
            s_per_step=t / nsteps, floors=nrepaired(dev), finite, cooling_s_per_call=tc)
    dev = nothing
    GC.gc()
    return (; mzcps, s_per_step=t / nsteps, finite)
end

schemename_nocool(s) = join((nameof(typeof(x)) for x in (s.reconstruction, s.riemann, s.integrator)), " ") *
                       " no cooling"

with = cooling_throughput(; cooling=Cooling(LAW))
without = cooling_throughput(; cooling=nothing)
@printf("cooling costs %.1f%% of a step at %d^3: %.1f Mcell-updates/s with it, %.1f without\n",
        100 * (1 - with.mzcps / without.mzcps), n, with.mzcps, without.mzcps)
finish(agrees, with.finite && without.finite, nsteps)
