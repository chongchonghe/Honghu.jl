#!/usr/bin/env julia
#
# Mass scalars, held boundaries, a user source of one cell and the dual energy formalism on an AMD GPU, or on the CPU:
# whole steps on the device path against `CPUThreads`, then the throughput. Not part of
# the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/scalars_bcs_gpu.jl [n] [steps] [--backend=auto|cpu|amdgpu] [--json=PATH]
#
# On a GPU, ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# Three cases, each first run NAGREE steps (500 on the GPU, 100 on the CPU) at 64^3 on
# `CPUThreads` and on the device, each taking its own time step, and compared variable by
# variable, the largest difference over the largest `|value|` of that variable; the
# script exits non-zero past 1e-10. Then each is stepped `steps` times (default 500 on the
# GPU, 100 on the CPU) at `n^3` (default 256 on the GPU, 128 on the CPU) after two warm-up
# steps, and its throughput printed in Mcell-updates per second, the state then checked
# to be finite.
#
#   - `scalars`: the Sedov-like blast of `test_portable.jl` with two mass scalars on a
#     periodic box (PPM, HLLC, SSP-RK2): the scalar fluxes and the scalar floors.
#   - `held`: the same gas with two scalars, an inflow held at a constant state on the
#     low x face (`Fixed`), a state of position and time on the y faces (`FunctionBC`),
#     outflow on the high x face, reflecting walls along z, and a `CellSource` that kicks
#     the gas along -z and decays the first scalar.
#   - `dual`: cold gas stirred at Mach 1000 in a periodic box (PLM, HLLC, SSP-RK2) with
#     `DualEnergy`: the entropy row, its refresh and the switch.

include(joinpath(@__DIR__, "common.jl"))

n = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_grid(gpu=256, cpu=128)
nsteps = length(ARGS_POS) >= 2 ? parse(Int, ARGS_POS[2]) : throughput_steps()
const RTOL = 1e-10   # the agreement asked of the device, per variable's scale

blast(x, y, z) = (r2 = (x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2;
                  (rho=1.0 + 0.2y, vx=0.2, p=r2 < 0.01 ? 10.0 : 0.6, X=(r2 < 0.01 ? 1.0 : 0.0, 0.5)))

# the y faces: a gas moving along y faster as time goes on, its density varying along x
held_y(x, y, z, t) = (1.0 + 0.1x, 0.0, 0.2 * (1 + t), 0.0, 1.5 + 0.02 * (1 + t)^2 / (1.0 + 0.1x),
                      0.3 * (1.0 + 0.1x), 0.7 * (1.0 + 0.1x))
kick_decay(u, x, y, z, t, dt, order) = (u[1], u[2], u[3], u[4] - u[1] * dt,
                                        u[5] - u[4] * dt + u[1] * dt^2 / 2,
                                        u[6] * (order == SourceForward ? 1 - dt : 1 - 2dt), u[7])

stirred(x, y, z) = (rho=1.0, vx=sinpi(2y), vy=sinpi(2z), vz=sinpi(2x), p=6e-7)

# untiled unless `tile` says otherwise: the agreement runs compare the untiled CPU sweep
function make(case, m; flush_subnormals=true, tile=nothing)
    if case == "scalars"
        sim = Simulation(; n=(m, m, m), nscalars=2, boundaries=Boundaries(Periodic()), tile,
                         flush_subnormals)
    elseif case == "dual"
        sim = Simulation(; n=(m, m, m), boundaries=Boundaries(Periodic()), tile, flush_subnormals,
                         reconstruction=PLM(), dual_energy=DualEnergy())
        set_initial_conditions!(stirred, sim)
        return sim
    else
        inflow = Fixed((1.0, 0.5, 0.0, 0.0, 1.5 + 0.125, 0.9, 0.1))
        b = Boundaries((inflow, Outflow()), (FunctionBC(held_y), FunctionBC(held_y)),
                       (Reflecting(), Reflecting()))
        sim = Simulation(; n=(m, m, m), nscalars=2, boundaries=b, tile,
                         strang_sources=CellSource(kick_decay), flush_subnormals)
    end
    set_initial_conditions!(blast, sim)
    return sim
end

schemeof(case, sim) = join((nameof(typeof(x)) for x in (sim.reconstruction, sim.riemann, sim.integrator)), " ") *
                     (case == "scalars" ? " + 2 scalars" : case == "dual" ? " + DualEnergy" : " + 2 scalars, Fixed/FunctionBC/Reflecting, CellSource")

agrees = finite = true
for case in ("scalars", "held", "dual")
    # the CPU keeps its subnormals for the comparison, as the device does: flushed to
    # zero (the default) they differ from the device's in momenta of order 1e-160
    mk = () -> make(case, 64; flush_subnormals=false)
    scheme = schemeof(case, make(case, 8))
    a = agreement("scalars_bcs", "64^3", scheme, mk; tol=RTOL, note=(c, d, h) -> case)
    f = throughput("scalars_bcs", "$(n)^3", scheme,
                   () -> make(case, n; tile=ON_GPU ? nothing : :auto), nsteps)
    println(a ? "$DEVICE_LABEL AGREES WITH CPU ($case)" : "$DEVICE_LABEL DIFFERS FROM CPU ($case)")
    global agrees &= a
    global finite &= f
end
finish(agrees, finite, nsteps)
