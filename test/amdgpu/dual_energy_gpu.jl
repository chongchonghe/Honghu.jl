#!/usr/bin/env julia
#
# The dual energy formalism on a GPU, or on the CPU, in cold gas whose cells take their
# internal energy from the entropy: whole steps on the device path against `CPUThreads`, then
# what it costs. Not part of the test suite:
#
#   julia --project=test/amdgpu -t 8 test/amdgpu/dual_energy_gpu.jl [n] [steps] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# First NAGREE steps (500 on the GPU, 100 on the CPU) on `CPUThreads` and on the device of gas
# stirred at Mach 1000, and with MHD in a field of plasma beta 1e-6, each with two and with
# three stages a step, which take their own way through the arrays of the entropy. The state,
# the field and the entropy must agree to 1e-10 of each variable's scale, and cells must have
# taken their energy from the entropy. Then gas stirred at up to Mach 21 is stepped `steps`
# times (default 500 on the GPU, 100 on the CPU) at `n^3` (default 256 on the GPU, 128 on the
# CPU), hydrodynamics and MHD, without and with `DualEnergy`: the cost in docs/performance.md.

include(joinpath(@__DIR__, "common.jl"))

n = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_grid(gpu=256, cpu=128)
nsteps = length(ARGS_POS) >= 2 ? parse(Int, ARGS_POS[2]) : throughput_steps()
const RTOL = 1e-10   # the agreement asked of the device, per variable's scale

function stirred(m, p, v; mhd=false, field=0.0, kw...)
    sim = Simulation(; n=(m, m, m), boundaries=Boundaries(Periodic()), mhd, kw...)
    set_initial_conditions!(sim) do x, y, z
        gas = (rho=1.0, vx=v * sinpi(2y), vy=v * sinpi(2z), vz=v * sinpi(2x), p=p)
        mhd ? (; gas..., bx=field, by=field, bz=field) : gas
    end
    return sim
end
scheme(mhd, integrator) = "PPM $(mhd ? "HLLD" : "HLLC") $integrator"

agrees = finite = true
for mhd in (false, true), integrator in (SSPRK2(), SSPRK3())
    # the CPU keeps its subnormals for the comparison, as the device does
    mk = () -> stirred(32, 6e-7, 1.0; mhd, field=0.6, integrator, dual_energy=DualEnergy(), tile=nothing,
                       flush_subnormals=false)
    used = 0
    global agrees &= agreement("dual_energy", mhd ? "32^3 MHD" : "32^3",
                               scheme(mhd, nameof(typeof(integrator))) * " DualEnergy", mk; tol=RTOL,
                               note=(c, d, h) -> (used = d.diag.dual_energy_cells; "$used energies from the entropy"))
    used > 0 || (println("no cell took its energy from the entropy"); global agrees = false)
end
for mhd in (false, true), dual_energy in (nothing, DualEnergy())
    global finite &= throughput("dual_energy", mhd ? "$(n)^3 MHD" : "$(n)^3",
                                scheme(mhd, "SSPRK2") * (dual_energy === nothing ? "" : " DualEnergy"),
                                () -> stirred(n, 1e-3, 0.5; mhd, field=0.1, dual_energy, BUILD_KW...), nsteps)
end
finish(agrees, finite, nsteps)
