#!/usr/bin/env julia
#
# The Boris corrections of MHD on a GPU, or on the CPU: whole steps on the device path
# against `CPUThreads`, then the throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/boris_gpu.jl [n] [steps] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# The problem is a low-beta blast (beta = 0.02 outside the blast): a uniform field along a
# diagonal with v_A = 1 in gas of density 1 +- 0.5, a hot sphere at the centre, outflow
# boundaries, PPM with HLLD, and the reduced speed c_B0 = 0.3, so that rho_A > 0 in most
# cells and every Boris kernel is at work (the inertia of the step over the ghosts too, the
# two-inertia HLLD, the stage update in the Boris variables, the step's bound).
#
# First a 32^3 blast runs NAGREE steps (500 on the GPU, 100 on the CPU) on `CPUThreads` and
# as many on the device, each taking its own time step, once with each correction
# (`GlobalBoris`, `AdaptiveBoris`, `RempelBoris`), and the states are compared variable by
# variable, the largest difference over the largest `|value|` of that variable (the face
# field too); the script exits non-zero past `TOL = 1e-10`. The kernels are the CPU's, so
# the states have so far been identical to the bit. Then an `n^3` blast (default 256 on
# the GPU, 64 on the CPU) with `AdaptiveBoris` is stepped `steps` times (default 500 on
# the GPU, 100 on the CPU) after two warm-up steps, and the throughput printed in
# Mcell-updates per second; the same blast without a correction (ideal MHD, a step of its
# own rule) is timed beside it, so the cost of the correction shows. The states must then
# still be finite.

include(joinpath(@__DIR__, "common.jl"))

n = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_grid(gpu=256, cpu=64)
nsteps = length(ARGS_POS) >= 2 ? parse(Int, ARGS_POS[2]) : throughput_steps()
const TOL = 1e-10    # the largest relative difference the agreement check accepts
const CB0 = 0.3      # the reduced speed, below v_A = 1 and the fast speed of the blast

function low_beta_blast(n, boris; kw...)
    sim = Simulation(; n=(n, n, n), mhd=true, boris, reconstruction=PPM(), riemann=HLLD(),
                     boundaries=Boundaries(Outflow()), kw...)
    b0 = 1 / sqrt(3)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2
        (rho=1.0 + 0.5sinpi(2x) * sinpi(2y), p=r2 < 0.01 ? 1.0 : 0.01, bx=b0, by=b0, bz=b0)
    end
    return sim
end

# (of a small blast built for its name, so that a large one is not built twice)
schemestr(boris) = schemestr(low_beta_blast(8, boris))
schemestr(sim::Simulation) = join((nameof(typeof(x)) for x in (sim.reconstruction, sim.riemann, sim.integrator)), " ") *
                 " " * (sim.boris === nothing ? "ideal" : string(nameof(typeof(sim.boris))))

# --- agreement ---------------------------------------------------------------
# the CPU keeps subnormals as the GPU does, so that a flushed 1e-310 hides no real difference
gammaA(cpu, dev, host) = @sprintf("max gamma_A %.3g",
                                  maximum(1 .+ cpu.mw.rhoA[1, :, :, :] ./ cpu.U[Honghu.IRHO, :, :, :]))
agrees = true
for boris in (GlobalBoris(CB0), AdaptiveBoris(CB0), RempelBoris(CB0))
    mk = () -> low_beta_blast(32, boris; flush_subnormals=false)
    global agrees &= agreement("boris", "32^3", schemestr(boris), mk; tol=TOL, note=gammaA)
end

# --- throughput --------------------------------------------------------------
finite = true
for boris in (AdaptiveBoris(CB0), nothing)
    mk = () -> low_beta_blast(n, boris)
    global finite &= throughput("boris", "$(n)^3", schemestr(boris), mk, nsteps)
end
finish(agrees, finite, nsteps)
