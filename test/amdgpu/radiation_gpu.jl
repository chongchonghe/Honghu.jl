#!/usr/bin/env julia
#
# Radiation hydrodynamics on an AMD GPU, or on the CPU: whole steps on the device path
# against `CPUThreads`, then the throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/radiation_gpu.jl [n] [steps] [--backend=auto|cpu|amdgpu] [--json=PATH]
#
# On a GPU, ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# The case is a hot sphere full of radiation in a moving, denser gas, with an opacity
# kappa = 30 T^-1/2 (optical depths of a few to a hundred across the box), c = 20 and
# chat = 5 in units of the gas's sound speed or so: the radiation leaves the sphere, heats
# and pushes the gas, and every kernel of the module runs. The agreement cases cover the
# two coupling drivers (grey, multigroup), both solvers a device takes, the dust, the
# limiters of the reduced speed of light, the M1 pressure correction, a source, MHD with a
# Boris correction, and 8 groups (32 radiation variables: past 31 entries Julia's `map` of
# a tuple builds an array, which no kernel can). Then the grey case and one of four groups
# at n^3 are stepped for the throughput, which counts whole steps, each with its several
# radiation substeps.

include(joinpath(@__DIR__, "common.jl"))

n = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_grid(gpu=128, cpu=64)
nsteps = length(ARGS_POS) >= 2 ? parse(Int, ARGS_POS[2]) : agreement_steps(ON_GPU ? 100 : 20)
# The device's `^` differs from Julia's in the last bit for some arguments, and a coupling
# solved to 1e-9 or finer can turn that into a few parts in 1e13 of a step: 1e-10 is the
# project's margin.
#
# The runs are 100 steps, each of several radiation substeps, not the usual 500: beyond that
# a comparison measures the flow. The case with dust agrees to 3e-13 up to step 482, and at
# step 483 one flux jumps by 1.5e-8, on the GPU and also on the CPU against itself for one in
# six perturbations of 1e-15 to 3e-13 of its state: round-off picks the side of a branch.
#
# The case with dust is solved to 1e-13. At the default 1e-9 round-off decides when a solve
# stops, and the CPU differs from itself by 1e-10 after 100 steps when its state is perturbed
# by 1e-15; at 1e-13 by 1.4e-13, for the same number of iterations.
const TOL = 1e-10
const NRAD = agreement_steps(100)
const TEST = "radiation"
ON_GPU && Main.AMDGPU.allowscalar(false)

heat(x, y, z, t) = 0.1x * (1 + t)
function flow(nn; ng=1, limiter=ConstantChat(), coupling=BracketedCoupling(), dust=Honghu.NoDust(),
              source=nothing, beta_order=1, wavespeed_correction=false, mhd=false, boris=nothing, kw...)
    nn = nn isa Integer ? (nn, nn, nn) : nn
    groups = ng == 1 ? Honghu.GREY : RadiationGroups(0.1, 20.0, ng)
    rad = RadiationPhysics(; c=20.0, chat=5.0, a_rad=1.0, groups, beta_order, coupling, dust,
                           chat_limiter=limiter, wavespeed_correction,
                           opacity=PowerLawOpacity(kappa0=30.0, rho0=1.0, T0=1.0, m=0.0, n=-0.5))
    b = mhd ? Boundaries(Periodic()) :
        Boundaries((Reflecting(), Outflow()), (Periodic(), Periodic()), (Outflow(), Outflow()))
    sim = Simulation(; n=nn, radiation=rad, eos=IdealGas(gamma=5 / 3, cv=1.5), boundaries=b, source,
                     mhd, boris, flush_subnormals=false, kw...)
    field = mhd ? (bx=0.5, by=0.2, bz=0.1) : (;)
    set_initial_conditions!(sim) do x, y, z
        hot = (x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2 < 0.06
        (; rho=1 + 0.5sinpi(2x), vx=0.3, vy=-0.2sinpi(2y), p=hot ? 3.0 : 0.5, Erad=hot ? 5.0 : 0.1,
         Fx=0.3, field...)
    end
    return sim
end

newton(cpu, dev, _) = @sprintf("coupling iterations %d vs %d, failures %d", dev.diag.newton_iterations,
                               cpu.diag.newton_iterations, dev.diag.newton_failures)
check(grid, scheme, nn; kw...) =
    agreement(TEST, grid, scheme, () -> flow(nn; kw...); tol=TOL, nsteps=NRAD, note=newton)

agrees = all((
    check("32x24x16", "grey", (32, 24, 16)),
    check("32x24x16", "grey StabilityBound source beta 0", (32, 24, 16); limiter=StabilityBound(), source=heat, beta_order=0),
    check("32x24x16", "grey wavespeed correction MHD", (32, 24, 16); wavespeed_correction=true, mhd=true),
    check("16^3", "3 groups StabilityBound flux form", 16; ng=3, limiter=StabilityBound(flux_form=true), source=heat),
    check("16^3", "3 groups OpticalDepthFit dust", 16; ng=3, limiter=OpticalDepthFit(s=1.0, p=2.0),
          dust=BateKetoDust(coefficient=1e2), coupling=BracketedCoupling(tolerance=1e-13)),
    check("16^3", "3 groups QuokkaCoupling", 16; ng=3, coupling=QuokkaCoupling()),
    check("16^3", "3 groups MHD Boris", 16; ng=3, mhd=true, boris=GlobalBoris(3.0)),
    check("16^3", "8 groups", 16; ng=8),
))

finite = throughput(TEST, "$n^3", "grey", () -> flow(n; BUILD_KW...), nsteps)
finite &= throughput(TEST, "$n^3", "4 groups", () -> flow(n; ng=4, BUILD_KW...), nsteps)
finish(agrees, finite, nsteps)
