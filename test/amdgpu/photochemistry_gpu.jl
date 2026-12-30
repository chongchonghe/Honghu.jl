#!/usr/bin/env julia
#
# Photochemistry on a GPU, or on the CPU: whole steps on the device path against
# `CPUThreads`, then the throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/photochemistry_gpu.jl [n] [steps] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# The cases are the built-in HII regions around a star in the corner of a box: Iliev Test 2
# (static gas, heated), Iliev Test 5 (the same with the gas moving), and the D-type front of
# the STARBENCH test, with each solver a device takes. Radiation transport, the chemistry in
# every cell and the gas all run, and `ionized_radius` reads the front's position from the
# device. Then the D-type front at n^3 is stepped with each solver for the throughput, which
# counts whole steps, each with its several radiation substeps and burns.

include(joinpath(@__DIR__, "common.jl"))

n = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_grid(gpu=128, cpu=32)
nsteps = length(ARGS_POS) >= 2 ? parse(Int, ARGS_POS[2]) : agreement_steps(ON_GPU ? 100 : 10)
# `BackwardEulerChem` takes the same Newton steps on both, to the last bit of the rates'
# `exp` and `^`, and 100 steps of a front keep that to about 1e-12; the margin is for the
# decades that the rates span. In Iliev Test 5 the gas makes the front unstable to round-off:
# the CPU against itself, its state perturbed by 1e-16 (not by `--perturbed`), differs by 6e-9 after 20 steps and by
# 1e-3 after 50. It is compared over 10.
const TOL_BE = 1e-8
# `RosenbrockChem` chooses its steps from an error that round-off reaches (its docstring):
# the CPU against itself, with `--perturbed`, differs by up to 4e-3 after 50 steps. So the two
# backends are held to the solver's own tolerance, 1e-2, and no better.
const TOL_ROS = 1e-2
const TEST = "photochemistry"
const P = Honghu.Problems
disallow_scalar()

chemwork(cpu, dev, _) = @sprintf("solver steps %d vs %d, failures %d, ionized radius differs by %.1e",
                                 dev.diag.chem_steps, cpu.diag.chem_steps, dev.diag.chem_failures,
                                 abs(P.ionized_radius(dev) / P.ionized_radius(cpu) - 1))
const KW = (; flush_subnormals=false)
iliev(test, nn, solver) = P.stromgren_iliev(; test, n=nn, solver, KW...)[1]
dtype(nn, solver; kw...) = P.dtype_front(; n=nn, solver, KW..., kw...)[1]
check(name, mk, solver, tol, nsteps) = agreement(TEST, "16^3", "$name $(nameof(typeof(solver)))", () -> mk(solver);
                                         tol, nsteps=agreement_steps(nsteps), note=chemwork)

agrees = all((
    check("Iliev 2", s -> iliev(2, 16, s), BackwardEulerChem(), TOL_BE, 100),
    check("Iliev 5", s -> iliev(5, 16, s), BackwardEulerChem(), TOL_BE, 10),
    check("D-type", s -> dtype(16, s), BackwardEulerChem(), TOL_BE, 100),
    check("Iliev 5", s -> iliev(5, 16, s), RosenbrockChem(), TOL_ROS, 50),
    check("D-type", s -> dtype(16, s), RosenbrockChem(), TOL_ROS, 50),
))

chemistry_throughput(solver) = throughput(TEST, "$n^3", "D-type $(nameof(typeof(solver)))",
                                          () -> dtype(n, solver; BUILD_KW...), nsteps)
finite = chemistry_throughput(RosenbrockChem())
finite &= chemistry_throughput(BackwardEulerChem())
finish(agrees, finite, nsteps)
