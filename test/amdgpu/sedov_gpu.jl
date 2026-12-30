#!/usr/bin/env julia
#
# The 3D Sedov blast on a GPU, or on the CPU: whole steps on the device path
# against `CPUThreads`, then the throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/sedov_gpu.jl [n] [steps] [PLM|PPM|PCM] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# First a 64^3 blast runs NAGREE steps (500 on the GPU, 100 on the CPU) on `CPUThreads`
# and as many on the device (`on_backend(sim, DEVICE)`), each taking its own time step,
# and the states are compared variable by variable, the largest difference over the
# largest `|value|` of that variable. The cell kernels are the same functions on both, so
# a difference on the GPU can only be the device's compilation of the arithmetic, which
# leaves out fused multiply-adds here (`common.jl`); the script exits non-zero if it exceeds `TOL`, 1e-12. Then an `n^3`
# blast (default 256 on the GPU, 128 on the CPU) is stepped `steps` times (default 500 on
# the GPU, 100 on the CPU) after two warm-up steps, and the throughput printed in million
# cell updates per second (Mzcps), each step a full SSP-RK2 step with its time step. The
# state must then still be finite, or the script exits non-zero: the long run checks that
# nothing breaks over many steps.

include(joinpath(@__DIR__, "common.jl"))

# The agreement tolerance. The kernels are the CPU's and are compared without fused
# multiply-adds (`common.jl`), so the arithmetic is the same and the states have agreed to the bit;
# the margin is for round-off that a compiler may move, grown over 500 steps.
const TOL = 1e-12

n = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_grid(gpu=256, cpu=128)
nsteps = length(ARGS_POS) >= 2 ? parse(Int, ARGS_POS[2]) : throughput_steps()
recon = length(ARGS_POS) >= 3 ? getfield(Honghu, Symbol(ARGS_POS[3]))() : PLM()
P = Honghu.Problems
small() = first(P.sedov_blast(; n=64, reconstruction=recon))
scheme = let s = small()
    join((nameof(typeof(x)) for x in (s.reconstruction, s.riemann, s.integrator)), " ")
end

agrees = agreement("sedov", "64^3", scheme, small; tol=TOL)
finite = throughput("sedov", "$(n)^3", scheme,
                    () -> first(P.sedov_blast(; n, reconstruction=recon, BUILD_KW...)), nsteps)
finish(agrees, finite, nsteps)
