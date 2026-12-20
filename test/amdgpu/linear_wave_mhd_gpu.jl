#!/usr/bin/env julia
#
# `linear_wave_gpu.jl --mhd`: AthenaK's 3D MHD linear wave on an AMD GPU or the CPU, with
# its checks of the device path against `CPUThreads` (PLM with LLFMHD, PPM with HLLD, and a
# blast with outflow boundaries) and its throughput. A script of its own so that it runs,
# as every `*_gpu.jl` here does, with no arguments (CLAUDE.md here):
#
#   julia --project=test/amdgpu -t 8 test/amdgpu/linear_wave_mhd_gpu.jl [steps] [nx,ny,nz ...] [--backend=auto|cpu|amdgpu] [--json=PATH]

"--mhd" in ARGS || push!(ARGS, "--mhd")
include(joinpath(@__DIR__, "linear_wave_gpu.jl"))
