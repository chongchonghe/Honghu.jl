#!/usr/bin/env julia
#
# Shock flattening (`Simulation(flattening = true)`) on a GPU, or on the CPU: whole
# steps on the device path against `CPUThreads`, then the throughput. Not part of the test
# suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/flattening_gpu.jl [n] [steps] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# Four cases run NAGREE steps (500 on the GPU, 100 on the CPU) on `CPUThreads` and as many
# on the device, each taking its own time step, and the states are compared variable by
# variable, the largest difference over the largest `|value|` of that variable: the 64^3
# Sedov blast with PPM and with PLM, and an MHD blast with outflow boundaries (32x24x16,
# PPM of the specific internal energy, HLLD), the settings of the Boris tests and of
# Quokka, and a 64^3 blast with two mass scalars. Without a field the CPU
# flattens the face states in a pass of its own (`_flatten_cell!`); on a device, and with
# MHD on the CPU too, the Riemann kernel flattens them as it reads them (`FaceStates` with
# `chi`), with the same arithmetic. The agreement
# runs set `flush_subnormals = false`: flattening makes subnormal numbers ahead of the
# blast, which the CPU flushes to zero by default and a device keeps, a difference of
# 1e-240 of the scale after 500 steps that says nothing of the device's arithmetic;
# without it the two are the same to the bit. The script exits non-zero past 1e-10 of a
# variable's scale. Then an `n^3` Sedov blast with PPM and flattening (default 256 on the
# GPU, 128 on the CPU) is stepped `steps` times (default 500 on the GPU, 100 on the CPU)
# after two warm-up steps, and the throughput printed in Mcell-updates per second; the
# state must then still be finite. `sedov_gpu.jl 256 500 PPM` is the same run without
# flattening.

include(joinpath(@__DIR__, "common.jl"))

n = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_grid(gpu=256, cpu=128)
nsteps = length(ARGS_POS) >= 2 ? parse(Int, ARGS_POS[2]) : throughput_steps()
const TOL = 1e-10    # the largest difference allowed, over each variable's scale
const TEST = "flattening"
P = Honghu.Problems

scheme_of(sim) = join((nameof(typeof(x)) for x in (sim.reconstruction, sim.riemann, sim.integrator)), " ") *
                 " flattening"
acted(cpu, dev, host) = "flattening acted $(minimum(cpu.hw.chi) < 1)"

function mhd_blast()
    sim = Simulation(; n=(32, 24, 16), mhd=true, boundaries=Boundaries(Outflow()), riemann=HLLD(),
                     reconstruction=PPM(), reconstruct_eint=true, flattening=true, flush_subnormals=false)
    set_initial_conditions!(sim; vector_potential=(x, y, z) -> (0.1sinpi(2y), 0.05cospi(2z), 0.1sinpi(2x))) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2
        (rho=1.0 + 0.3x, vx=0.2, vz=-0.1, p=r2 < 0.04 ? 10.0 : 0.1, bx=0.5, by=0.2)
    end
    return sim
end

# two mass scalars, which the Riemann kernel flattens with the gas (`_hydro_scalar_flux_cell!`)
function scalar_blast()
    sim = Simulation(; n=(64, 64, 64), nscalars=2, reconstruction=PPM(), flattening=true,
                     boundaries=Boundaries(Outflow()), flush_subnormals=false)
    set_initial_conditions!(sim) do x, y, z
        r2 = (x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2
        (rho=1.0, p=r2 < 0.01 ? 10.0 : 0.1, X=(r2 < 0.01 ? 0.9 : 0.2, r2 < 0.01 ? 0.1 : 0.8))
    end
    return sim
end

blast(recon) = P.sedov_blast(; n=64, reconstruction=recon, flattening=true, flush_subnormals=false)[1]

# --- agreement ---------------------------------------------------------------
agrees = true
for (grid, mk, suffix) in (("64^3", () -> blast(PPM()), ""),
                           ("64^3", () -> blast(PLM()), ""),
                           ("MHD outflow blast 32x24x16", mhd_blast, " eint"),
                           ("64^3 outflow blast", scalar_blast, ", two mass scalars"))
    global agrees &= agreement(TEST, grid, scheme_of(mk()) * suffix, mk; tol=TOL, note=acted)
end

# --- throughput --------------------------------------------------------------
mk = () -> P.sedov_blast(; n, reconstruction=PPM(), flattening=true, BUILD_KW...)[1]
finite = throughput(TEST, "$(n)^3", scheme_of(P.sedov_blast(; n=8, reconstruction=PPM(), flattening=true)[1]),
                    mk, nsteps)
finish(agrees, finite, nsteps)
