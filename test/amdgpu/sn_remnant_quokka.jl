#!/usr/bin/env julia
#
# Honghu's side of the supernova-remnant benchmark against Quokka on one GPU
# (`docs/performance.md`, "A supernova remnant against Quokka"). Not part of the test
# suite, and not named `*_gpu.jl`, because it compares with another code, not with the CPU
# (`cooling_gpu.jl` and `sn_gravity_gpu.jl` check this problem's device path against the CPU):
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/sn_remnant_quokka.jl [steps] [n ...] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA).
#
# The problem is `sn_remnant` at n_H = 1 cm^-3 (`TabulatedEOS`, `ResampledCooling`
# integrated by `ExactCooling`, PPM with shock flattening, HLLC, SSP-RK2, Courant number
# 0.9 over the sum of directions, the default), which Quokka runs as `SNRemnant`
# (`test/amdgpu/quokka_SNRemnant/`).
#
# First the remnant at 64^3 on 256 pc (4 pc cells) to five shell-formation times, at the
# Courant step, the radial momentum about the star (`radial_momentum`) taken after every
# step, as Quokka's run does: steps, wall time from the explosion, Mcell-updates per second
# and the largest radial momentum over the terminal momentum. Then the throughput at each
# `n^3` on the same box (default 64, 128 and 256): `steps` steps (default 200) after two
# warm-up steps, the remnant's radial momentum not taken.

include(joinpath(@__DIR__, "common.jl"))
FUSE[] = true     # a benchmark: the arithmetic of a user's run throughout (`common.jl`)

nums = [parse(Int, a) for a in ARGS_POS]
nsteps = length(nums) >= 1 ? nums[1] : 200
grids = length(nums) >= 2 ? nums[2:end] : (ON_GPU ? [64, 128, 256] : [64])
const TEST = "sn_remnant_quokka"
const TABLE = read_cooling_table()
P = Honghu.Problems
scheme = "PPM HLLC SSPRK2 flattening TabulatedEOS ResampledCooling ExactCooling MassiveStar"

ok = true   # every run's final state is finite

# --- the remnant to five shell-formation times at 64^3 ------------------------------------
let
    sim, tmax = P.sn_remnant(; n=64, table=TABLE, BUILD_KW...)
    c = P.sn_center(sim)
    dev = ON_GPU ? Honghu.on_backend(sim, DEVICE) : sim
    # warm-up on a copy: compiles the step and the reduction without advancing the run
    let w = ON_GPU ? Honghu.on_backend(P.sn_remnant(; n=64, table=TABLE, BUILD_KW...)[1], DEVICE) :
                P.sn_remnant(; n=64, table=TABLE)[1]
        step!(w)
        radial_momentum(w, P.sn_center(w))
        synchronize()
    end
    pmax = radial_momentum(dev, c)
    t = @elapsed begin
        while dev.t < tmax
            step!(dev, min(timestep(dev), tmax - dev.t))
            pmax = max(pmax, radial_momentum(dev, c))
        end
        synchronize()
    end
    finite = finite_state(dev)   # a NaN time also ends the loop above
    global ok &= finite
    pterm = P.sn_terminal_momentum(1.0)
    mz = 64^3 * dev.step / t / 1e6
    @printf("terminal 64^3: %d steps to t = %.6e s in %.2f s, %.1f Mcell-updates/s, max p_r = %.6e g cm/s = %.4f P_snr, floors %d, finite %s\n",
            dev.step, dev.t, t, mz, pmax, pmax / pterm, nrepaired(dev), finite)
    record!(; test=TEST, kind="terminal", grid="64^3", scheme, steps=dev.step, seconds=t, mzcps=mz,
            p_max=pmax, p_over_terminal=pmax / pterm, floors=nrepaired(dev), finite)
end
GC.gc()

# --- throughput ---------------------------------------------------------------------------
for n in grids
    global ok &= throughput(TEST, "$n^3", scheme, () -> P.sn_remnant(; n, table=TABLE, BUILD_KW...)[1], nsteps)
end
exit(ok ? 0 : 1)
