#!/usr/bin/env julia
#
# AthenaK's 3D linear wave (Stone et al. 2024, Table 1) on a GPU, or on the CPU,
# hydrodynamics or, with `--mhd`, ideal MHD with constrained transport, with the scheme of
# AthenaK's input file and of test/benchmarks_athenak.jl: PLM of the primitive variables
# with the van Leer limiter, LLF (LLFMHD), SSP-RK2, Courant number 0.3. Not part of the
# test suite:
#
#   julia --project=test/amdgpu -t 8 test/amdgpu/linear_wave_gpu.jl [--mhd] [steps] [nx,ny,nz ...] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# First a 64 x 32 x 32 wave runs NAGREE steps (500 on the GPU, 100 on the CPU) on
# `CPUThreads` and as many on the device, and the states are compared (the script exits
# non-zero if they differ by more than `TOL`, 1e-12, of each variable's scale; with
# `--mhd` the face-centred field too, and the same check is made with PPM and HLLD, and
# on a blast with outflow boundaries); the wave is also compared with `DualEnergy`. Then
# each grid (by default 128^3, AthenaK's CPU block, and on the GPU also 512 x 256 x 256,
# AthenaK's GPU mesh, run here as one block) is stepped `steps` times (default 500 on the GPU, 100 on the CPU) after two warm-up
# steps, and the throughput printed in million cell updates per second (Mzcps), each step
# a full SSP-RK2 step with its time step. The state must then still be finite (the field
# too, with `--mhd`), or the script exits non-zero: the long run checks that nothing
# breaks over many steps. The last grid runs again with `DualEnergy`, which is to stay above
# the speed AthenaK reports without one, 405 Mzcps and 190 with MHD (docs/performance.md).
# Hydrodynamics runs all of it again in single precision and with single-precision sweeps
# under a double-precision state (`flux_precision = Float32`), which must also conserve mass and
# energy to the round-off of double precision.

include(joinpath(@__DIR__, "common.jl"))

# The agreement tolerance. The kernels are the CPU's and are compared without fused
# multiply-adds (`common.jl`), so the arithmetic is the same and the states have agreed to the bit (but for `DualEnergy`, whose
# entropy takes the device's `exp` and `log`);
# the margin is for round-off that a compiler may move, grown over 500 steps.
const TOL = 1e-12

# Single and mixed precision (docs/hydrodynamics.md, "Precision"), for hydrodynamics: the keywords
# of the simulation and the tolerance of its agreement. The device takes other operations than the CPU (the
# quotient of its fast divide, fluxes summed as pairs), so the two differ by the round-off of
# Float32, grown over 500 steps; the wave has an amplitude of 0.1 there, since that round-off is
# measured against each variable's scale, and a momentum of 1e-3 would leave four digits.
const PRECISIONS = (("Float32", (; T=Float32), 3e-5),
                    ("Float32 sweeps", (; flux_precision=Float32), 1e-5))

const MHD = "--mhd" in ARGS_POS
args = filter(!=("--mhd"), ARGS_POS)
nsteps = length(args) >= 1 ? parse(Int, args[1]) : throughput_steps()
grids = length(args) >= 2 ? [Tuple(parse.(Int, split(a, ","))) for a in args[2:end]] :
        ON_GPU && !FAST ? [(128, 128, 128), (512, 256, 256)] : [(128, 128, 128)]
P = Honghu.Problems
const SCHEME = MHD ? "PLM(VanLeer) LLFMHD SSPRK2" : "PLM(VanLeer) LLF SSPRK2"
# The `test` of the JSON records: the name of the script that runs each case
# (`linear_wave_mhd_gpu.jl` runs this one with `--mhd`).
const TEST = MHD ? "linear_wave_mhd" : "linear_wave"
wave(nx, ny, nz; kw...) = first(P.linear_wave(; nx, ny, nz, mhd=MHD, reconstruction=PLM(VanLeer()),
                                              riemann=MHD ? LLFMHD() : LLF(), integrator=SSPRK2(),
                                              cfl=0.3, kw...))
println(MHD ? "MHD" : "hydrodynamics")

function mhd_blast()
    sim = Simulation(; n=(32, 24, 16), mhd=true, boundaries=Boundaries(Outflow()),
                     reconstruction=PLM())
    set_initial_conditions!(sim; vector_potential=(x, y, z) -> (0.1sinpi(2y), 0.05cospi(2z), 0.1sinpi(2x))) do x, y, z
        r2 = (x - 0.4)^2 + (y - 0.5)^2 + (z - 0.6)^2
        (rho=1.0 + 0.3x, vx=0.2, vz=-0.1, p=r2 < 0.04 ? 10.0 : 0.1, bx=0.5, by=0.2)
    end
    return sim
end

# With its state in Float64 and its sweeps in Float32 the device must conserve as Float64 does:
# with PPM and HLLC a compiler that fuses multiply-adds differently for the two cells of a face
# lost 1e-10 of the mass a step, so this runs with the arithmetic of a user's run. 1e-13 a step
# would show; the round-off of the sums over the cells is below 1e-14.
function conserves(nsteps=agreement_steps(200))
    dev = device_sim(() -> first(P.kelvin_helmholtz(; n=64, flux_precision=Float32, BUILD_KW...)))
    before = conserved_totals(dev)
    foreach(_ -> step!(dev), 1:nsteps)
    after = conserved_totals(dev)
    w = max(abs(after.mass / before.mass - 1), abs(after.energy_total / before.energy_total - 1))
    @printf("mixed precision, PPM HLLC, %d steps: mass and energy change by %.1e\n", nsteps, w)
    return w < 1e-12
end

# --- agreement ---------------------------------------------------------------
agrees = agreement(TEST, "64x32x32", SCHEME, () -> wave(64, 32, 32); tol=TOL)
agrees &= agreement(TEST, "64x32x32 DualEnergy", SCHEME * " DualEnergy",
                    () -> wave(64, 32, 32; dual_energy=DualEnergy()); tol=TOL)
if MHD
    agrees &= agreement(TEST, "64x32x32 PPM HLLD", "PPM HLLD SSPRK2",
                        () -> wave(64, 32, 32; reconstruction=PPM(), riemann=HLLD()); tol=TOL)
    agrees &= agreement(TEST, "outflow blast 32x24x16", "PLM(MC) HLLD SSPRK2, outflow", mhd_blast;
                        tol=TOL)
else
    for (name, kw, tol) in PRECISIONS
        global agrees &= agreement(TEST, "64x32x32 $name", "$SCHEME $name",
                                   () -> wave(64, 32, 32; amplitude=0.1, kw...); tol)
    end
    global agrees &= conserves()
end

# --- throughput --------------------------------------------------------------
finite = true
for (nx, ny, nz) in grids
    global finite &= throughput(TEST, "$(nx)x$(ny)x$(nz)", SCHEME,
                                () -> wave(nx, ny, nz; BUILD_KW...), nsteps)
end
MHD || for (name, kw, _) in PRECISIONS, (nx, ny, nz) in grids
    global finite &= throughput(TEST, "$(nx)x$(ny)x$(nz)", "$SCHEME $name",
                                () -> wave(nx, ny, nz; kw..., BUILD_KW...), nsteps)
end
let (nx, ny, nz) = last(grids)
    global finite &= throughput(TEST, "$(nx)x$(ny)x$(nz)", SCHEME * " DualEnergy",
                                () -> wave(nx, ny, nz; dual_energy=DualEnergy(), BUILD_KW...), nsteps)
end
finish(agrees, finite, nsteps)
