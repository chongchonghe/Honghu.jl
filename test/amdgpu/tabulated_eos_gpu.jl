#!/usr/bin/env julia
#
# A blast in CGS units with the cooling table's temperature (`TabulatedEOS`) on a GPU,
# or on the CPU: whole steps on the device path against `CPUThreads`, then the
# throughput. Not part of the test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/tabulated_eos_gpu.jl [n] [steps] [--backend=auto|cpu|amdgpu|cuda] [--json=PATH]
#
# On a GPU, set it up as the README of `test/amdgpu` says (`--project=test/gpu` on NVIDIA);
# without one (or with `--backend=cpu`) the same checks run on the CPU, on a smaller case
# (`common.jl` says what each backend compares).
#
# The gas is at 1e-24 g cm^-3 and 1e4 K, with a sphere at 1e7 K, in a box 10 pc across with
# outflow boundaries, its energies set from the temperature by the table's inverse
# (`eint_from_temperature`). `on_backend` moves the EOS with its table as a device array,
# so every EOS call of the step (conversion, floors, Riemann solvers, time step, and with
# MHD `pressure_to_eint`) runs on the device with the struct a kernel argument. Three cases
# run NAGREE steps (500 on the GPU, 100 on the CPU) on `CPUThreads` and as many on the
# device, each taking its own time step: PLM with HLLC and PPM with LLF at 64^3, and MHD
# (PLM, HLLD, the internal energy reconstructed) at 32x24x16. The CPU keeps subnormal
# numbers (`flush_subnormals = false`), as the GPU does: with the default flush the two
# differ where a momentum ahead of the blast underflows (1e-164 of its scale), which would
# hide any other difference. The states (and the face field) are compared variable by
# variable, the largest difference over the largest `|value|` of that variable. A kernel
# then reads the table itself on the device, `temperature` and `eint_from_temperature`
# over densities and energies across the table and past its edges, against the same calls
# on `CPUThreads`. The script exits non-zero past `TOL`. Then an `n^3` blast (default 256
# on the GPU, 128 on the CPU) with PLM and HLLC is stepped `steps` times (default 500 on
# the GPU, 100 on the CPU) after two warm-up steps, and the throughput printed in
# Mcell-updates per second; the state must then still be finite.

include(joinpath(@__DIR__, "common.jl"))

n = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_grid(gpu=256, cpu=128)
nsteps = length(ARGS_POS) >= 2 ? parse(Int, ARGS_POS[2]) : throughput_steps()
# The agreement asked of the device, the default of `test/amdgpu/CLAUDE.md`. The kernels are
# the CPU's, and the CPU keeps subnormals as the GPU does, so the steps have agreed to the
# bit; a difference could only come from the device's compilation of the arithmetic
# (without fused multiply-adds, `common.jl`), which 500 steps of a shock may grow.
const TOL = 1e-10
const TEST = "tabulated_eos"
const EOS = TabulatedEOS()   # the cooling table that comes with Honghu

function blast(nn; mhd=false, kw...)
    L = 10 * Honghu.CGS.parsec
    sim = Simulation(; n=nn, xhi=(L, L, L), eos=EOS, mhd, flush_subnormals=false, kw...)
    ic = (x, y, z) -> begin
        r2 = (x - 0.4L)^2 + (y - 0.5L)^2 + (z - 0.6L)^2
        (rho=1e-24 * (1 + x / L), vx=1e5, T=r2 < (0.1L)^2 ? 1e7 : 1e4)
    end
    if mhd
        # a uniform field along z of plasma beta about 1 in the ambient gas
        set_initial_conditions!(ic, sim; vector_potential=(x, y, z) -> (0.0, 0.0, 2e-6 * y))
    else
        set_initial_conditions!(ic, sim)
    end
    return sim
end

schemename(s) = join((nameof(typeof(x)) for x in (s.reconstruction, s.riemann, s.integrator)), " ") *
                (Honghu.has_mhd(s) ? " MHD" : "")

# --- agreement ---------------------------------------------------------------
agrees = true
for (grid, mk) in (("64^3", () -> blast(64; reconstruction=PLM(), riemann=HLLC())),
                   ("64^3", () -> blast(64; reconstruction=PPM(), riemann=LLF())),
                   ("32x24x16", () -> blast((32, 24, 16); mhd=true, reconstruction=PLM(),
                                            reconstruct_eint=true)))
    global agrees &= agreement(TEST, grid, schemename(mk()), mk; tol=TOL)
end

# The table read in a kernel, on the device and on `CPUThreads`.
@inline function table_lookup_cell!(i, j, k, Tout, eout, rho, e, eos)
    @inbounds begin
        r = rho[i, j, k]
        T = Honghu.temperature(eos, r, r * e[i, j, k])
        Tout[i, j, k] = T
        eout[i, j, k] = Honghu.eint_from_temperature(eos, r, T)
    end
    return nothing
end

function table_agreement()
    n1, n2, n3 = 64, 64, 4
    rho = [10.0^(-36 + 18 * (i - 1) / (n1 - 1)) for i in 1:n1, j in 1:n2, k in 1:n3]
    e = [10.0^(8 + 10 * (j - 1) / (n2 - 1)) * (1 + 0.1k) for i in 1:n1, j in 1:n2, k in 1:n3]
    box = (1:n1, 1:n2, 1:n3)
    out = map(b -> begin
        mv(A) = Honghu.to_backend(b, A)
        T, E = mv(zero(rho)), mv(zero(rho))
        Honghu.launch!(b, box, table_lookup_cell!, T, E, mv(rho), mv(e), Honghu._tables_to(b, EOS))
        (Array(T), Array(E))
    end, (Honghu.CPUThreads(), DEVICE))
    (Th, Eh), (Td, Ed) = out
    same = Td == Th && Ed == Eh
    w = max(reldiff(Td, Th), reldiff(Ed, Eh))
    grid = "$(n1)x$(n2)x$(n3)"
    @printf("table lookups %s: identical %s, max diff / scale %.2e\n", grid, same, w)
    return record_agreement!(TEST, grid, "temperature eint_from_temperature", 1, same, w, TOL)
end
agrees &= table_agreement()

# --- throughput --------------------------------------------------------------
finite = throughput(TEST, "$(n)^3", schemename(blast(8; reconstruction=PLM(), riemann=HLLC())),
                    () -> blast(n; reconstruction=PLM(), riemann=HLLC(), BUILD_KW...), nsteps)
finish(agrees, finite, nsteps)
