#!/usr/bin/env julia
#
# A blast in CGS units with the cooling table's temperature (`TabulatedEOS`) on an AMD GPU:
# whole steps on the device against the CPU, then the device's throughput. Not part of the
# test suite:
#
#   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=test/amdgpu -t 8 test/amdgpu/tabulated_eos_gpu.jl [n] [steps] [--json=PATH]
#
# ROCm must be loaded and AMDGPU told to use it (README of `test/amdgpu`).
#
# The gas is at 1e-24 g cm^-3 and 1e4 K, with a sphere at 1e7 K, in a box 10 pc across with
# outflow boundaries, its energies set from the temperature by the table's inverse
# (`eint_from_temperature`). `on_backend` moves the EOS with its table as a device array,
# so every EOS call of the step (conversion, floors, Riemann solvers, time step, and with
# MHD `pressure_to_eint`) runs on the device with the struct a kernel argument. Three cases
# run 500 steps on the CPU (`CPUThreads`) and 500 on the GPU, each taking its own time
# step: PLM with HLLC and PPM with LLF at 64^3, and MHD (PLM, HLLD, the internal energy
# reconstructed) at 32x24x16. The CPU keeps subnormal numbers (`flush_subnormals =
# false`), as the GPU does: with the default flush the two differ where a momentum ahead of
# the blast underflows (1e-164 of its scale), which would hide any other difference. The
# states (and the face field) are compared variable by variable, the largest difference
# over the largest `|value|` of that variable. A kernel then reads the table itself on the
# device, `temperature` and `eint_from_temperature` over densities and energies across the
# table and past its edges, against the same calls on the host. The script exits non-zero
# past `TOL`. Then an `n^3` blast (default 256) with PLM and HLLC is
# stepped `steps` times (default 500) on the GPU after two warm-up steps, and the
# throughput printed in Mcell-updates per second; the state must then still be finite.

using Honghu, AMDGPU, KernelAbstractions, Printf

jsonarg = findfirst(startswith("--json="), ARGS)
jsonpath = jsonarg === nothing ? nothing : ARGS[jsonarg][(length("--json=") + 1):end]
args = [a for a in ARGS if !startswith(a, "--json=")]
records = String[]
jsonval(x::Nothing) = "null"
jsonval(x::Bool) = string(x)
jsonval(x::Integer) = string(x)
jsonval(x::Real) = isfinite(x) ? string(Float64(x)) : "null"
jsonval(x::AbstractString) = "\"" * escape_string(x) * "\""
function record!(; kw...)
    push!(records, "{" * join(("\"$k\": $(jsonval(v))" for (k, v) in kw), ", ") * "}")
    jsonpath === nothing || write(jsonpath, "[\n  " * join(records, ",\n  ") * "\n]\n")
    return nothing
end

AMDGPU.functional() || error("AMDGPU is not functional on this machine")
n = length(args) >= 1 ? parse(Int, args[1]) : 256
nsteps = length(args) >= 2 ? parse(Int, args[2]) : 500
const NAGREE = 500
# The agreement asked of the device, the default of `test/amdgpu/CLAUDE.md`. The kernels are
# the CPU's, and the CPU keeps subnormals as the GPU does, so the steps have agreed to the
# bit; a difference could only come from the device's compilation of the arithmetic
# (fused multiply-adds), which 500 steps of a shock may grow.
const TOL = 1e-10
const TEST = "tabulated_eos"
gpu = Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...)
const EOS = TabulatedEOS()   # the cooling table that comes with Honghu

println("device: ", AMDGPU.device(), "   threads: ", Threads.nthreads())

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

schemename(s) = join((nameof(typeof(x)) for x in (s.reconstruction, s.riemann, s.integrator)), " ")

# --- agreement ---------------------------------------------------------------
function agreement(grid, mk)
    cpu = mk()
    dev = Honghu.on_backend(mk(), gpu)
    for _ in 1:NAGREE
        step!(cpu)
        step!(dev)
    end
    host = Honghu.on_backend(dev, Honghu.CPUThreads())
    a, b = host.U, cpu.U
    w = maximum(maximum(abs, a[v, :, :, :] .- b[v, :, :, :]) /
                max(maximum(abs, b[v, :, :, :]), floatmin()) for v in axes(b, 1))
    same = a == b
    if Honghu.has_mhd(cpu)
        for d in 1:3
            w = max(w, maximum(abs, host.B[d] .- cpu.B[d]) / max(maximum(abs, cpu.B[d]), floatmin()))
            same &= host.B[d] == cpu.B[d]
        end
    end
    scheme = schemename(cpu) * (Honghu.has_mhd(cpu) ? " MHD" : "")
    @printf("%s %s, %d steps: identical %s, max diff / scale %.2e, t = %.6e vs %.6e\n",
            grid, scheme, NAGREE, same, w, dev.t, cpu.t)
    record!(; test=TEST, kind="agreement", grid, scheme, steps=NAGREE, mzcps=nothing,
            bit_identical=same, max_rel_diff=w, tolerance=TOL)
    return isfinite(w) ? w : Inf
end

worst = max(agreement("64^3", () -> blast(64; reconstruction=PLM(), riemann=HLLC())),
            agreement("64^3", () -> blast(64; reconstruction=PPM(), riemann=LLF())),
            agreement("32x24x16", () -> blast((32, 24, 16); mhd=true, reconstruction=PLM(),
                                               reconstruct_eint=true)))

# The table read in a kernel, on the device and on the host.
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
    end, (Honghu.CPUThreads(), gpu))
    (Th, Eh), (Td, Ed) = out
    same = Td == Th && Ed == Eh
    w = max(maximum(abs, Td .- Th) / maximum(abs, Th), maximum(abs, Ed .- Eh) / maximum(abs, Eh))
    grid = "$(n1)x$(n2)x$(n3)"
    @printf("table lookups %s: identical %s, max diff / scale %.2e\n", grid, same, w)
    record!(; test=TEST, kind="agreement", grid, scheme="temperature eint_from_temperature",
            steps=1, mzcps=nothing, bit_identical=same, max_rel_diff=w, tolerance=TOL)
    return isfinite(w) ? w : Inf
end
worst = max(worst, table_agreement())

# --- throughput --------------------------------------------------------------
sim = blast(n; reconstruction=PLM(), riemann=HLLC(), tile=nothing)
scheme = schemename(sim)
dev = Honghu.on_backend(sim, gpu)
sim = nothing
GC.gc()
step!(dev)
step!(dev)
AMDGPU.synchronize()
t = @elapsed begin
    for _ in 1:nsteps
        step!(dev)
    end
    AMDGPU.synchronize()
end
finite = isfinite(dev.t) && all(isfinite, dev.U)
@printf("%d^3 %s, %d steps: %.4f s per step, %.1f Mcell-updates/s, floors %d, finite %s, t = %.6e\n",
        n, scheme, nsteps, t / nsteps, n^3 * nsteps / t / 1e6, nrepaired(dev), finite, dev.t)
record!(; test=TEST, kind="throughput", grid="$(n)^3", scheme, steps=nsteps,
        mzcps=n^3 * nsteps / t / 1e6, s_per_step=t / nsteps, floors=nrepaired(dev), finite)
println(worst <= TOL ? "GPU AGREES WITH CPU" : "GPU DIFFERS FROM CPU")
finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS")
exit(worst <= TOL && finite ? 0 : 1)
