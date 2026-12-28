# What the scripts of `test/amdgpu` share: the choice of backend, the JSON records, the
# agreement check and the throughput loop. A script `include`s it first, then reads its
# positional arguments from `ARGS_POS` and sizes its default case by `ON_GPU`.
#
# `--backend=auto|cpu|amdgpu` (default `auto`) picks where the step runs. `auto` takes the
# AMD GPU on a machine that has one and the CPU otherwise, and stops with an error, as
# `amdgpu` does, when the machine has a GPU that AMDGPU.jl cannot use. The same script then
# runs on both, as AthenaK's one source runs on every Kokkos backend:
#
# - on the GPU, the agreement check runs the steps on the device and on `CPUThreads`;
#   the throughput runs on the device, untiled;
# - on the CPU, the agreement check runs them through KernelAbstractions' CPU backend
#   (the device path: the same `on_backend`, launches and reductions) and on
#   `CPUThreads`; the throughput runs `CPUThreads` with its default tiling, the CPU's own
#   path. Its records are named `<name>_cpu`, so that a collector keying on `test`,
#   `grid` and `scheme` never compares them with the GPU's.
#
# `--fast` makes any script a smoke test for use while developing: 10 steps, and
# throughput grids of at most 128^3. It misses what needs steps to show, a slow drift or a
# branch rarely taken, so the full run is the one for a pull request. Each script takes its
# defaults from `agreement_steps`, `throughput_steps` and `throughput_grid` below, which
# know about it, so without the flag nothing changes. Its records are named `<name>_fast`
# (`<name>_cpu_fast`), so that they are never compared with the full run's.
#
# Either agreement passes when the largest difference over each variable's scale is within
# the script's tolerance (CLAUDE.md here); whether the two are identical is recorded.

using Honghu, KernelAbstractions, Printf
import FFTW                # the transforms of self-gravity on the CPU's side of a comparison

# --- arguments ---------------------------------------------------------------
# `--json=PATH`, `--backend=NAME` and `--fast` anywhere among the arguments; the rest, in order,
# are the script's own (`ARGS_POS`, flags such as `--mhd` included).
function _option(prefix, default)
    i = findlast(startswith(prefix), ARGS)
    return i === nothing ? default : ARGS[i][(length(prefix) + 1):end]
end
const JSONPATH = _option("--json=", nothing)
const BACKEND_NAME = _option("--backend=", "auto")
BACKEND_NAME in ("auto", "cpu", "amdgpu") ||
    error("--backend=$BACKEND_NAME: the backends are auto, cpu and amdgpu")
const FAST = "--fast" in ARGS
const ARGS_POS = [a for a in ARGS
                  if !startswith(a, "--json=") && !startswith(a, "--backend=") && a != "--fast"]

# --- backend -----------------------------------------------------------------
# `auto` is decided by the machine and the job, not by whether AMDGPU.jl works: the GPU
# when the job was given one (Slurm's `--gres=gpu`, or ROCm's device mask) or the AMD
# kernel driver's `/dev/kfd` is there, the CPU otherwise, without loading AMDGPU.jl. A GPU
# node where AMDGPU.jl cannot use the device (ROCm not loaded, no `LocalPreferences.toml`)
# is then an error, not a silent run on the CPU that the collector, which passes no
# `--backend`, would count as a pass; and `AMDGPU.functional()` alone cannot tell, being
# true on a login node with ROCm loaded and no device.
_gpu_env(v) = !(get(ENV, v, "") in ("", "-1"))
const GPU_ALLOCATED = any(_gpu_env, ("SLURM_JOB_GPUS", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"))
const ON_GPU = BACKEND_NAME == "amdgpu" ||
               (BACKEND_NAME == "auto" && (GPU_ALLOCATED || ispath("/dev/kfd")))
const NO_GPU_HINT = "load ROCm and tell AMDGPU.jl to use it (README of `test/amdgpu`), " *
                    "or pass --backend=cpu to run on the CPU"
ON_GPU && @eval Main using AMDGPU
# (a statement of its own: the module a `using` defines is seen only by the statements after it)
function _gpu_usable()
    try
        return Main.AMDGPU.functional() && !isempty(Main.AMDGPU.devices())
    catch err   # `devices()` throws `hipErrorNoDevice` where there is none
        @error "AMDGPU" exception = err
        return false
    end
end
ON_GPU && !_gpu_usable() && error("AMDGPU finds no usable GPU on this machine: $NO_GPU_HINT")

# One Honghu program on a GPU at a time: a second would slow the throughput of both, and
# neither would say so. The lock is a file per user and GPU in /tmp, so that it holds between
# worktrees and not between the GPUs of a node, and the kernel releases it when the process
# ends. `test/ci-gpu.sh` holds the same lock (same path) while it runs the scripts, and says
# so in `HONGHU_GPU_LOCKED`.
function lock_gpu()
    id = zeros(UInt8, 32)
    pci = GC.@preserve id begin
        Main.AMDGPU.HIP.hipDeviceGetPCIBusId(pointer(id), length(id), Main.AMDGPU.device().device)
        lowercase(unsafe_string(pointer(id)))
    end
    path = "/tmp/honghu-gpu-$(Libc.getuid())-$pci.lock"
    io = open(path, "a")
    # LOCK_EX | LOCK_NB, in a loop, so that Ctrl-C still stops the wait
    trylock() = ccall(:flock, Cint, (Cint, Cint), fd(io), 2 | 4) == 0
    trylock() && return io
    println("waiting for another Honghu program to leave the GPU (lock: $path)")
    while !trylock()
        sleep(1)
    end
    return io
end
const GPU_LOCK = ON_GPU && !haskey(ENV, "HONGHU_GPU_LOCKED") ? lock_gpu() : nothing   # open until the end

# The backend the agreement check runs against `CPUThreads`.
const DEVICE = ON_GPU ? Honghu.KABackend(Main.AMDGPU.ROCBackend(); Honghu.MI250X_WORKGROUPS...) :
               Honghu.KABackend(KernelAbstractions.CPU())
const DEVICE_LABEL = ON_GPU ? "GPU" : "KernelAbstractions CPU"
# The keywords a throughput problem is built with: one untiled box on the device, the
# default tiling on the CPU.
const BUILD_KW = ON_GPU ? (; tile=nothing) : (;)
# Steps of the agreement check: on the GPU long enough that a difference in a branch
# rarely taken shows, or that round-off grows past round-off; on the CPU, where the two
# run the same arithmetic, any difference shows at once, and the device path through
# KernelAbstractions' CPU backend is slow. A script with a costly case takes fewer. A
# script whose case needs a number of its own takes it through `agreement_steps`, and one
# with an event at some step places it by the number of steps, so that `--fast` keeps it.
const FAST_STEPS = 10
agreement_steps(full; fast=FAST_STEPS) = FAST ? fast : full
const NAGREE = agreement_steps(ON_GPU ? 500 : 100)
# The defaults of the throughput runs: the steps, and the cells along each side.
throughput_steps() = FAST ? FAST_STEPS : ON_GPU ? 500 : 100
function throughput_grid(; gpu, cpu)
    n = ON_GPU ? gpu : cpu
    return FAST ? min(n, 128) : n
end

testname(name) = name * (ON_GPU ? "" : "_cpu") * (FAST ? "_fast" : "")
synchronize() = ON_GPU ? KernelAbstractions.synchronize(DEVICE.backend) : nothing

println(ON_GPU ? "device: $(Main.AMDGPU.device())" : "device: CPU",
        "   threads: ", Threads.nthreads(), "   backend: ", ON_GPU ? "amdgpu" : "cpu",
        ON_GPU ? "   HIP: $(Main.AMDGPU.HIP.runtime_version())" : "")
FAST && println("fast mode: a smoke test of $FAST_STEPS steps, not the check for a pull request")

# --- JSON records ------------------------------------------------------------
# Each result also goes to JSONPATH as a JSON array of records, rewritten after each
# one, so a crash keeps what came before (CLAUDE.md here has the fields).
const RECORDS = String[]
jsonval(x::Nothing) = "null"
jsonval(x::Bool) = string(x)
jsonval(x::Integer) = string(x)
jsonval(x::Real) = isfinite(x) ? string(Float64(x)) : "null"
jsonval(x::AbstractString) = "\"" * escape_string(x) * "\""
# `test` is the script's name; `testname` marks the CPU's records and those of `--fast`.
function record!(; test, kw...)
    kw = (; test=testname(test), kw..., backend=ON_GPU ? "amdgpu" : "cpu")
    push!(RECORDS, "{" * join(("\"$k\": $(jsonval(v))" for (k, v) in pairs(kw)), ", ") * "}")
    JSONPATH === nothing || write(JSONPATH, "[\n  " * join(RECORDS, ",\n  ") * "\n]\n")
    return nothing
end

# --- agreement ---------------------------------------------------------------
# The largest difference of `a` from `b` over the scale of `b`; a quantity that is zero
# everywhere (a momentum across a 1D or 2D run) has no scale, and its difference is then
# taken as it is.
function reldiff(a, b)
    d, sc = maximum(abs, a .- b; init=0.0), maximum(abs, b; init=0.0)
    return sc > 0 ? d / sc : d
end

# A simulation's state on the host, whichever backend it is on.
host_sim(sim) = Honghu.on_backend(sim, Honghu.CPUThreads())

# The largest `reldiff` of any variable of the host copy `host` of a device simulation from
# `cpu`'s (with radiation of any variable of `R`, with MHD of any face-field component,
# with `DualEnergy` of the entropy), and whether the two are identical.
function state_diff(host, cpu)
    a, b = host.U, cpu.U
    w = maximum(reldiff(view(a, v, :, :, :), view(b, v, :, :, :)) for v in axes(b, 1))
    same = a == b
    if Honghu.has_mhd(cpu)
        for d in 1:3
            w = max(w, reldiff(host.B[d], cpu.B[d]))
            same &= host.B[d] == cpu.B[d]
        end
    end
    if Honghu.has_radiation(cpu)
        w = max(w, maximum(reldiff(view(host.R, v, :, :, :), view(cpu.R, v, :, :, :)) for v in axes(cpu.R, 1)))
        same &= host.R == cpu.R
    end
    if Honghu.has_dual_energy(cpu)      # the entropy, which most cells do not show in `U`
        a, b = (view(s.hw.dual.K, 1, Honghu.interior_box(s.grid)...) for s in (host, cpu))
        w = max(w, reldiff(a, b))
        same &= a == b
    end
    return w, same
end

# `mk()` is built twice: one copy steps on `CPUThreads`, the other is moved to DEVICE and
# steps there, each taking its own time step, `nsteps` steps. `after(step, cpu, dev)`, if
# given, runs after each step, on both. Returns the two and the time each took.
function run_pair(mk; nsteps=NAGREE, after=nothing)
    cpu = mk()
    dev = Honghu.on_backend(mk(), DEVICE)
    tc = tg = 0.0
    for s in 1:nsteps
        tc += @elapsed step!(cpu)
        tg += @elapsed (step!(dev); synchronize())
        after === nothing || after(s, cpu, dev)
    end
    return cpu, dev, tc, tg
end

# Writes an agreement record and returns whether it passes: `w` within `tol` (a NaN fails).
function record_agreement!(test, grid, scheme, steps, same, w, tol; fields...)
    record!(; test, kind="agreement", grid, scheme, steps, mzcps=nothing, bit_identical=same,
            max_rel_diff=w, tolerance=tol, fields...)
    return w <= tol
end

# `run_pair` and `state_diff` of `mk()`, printed and recorded. `note(cpu, dev, host)`, if
# given, returns a string printed after the result. Returns whether it is within `tol`.
function agreement(test, grid, scheme, mk; tol, nsteps=NAGREE, note=nothing)
    cpu, dev, _, _ = run_pair(mk; nsteps)
    host = host_sim(dev)
    w, same = state_diff(host, cpu)
    if Honghu.has_mhd(cpu)
        @printf("%s: max |div b| %.2e on the %s\n", grid, maximum(abs, Honghu.divergence_b(dev)),
                DEVICE_LABEL)
    end
    @printf("%s %s, %d steps: identical %s, max diff / scale %.2e, t = %.6e vs %.6e%s\n",
            grid, scheme, nsteps, same, w, dev.t, cpu.t, note === nothing ? "" : ", " * note(cpu, dev, host))
    return record_agreement!(test, grid, scheme, nsteps, same, w, tol)
end

# --- throughput --------------------------------------------------------------
# The simulation a throughput run steps: `mk()` moved to the GPU, its host copy freed
# before the device steps (a one-GCD job has an eighth of the node's memory), or `mk()`
# itself on the CPU.
function device_sim(mk)
    sim = mk()
    ON_GPU || return sim
    dev = Honghu.on_backend(sim, DEVICE)
    sim = nothing
    GC.gc()
    return dev
end

# `warmup` steps (compiling the kernels), then `nsteps` steps timed; returns the time.
function timed_steps!(dev, nsteps; warmup=2)
    for _ in 1:warmup
        step!(dev)
    end
    synchronize()
    return @elapsed begin
        for _ in 1:nsteps
            step!(dev)
        end
        synchronize()
    end
end

# Whether the state (and with MHD the field) is finite, reduced where it lives: no copy to
# the host.
finite_state(dev) = isfinite(dev.t) && all(isfinite, dev.U) &&
                    (!Honghu.has_mhd(dev) || all(d -> all(isfinite, dev.B[d]), 1:3)) &&
                    (!Honghu.has_radiation(dev) || all(isfinite, dev.R))

# `mk()` builds the simulation (with BUILD_KW); it is moved to the GPU, or stays on the
# CPU, stepped twice to warm up and then `nsteps` times, timed. Returns whether the state
# is still finite.
function throughput(test, grid, scheme, mk, nsteps)
    dev = device_sim(mk)
    ncells = prod(dev.grid.n)
    t = timed_steps!(dev, nsteps)
    finite = finite_state(dev)
    mzcps = ncells * nsteps / t / 1e6
    @printf("%s %s, %d steps: %.4f s per step, %.1f Mzcps, floors %d, finite %s, t = %.6e\n",
            grid, scheme, nsteps, t / nsteps, mzcps, nrepaired(dev), finite, dev.t)
    record!(; test, kind="throughput", grid, scheme, steps=nsteps, mzcps,
            s_per_step=t / nsteps, floors=nrepaired(dev), finite)
    dev = nothing
    GC.gc()
    return finite
end

# The last lines of a script, and its exit code.
function finish(agrees, finite, nsteps)
    println(agrees ? "$DEVICE_LABEL AGREES WITH CPU" : "$DEVICE_LABEL DIFFERS FROM CPU")
    finite || println("THE STATE IS NOT FINITE AFTER $nsteps STEPS")
    exit(agrees && finite ? 0 : 1)
end
