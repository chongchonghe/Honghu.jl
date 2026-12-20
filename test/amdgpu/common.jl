# What every script of `test/amdgpu` shares: the choice of backend, the JSON records, the
# agreement check and the throughput loop. A script `include`s it first, then reads its
# positional arguments from `ARGS_POS` and sizes its default case by `ON_GPU`.
#
# `--backend=auto|cpu|amdgpu` (default `auto`) picks where the step runs. `auto` takes the
# AMD GPU when AMDGPU.jl loads and finds one, and the CPU otherwise, unless the job was
# given a GPU (below); `amdgpu` stops with an error when there is none. The same script then runs on both, as AthenaK's one source
# runs on every Kokkos backend:
#
# - on the GPU, the agreement check runs the steps on the device and on `CPUThreads`, and
#   passes within 1e-12 of each variable's scale (the device may fuse multiply-adds);
#   the throughput runs on the device, untiled;
# - on the CPU, the agreement check runs them through KernelAbstractions' CPU backend
#   (the device path: the same `on_backend`, launches and reductions) and on
#   `CPUThreads`, and passes only if the two are identical, as `test/test_portable.jl`
#   requires; the throughput runs `CPUThreads` with its default tiling, the CPU's own
#   path. Its records are named `<name>_cpu`, so that a collector keying on `test`,
#   `grid` and `scheme` never compares them with the GPU's.

using Honghu, KernelAbstractions, Printf

# --- arguments ---------------------------------------------------------------
# `--json=PATH` and `--backend=NAME` anywhere among the arguments; the rest, in order,
# are the script's own (`ARGS_POS`, flags such as `--mhd` included).
function _option(prefix, default)
    i = findlast(startswith(prefix), ARGS)
    return i === nothing ? default : ARGS[i][(length(prefix) + 1):end]
end
const JSONPATH = _option("--json=", nothing)
const BACKEND_NAME = _option("--backend=", "auto")
BACKEND_NAME in ("auto", "cpu", "amdgpu") ||
    error("--backend=$BACKEND_NAME: the backends are auto, cpu and amdgpu")
const ARGS_POS = [a for a in ARGS if !startswith(a, "--json=") && !startswith(a, "--backend=")]

# --- backend -----------------------------------------------------------------
# A job that its scheduler gave a GPU (Slurm's `--gres=gpu`, or ROCm's device mask) is
# meant to run on it, and the collector passes no `--backend`: there `auto` requires the
# GPU as `amdgpu` does, so a ROCm that fails to load fails the run instead of quietly
# measuring the CPU under `<name>_cpu`.
_gpu_env(v) = !(get(ENV, v, "") in ("", "-1"))
const GPU_ALLOCATED = any(_gpu_env, ("SLURM_JOB_GPUS", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"))
const REQUIRE_GPU = BACKEND_NAME == "amdgpu" || (BACKEND_NAME == "auto" && GPU_ALLOCATED)
# AMDGPU.jl is loaded only when a GPU may be asked for, and `auto` with no GPU allocated
# takes a failure to load it (no package in the environment, no ROCm on the machine) as
# "no GPU".
function _load_amdgpu()
    try
        @eval Main using AMDGPU
        return true
    catch err
        REQUIRE_GPU && rethrow()
        @info "AMDGPU.jl does not load; running on the CPU" exception = (err, catch_backtrace())
        return false
    end
end
function _functional()
    Main.AMDGPU.functional() && return true
    REQUIRE_GPU && error("AMDGPU is not functional on this machine" *
                         (BACKEND_NAME == "auto" ? ", though the job was given a GPU" : ""))
    @info "AMDGPU.jl finds no usable GPU; running on the CPU"
    return false
end
# (two statements: the module a `using` defines is seen only by the statements after it)
const HAVE_AMDGPU = BACKEND_NAME != "cpu" && _load_amdgpu()
const ON_GPU = HAVE_AMDGPU && _functional()
# The backend the agreement check runs against `CPUThreads`.
const DEVICE = ON_GPU ? Honghu.KABackend(Main.AMDGPU.ROCBackend(); Honghu.MI250X_WORKGROUPS...) :
               Honghu.KABackend(KernelAbstractions.CPU())
const DEVICE_LABEL = ON_GPU ? "GPU" : "KernelAbstractions CPU"
# The keywords a throughput problem is built with: one untiled box on the device, the
# default tiling on the CPU.
const BUILD_KW = ON_GPU ? (; tile=nothing) : (;)
# Steps of the agreement check: on the GPU long enough that a difference in a branch
# rarely taken shows, or that round-off grows past round-off; on the CPU, where the two
# must be identical, any difference shows at once, and the device path through
# KernelAbstractions' CPU backend is slow.
const NAGREE = ON_GPU ? 500 : 100

testname(name) = ON_GPU ? name : name * "_cpu"
synchronize() = ON_GPU ? KernelAbstractions.synchronize(DEVICE.backend) : nothing

println(ON_GPU ? "device: $(Main.AMDGPU.device())" : "device: CPU",
        "   threads: ", Threads.nthreads(), "   backend: ", ON_GPU ? "amdgpu" : "cpu")

# --- JSON records ------------------------------------------------------------
# Each result also goes to JSONPATH as a JSON array of records, rewritten after each
# one, so a crash keeps what came before (CLAUDE.md here has the fields).
const RECORDS = String[]
jsonval(x::Nothing) = "null"
jsonval(x::Bool) = string(x)
jsonval(x::Integer) = string(x)
jsonval(x::Real) = isfinite(x) ? string(Float64(x)) : "null"
jsonval(x::AbstractString) = "\"" * escape_string(x) * "\""
function record!(; kw...)
    kw = (; kw..., backend=ON_GPU ? "amdgpu" : "cpu")
    push!(RECORDS, "{" * join(("\"$k\": $(jsonval(v))" for (k, v) in pairs(kw)), ", ") * "}")
    JSONPATH === nothing || write(JSONPATH, "[\n  " * join(RECORDS, ",\n  ") * "\n]\n")
    return nothing
end

# --- agreement ---------------------------------------------------------------
# `mk()` builds the simulation; it runs NAGREE steps on `CPUThreads` and NAGREE on
# DEVICE, each taking its own time step, and the result is the largest difference of any
# variable (and with MHD of any field component) over its scale. Returns whether the
# check passed.
function agreement(test, grid, scheme, mk)
    cpu = mk()
    dev = Honghu.on_backend(mk(), DEVICE)
    for _ in 1:NAGREE
        step!(cpu)
        step!(dev)
    end
    host = Honghu.on_backend(dev, Honghu.CPUThreads())
    a, b = host.U, cpu.U
    w = maximum(maximum(abs, a[v, :, :, :] .- b[v, :, :, :]) / maximum(abs, b[v, :, :, :])
                for v in axes(b, 1))
    same = a == b
    if Honghu.has_mhd(cpu)
        for d in 1:3
            w = max(w, maximum(abs, host.B[d] .- cpu.B[d]) / max(maximum(abs, cpu.B[d]), eps()))
            same &= host.B[d] == cpu.B[d]
        end
        @printf("%s: max |div b| %.2e on the %s\n", grid, maximum(abs, Honghu.divergence_b(dev)),
                DEVICE_LABEL)
    end
    @printf("%s, %d steps: identical %s, max diff / scale %.2e, t = %.6e vs %.6e\n",
            grid, NAGREE, same, w, dev.t, cpu.t)
    record!(; test=testname(test), kind="agreement", grid, scheme, steps=NAGREE,
            mzcps=nothing, bit_identical=same, max_rel_diff=w)
    return ON_GPU ? w <= 1e-12 : same
end

# --- throughput --------------------------------------------------------------
# `mk()` builds the simulation (with BUILD_KW); it is moved to the GPU, or stays on the
# CPU, stepped twice to warm up and then `nsteps` times, timed. Returns whether the state
# is still finite.
function throughput(test, grid, scheme, mk, nsteps)
    sim = mk()
    if ON_GPU
        dev = Honghu.on_backend(sim, DEVICE)
        sim = nothing
        GC.gc()
    else
        dev = sim
    end
    ncells = prod(dev.grid.n)
    step!(dev)
    step!(dev)
    synchronize()
    t = @elapsed begin
        for _ in 1:nsteps
            step!(dev)
        end
        synchronize()
    end
    # reduced where the state lives: no copy to the host
    finite = isfinite(dev.t) && all(isfinite, dev.U) &&
             (!Honghu.has_mhd(dev) || all(d -> all(isfinite, dev.B[d]), 1:3))
    mzcps = ncells * nsteps / t / 1e6
    @printf("%s %s, %d steps: %.4f s per step, %.1f Mzcps, floors %d, finite %s, t = %.6e\n",
            grid, scheme, nsteps, t / nsteps, mzcps, nrepaired(dev), finite, dev.t)
    record!(; test=testname(test), kind="throughput", grid, scheme, steps=nsteps, mzcps,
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
