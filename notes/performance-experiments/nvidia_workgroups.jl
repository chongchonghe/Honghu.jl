# The time each kernel of a step takes on an NVIDIA GPU, for each workgroup box:
#
#   julia --project=test/gpu -t 8 notes/performance-experiments/nvidia_workgroups.jl sedov|mhd [n] [box ...]
#
# A box is `32,8,1`; `ka` leaves the choice to KernelAbstractions and `mi` is
# `MI250X_WORKGROUPS`. The times are the device's own, from CUPTI: the wall time of a step
# also holds what the host does, which on a shared node varied by 40% between runs. The
# table of `docs/performance.md`, "On a GPU", is this script's, on an A100 and an H200.

using Honghu, KernelAbstractions, CUDA, Printf

const CASE = ARGS[1]
const N = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 256
const BOXES = length(ARGS) > 2 ? ARGS[3:end] :
              ["ka", "mi", "32,2,4", "32,4,2", "16,4,4", "64,2,2", "16,8,2", "16,2,8", "64,4,1", "32,8,1"]
const STEPS = 10

backend(s) = s == "ka" ? Honghu.KABackend(CUDABackend()) :
             s == "mi" ? Honghu.KABackend(CUDABackend(); Honghu.MI250X_WORKGROUPS...) :
             Honghu.KABackend(CUDABackend(); workgroupsize=Tuple(parse.(Int, split(s, ","))))
steps!(sim, m) = (foreach(_ -> step!(sim), 1:m); CUDA.synchronize())
kernel(name) = (m = match(r"_([a-z0-9_]+?)_(?:cell|face)_", name); m === nothing ? "other" : m[1])

function main()
    P = Honghu.Problems
    host = CASE == "mhd" ?
           P.linear_wave(; nx=N, ny=N, nz=N, mhd=true, reconstruction=PLM(VanLeer()), riemann=LLFMHD(),
                         integrator=SSPRK2(), cfl=0.3, tile=nothing)[1] :
           P.sedov_blast(; n=N, reconstruction=PPM(), tile=nothing)[1]
    println(CUDA.name(CUDA.device()), "  ", CASE, "  ", N, "^3, ms of the device per step")
    for box in BOXES
        sim = Honghu.on_backend(host, backend(box))
        steps!(sim, 3)
        d = (CUDA.@profile steps!(sim, STEPS)).device
        ms = Dict{String,Float64}()
        for i in eachindex(d.start)
            k = kernel(String(d.name[i]))
            ms[k] = get(ms, k, 0.0) + 1e3 * (d.stop[i] - d.start[i]) / STEPS
        end
        @printf("%-7s %7.2f |", box, sum(values(ms)))
        for (k, t) in sort(collect(ms); by=last, rev=true)[1:6]
            @printf(" %s %.2f", k, t)
        end
        println()
        sim = nothing
        GC.gc()
        CUDA.reclaim()
    end
end
main()
