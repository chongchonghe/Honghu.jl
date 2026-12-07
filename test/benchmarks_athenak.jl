#!/usr/bin/env julia
#
# Honghu on the problem of AthenaK's performance table (Stone et al. 2024, arXiv:2409.16053,
# Table 1): the 3D linear wave, hydrodynamics and MHD, on one 128^3 block, in cell updates per
# second. Not part of the test suite: run directly, and paste the table into docs/performance.md.
#
#   julia --project=. test/benchmarks_athenak.jl [--threads=a,b,...] [--steps=N]
#
# The driver starts one Julia process per thread count (by default all cores, and the
# performance cores alone where the CPU has two kinds), runs the worker in it, and prints the
# table with AthenaK's published CPU numbers beside the measured rows (docs/performance.md), then
# the README's table: the solvers as rows and this CPU, all cores, AthenaK's scheme, as column.
#
# The setup is AthenaK's inputs/tests/linear_wave_{hydro,mhd}.athinput (commit c5a0d7f) with
# the mesh and the MeshBlock set to 128^3: the box [0, 3] x [0, 1.5] x [0, 1.5], the left
# fast (MHD) or sound (hydro) wave of amplitude 1e-3, PLM, LLF and RK2 (SSP-RK2), a Courant
# number of 0.3 in AthenaK's rule, dt = 0.3 min_d(dx_d / s_d). Honghu's closest scheme is the
# first row of each thread count; its default (PPM, HLLC or HLLD) the second.
#
# Each measurement is the mean over `--steps` steps (10 by default) after two warm-up steps,
# the best of three such runs; AthenaK's number is the mean over a whole run.

using Printf

const SCRIPT = @__FILE__
const N = 128

function opt(name, default)
    i = findfirst(a -> startswith(a, "--$name="), ARGS)
    return i === nothing ? default : split(ARGS[i], "=")[2]
end

# only the worker loads Honghu; the driver just starts workers
if "--worker" in ARGS
    using Honghu
end

# ---------------------------------------------------------------------------------------
# Worker: one thread count, every case, one line per case on stdout

function worker(nsteps)
    P = Honghu.Problems
    # Honghu's directional-sum Courant number that gives AthenaK's step on a 128^3 grid of
    # the 3 x 1.5 x 1.5 box: cfl / sum_d(s/dx_d) = 0.3 min_d(dx_d/s)
    dx = (3.0, 1.5, 1.5) ./ N
    cfl = 0.3 * sum(1 ./ dx) * minimum(dx)
    cases = (("athenak", false, (reconstruction=PLM(VanLeer()), riemann=LLF(), cfl)),
             ("athenak", true, (reconstruction=PLM(VanLeer()), riemann=LLFMHD(), cfl)),
             ("default", false, (;)),
             ("default", true, (;)))
    for (scheme, mhd, kw) in cases
        sim, _ = P.linear_wave(; nx=N, ny=N, nz=N, mhd, integrator=SSPRK2(), kw...)
        step!(sim); step!(sim)                      # compile
        GC.gc()
        t = minimum(1:3) do _
            @elapsed for _ in 1:nsteps
                step!(sim)
            end
        end
        @printf("RESULT %s %s %d %.3f\n", scheme, mhd ? "mhd" : "hydro", Threads.nthreads(),
                nsteps * N^3 / t / 1e6)
        flush(stdout)
    end
end

# ---------------------------------------------------------------------------------------
# Driver

function sysctl(key)
    Sys.isapple() || return nothing
    s = try
        readchomp(`sysctl -n $key`)
    catch
        return nothing
    end
    return isempty(s) ? nothing : s
end

cpu_model() = something(sysctl("machdep.cpu.brand_string"), strip(Sys.cpu_info()[1].model))

# The cores of each kind: (performance, efficiency), or nothing where the CPU has one kind
function core_kinds()
    np = sysctl("hw.perflevel0.physicalcpu")
    ne = sysctl("hw.perflevel1.physicalcpu")
    (np === nothing || ne === nothing) && return nothing
    return parse(Int, np), parse(Int, ne)
end

function driver()
    nsteps = parse(Int, opt("steps", "10"))
    kinds = core_kinds()
    ncores = kinds === nothing ? Sys.CPU_THREADS : sum(kinds)
    threads = let t = opt("threads", nothing)
        t === nothing ? (kinds === nothing ? [ncores] : [ncores, kinds[1]]) : parse.(Int, split(t, ","))
    end
    julia = Base.julia_cmd()
    proj = dirname(dirname(SCRIPT))
    res = Dict{Tuple{String,String,Int},Float64}()
    for nt in threads
        cmd = `$julia --project=$proj -t $nt $SCRIPT --worker --steps=$nsteps`
        for line in eachline(cmd)
            startswith(line, "RESULT") || (println(line); continue)
            _, scheme, phys, t, z = split(line)
            res[(scheme, phys, parse(Int, t))] = parse(Float64, z)
            println("  ", line[8:end])
        end
    end

    model = cpu_model()
    hon = read(joinpath(proj, "Project.toml"), String)
    ver = match(r"version\s*=\s*\"([^\"]+)\"", hon)[1]
    println()
    @printf("Honghu %s, Julia %s, %s, %d cores%s, %.0f GiB, %d steps per run\n", ver, VERSION, model,
            ncores, kinds === nothing ? "" : " ($(kinds[1]) performance + $(kinds[2]) efficiency)",
            Sys.total_memory() / 2^30, nsteps)
    println()
    println("| Code | CPU | Cores used | Scheme | Hydro (Mzcps) | MHD (Mzcps) |")
    println("|:---|:---|:---|:---|---:|---:|")
    println("| AthenaK | Apple M1 Pro | 8 | PLM, LLF, RK2 | 34 | 11 |")
    println("| AthenaK | Intel Xeon Gold 6326 | 32 | PLM, LLF, RK2 | 63 | 33 |")
    label(nt) = kinds === nothing ? string(nt) :
                nt == ncores ? "$nt (all)" :
                nt == kinds[1] ? "$nt (performance)" : string(nt)
    schemes = (("athenak", "PLM (van Leer), LLF, SSP-RK2"),
               ("default", "PPM, HLLC / HLLD, SSP-RK2 (default)"))
    for nt in threads, (s, name) in schemes
        haskey(res, (s, "hydro", nt)) || continue
        @printf("| Honghu | %s | %s | %s | %.1f | %.1f |\n", model, label(nt), name,
                res[(s, "hydro", nt)], res[(s, "mhd", nt)])
    end
    # the README's table: AthenaK's Tables 1 and 2 transposed, solvers as rows, one column
    # for this CPU with all its cores and AthenaK's scheme
    nt = ncores in threads ? ncores : maximum(threads)
    haskey(res, ("athenak", "hydro", nt)) || return
    println()
    @printf("| Solver | %s, %s cores |\n", model, kinds === nothing || nt != ncores ? string(nt) :
            "all $nt ($(kinds[1]) performance + $(kinds[2]) efficiency)")
    println("|:---|---:|")
    @printf("| Hydro | %.0f |\n", res[("athenak", "hydro", nt)])
    @printf("| MHD | %.0f |\n", res[("athenak", "mhd", nt)])
end

"--worker" in ARGS ? worker(parse(Int, opt("steps", "10"))) : driver()
