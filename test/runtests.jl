using Test
using Honghu
using Honghu: SVec, dot, norm, minmod, limit, ppm_edges, eddington_factor,
              eddington_tensor, hll_radiation, cell_ranges, face_ranges,
              NHYDRO, NRAD, IRHO, IVX, IPRE, IERAD, IFRX, IFRY, cons2prim, prim2cons,
              reconstruct!, required_ghosts, allocate, cellcenter, fill_ghosts!,
              variants, rows
const P = Honghu.Problems

# `test/ka` holds KernelAbstractions, which `test_portable.jl` needs and the
# package only names as a weak dependency, and FFTW, the transforms of self-gravity and the oracle of `test_gravity.jl`.
# Stacked here rather than skipped when absent: a test that skips itself is a test
# most checkouts never run.
push!(LOAD_PATH, joinpath(@__DIR__, "ka"))

# The default root-finder, `Brent`, and the alternatives the suite checks it
# against all come from BracketingNonlinearSolve, a dependency of the package.
import BracketingNonlinearSolve

# The transforms of `SelfGravity`'s default solver on the CPU: every file with self-gravity
# needs them.
import FFTW

# Every file of the suite, in the order it runs.
const TESTFILES = [
    "test_utils.jl", "test_grid.jl", "test_reconstruction.jl", "test_riemann.jl",
    "test_hydro.jl", "test_precision.jl", "test_scalars.jl", "test_radiation.jl", "test_rootfind.jl",
    "test_radiation_multigroup.jl", "test_dust.jl", "test_rsla.jl",
    "test_coupling_adaptive.jl",        # after test_radiation_multigroup.jl, whose helper it borrows
    "test_chemistry.jl", "test_stromgren.jl", "test_cooling.jl",
    "test_mhd.jl",                      # after test_chemistry.jl, whose helpers it borrows
    "test_boris.jl", "test_dual_energy.jl", "test_gravity.jl", "test_hydrostatic.jl", "test_particles.jl",
    "test_sinks.jl", "test_supernova.jl", "test_turbulence.jl",
    "test_io.jl", "test_quokka_io.jl", "test_plotting.jl", "test_extensions.jl", "test_compare.jl",
    "test_parallel.jl", "test_portable.jl", "test_portable_radiation.jl",
    "test_performance.jl", "test_metadata.jl",
    "test_quality.jl",
]

# Files named on the command line (`test_mhd.jl`, `test_mhd` or `mhd`) run alone, in the
# order above, with the files whose helpers they borrow; none named runs them all.
const BORROWS = Dict("test_coupling_adaptive.jl" => ["test_radiation_multigroup.jl"],
                     "test_precision.jl" => ["test_hydro.jl"],
                     "test_mhd.jl" => ["test_chemistry.jl"])
function selected_testfiles(args)
    names = [a for a in args if !startswith(a, "--")]
    isempty(names) && return TESTFILES
    files = map(names) do a
        f = endswith(a, ".jl") ? a : startswith(a, "test_") ? a * ".jl" : "test_" * a * ".jl"
        f in TESTFILES || error("no test file $f; the files are $(join(TESTFILES, ", "))")
        f
    end
    files = union(files, (b for f in files for b in get(BORROWS, f, String[])))
    return filter(in(files), TESTFILES)
end

# With `--check-bounds=yes` (`test/ci.sh --bounds`) every `@inbounds` is off, so an
# index out of range throws instead of reading or writing the next array entry. The
# allocation limits of `test_performance.jl` assume `@inbounds` is on, so that file is
# left out of such a run.
const CHECK_BOUNDS = Base.JLOptions().check_bounds == 1
function runnable_testfiles(args)
    files = selected_testfiles(args)
    if CHECK_BOUNDS && "test_performance.jl" in files
        println("bounds checking is on: test_performance.jl is left out")
        files = filter(!=("test_performance.jl"), files)
    end
    return files
end

@testset "Honghu" begin
    for file in runnable_testfiles(ARGS)
        include(file)
    end
end

# `test_coupling_adaptive.jl` used to run in a subprocess, and only when
# OrdinaryDiffEq happened to be installed. It is an ordinary `include` above now,
# and both halves of that arrangement are gone on purpose:
#
#   * the subprocess was there because `using OrdinaryDiffEq` in this session
#     would have shadowed `step!`, which every other file here calls unqualified.
#     `Honghu.jl` imports its names one by one rather than the package, so there is nothing
#     left to collide with.
#   * the skip was there because the package was a weak dependency. It is a hard
#     one now, and a test that quietly skips itself when a *required* dependency
#     is missing is the worst of both worlds -- this checkout had OrdinaryDiffEq
#     uninstalled and the third coupling solver untested, and the suite reported
#     1027 passes without a word about it. There is deliberately no conditional
#     path here to restore: without the dependency the package does not load and
#     the suite fails at line 2.
#
# The verification figures are the visual counterpart of the tests above: same
# problems, same reference solutions, drawn instead of asserted. They are off by
# default because they re-run every problem at production resolution (a couple
# of minutes) and write files, neither of which belongs in a default test run.
# They go to the git-ignored `figures/` at the project root, so that a test run
# does not overwrite the site's figures in docs/figures/ (docs/make_figures.jl
# run on its own writes those).
#
#   julia --project=. test/runtests.jl --figures
#   HONGHU_FIGURES=1 julia --project=. -e 'using Pkg; Pkg.test()'
if "--figures" in ARGS || get(ENV, "HONGHU_FIGURES", "0") != "0"
    script = normpath(joinpath(@__DIR__, "..", "docs", "make_figures.jl"))
    figdir = normpath(joinpath(@__DIR__, "..", "figures"))
    println("\ngenerating verification figures ...")
    try
        # a subprocess, so the figure script's own globals cannot collide with
        # the test session's
        run(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t $(Threads.nthreads()) $script --outdir=$figdir`)
        println("verification figures written to $figdir")
    catch err
        @warn "could not generate figures (is Plots installed?)" exception = err
    end
else
    println("\nrun with --figures to also write the verification figures to figures/")
end
