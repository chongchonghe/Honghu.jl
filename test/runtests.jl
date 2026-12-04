using Test
using Honghu
using Honghu: SVec, dot, norm, minmod, limit, ppm_edges, eddington_factor,
              eddington_tensor, hll_radiation, cell_ranges, face_ranges,
              NHYDRO, NRAD, IRHO, IVX, IPRE, IERAD, IFRX, IFRY, cons2prim, prim2cons,
              reconstruct!, required_ghosts, allocate, cellcenter, fill_ghosts!,
              variants, rows
const P = Honghu.Problems

# `test/ka` holds KernelAbstractions, which `test_portable.jl` needs and the
# package only names as a weak dependency, and FFTW, the oracle of `test_gravity.jl`.
# Stacked here rather than skipped when absent: a test that skips itself is a test
# most checkouts never run.
push!(LOAD_PATH, joinpath(@__DIR__, "ka"))

# The default root-finder, `Brent`, and the alternatives the suite checks it
# against all come from BracketingNonlinearSolve, a dependency of the package.
import BracketingNonlinearSolve

@testset "Honghu" begin
    include("test_utils.jl")
    include("test_grid.jl")
    include("test_reconstruction.jl")
    include("test_riemann.jl")
    include("test_hydro.jl")
    include("test_scalars.jl")
    include("test_radiation.jl")
    include("test_rootfind.jl")
    include("test_radiation_multigroup.jl")
    include("test_dust.jl")
    include("test_rsla.jl")
    include("test_coupling_adaptive.jl")
    include("test_chemistry.jl")
    include("test_stromgren.jl")
    include("test_mhd.jl")              # after test_chemistry.jl, whose helpers it borrows
    include("test_boris.jl")
    include("test_gravity.jl")
    include("test_hydrostatic.jl")
    include("test_particles.jl")
    include("test_io.jl")
    include("test_plotting.jl")
    include("test_extensions.jl")
    include("test_compare.jl")
    include("test_parallel.jl")
    include("test_portable.jl")
    include("test_performance.jl")
    include("test_metadata.jl")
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
#
#   julia --project=. test/runtests.jl --figures
#   HONGHU_FIGURES=1 julia --project=. -e 'using Pkg; Pkg.test()'
if "--figures" in ARGS || get(ENV, "HONGHU_FIGURES", "0") != "0"
    script = normpath(joinpath(@__DIR__, "..", "docs", "make_figures.jl"))
    println("\ngenerating verification figures ...")
    try
        # a subprocess, so the figure script's own globals cannot collide with
        # the test session's
        run(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t $(Threads.nthreads()) $script`)
    catch err
        @warn "could not generate figures (is Plots installed?)" exception = err
    end
else
    println("\nrun with --figures to also write the verification figures to docs/figures/")
end
