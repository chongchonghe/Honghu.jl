#!/usr/bin/env julia
#
# Quokka's pressureless spherical collapse: a sphere of density 10 falling in on
# itself under its own gravity, with isolated boundaries.
#
#   julia --project=. -t auto examples/spherical_collapse.jl [n] [--no-plot] [--outdir=DIR]
#
# The Poisson solver takes its transforms from FFTW, here that of the test suite's
# environment, set up once with
#
#   julia --project=test/ka -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
#
# Runs n^3 cells (default 32) to t = 0.05, prints the central density against cold
# free fall and the cost of the gravity, and writes spherical_collapse.png (a density
# slice, and the density, velocity and potential along x).

using Honghu
using Printf
include(joinpath(@__DIR__, "common.jl"))
const P = Honghu.Problems

push!(LOAD_PATH, joinpath(@__DIR__, "..", "test", "ka"))
import FFTW
FFTW.set_num_threads(Threads.nthreads())          # its default is one

n = isempty(OPTS) ? 32 : parse(Int, OPTS[1])

# Cold uniform-sphere free fall: r = r0 cos^2 b, t = (b + sin b cos b) / sqrt(2 G M / r0^3).
function freefall_density(t; rho0=10.0, G=1.0)
    w = sqrt(2G * (4 / 3) * pi * rho0)
    b = 0.0
    for _ in 1:50
        b -= ((b + sin(b) * cos(b)) / w - t) / ((1 + cos(2b)) / w)
    end
    return rho0 / cos(b)^6
end

sim, tmax = P.spherical_collapse(; n)
println(sim)
t = @elapsed run!(sim; tmax)
rho, _ = field(sim, :density)
c = n ÷ 2
rc = sum(rho[c:c+1, c:c+1, c:c+1]) / 8
@printf("central density %.6f, cold free fall %.6f (%.1e)\n", rc, freefall_density(sim.t),
        rc / freefall_density(sim.t) - 1)
@printf("%d steps in %.1f s; %d Poisson solves\n", sim.step, t, sim.diag.gravity_solves)

if PLOTTING
    x = coordinates(sim)[1]
    line(v) = field(sim, v)[1][:, c, c]
    panels = [plotstate(sim; var=:density, c=:viridis, title="density, z slice"),
              plot(x, line(:density); xlabel="x", label="density", lw=2),
              plot(x, line(:vx); xlabel="x", label="x velocity", lw=2),
              plot(x, line(:phi); xlabel="x", label="potential", lw=2)]
    saveplot(plot(panels...; layout=(1, 4), size=(1600, 380),
                  plot_title=@sprintf("Spherical collapse, %d^3, t = %.3f", n, sim.t),
                  plot_titlevspan=0.1), "spherical_collapse.png")
end
plotting_note()
