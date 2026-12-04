#!/usr/bin/env julia
#
# Iliev et al. (2009) Test 5 at n^3 and (2n)^3 side by side (64^3 and 128^3 by default), from
# the output of dtype.jl (artifacts/dtype/ and artifacts/dtype/n128/).
#
#   julia --project=. docs/photoionization-experiments/dtype_resolution_plot.jl [kernel] [--n=64] [--docs]
#
# Writes artifacts/dtype/n<2n>/dtype_resolution_<kernel>_be.png: for each resolution at 500 Myr, the
# mid-plane neutral fraction and density and the front radius over all directions; and the
# mean front and shock radius and their spread against time for both.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
include(joinpath(@__DIR__, "sphericity.jl"))      # trilinear, front_radius, mean
using Plots
default(fontfamily="sans-serif", framestyle=:box, dpi=140, titlefontsize=9, guidefontsize=8,
        legendfontsize=7)
const MARGINS = (left_margin=22Plots.mm, right_margin=4Plots.mm, bottom_margin=8Plots.mm, top_margin=3Plots.mm)

kernel = isempty(filter(a -> !startswith(a, "--"), ARGS)) ? "gauss" : first(filter(a -> !startswith(a, "--"), ARGS))
const L5 = 15.0 * KPC
const RUNS = ((N, study_dir("dtype"; n=N)), (2N, study_dir("dtype"; n=2N)))

readf(dir, n, tag) = (a = Array{Float32}(undef, n, n, n); read!(joinpath(dir, "$(tag)_$(kernel)_be_500Myr.f32"), a); Float64.(a))
readt(dir) = (rows = [parse.(Float64, split(l)) for l in eachline(joinpath(dir, "dtype_$(kernel)_be.txt")) if !startswith(l, "#")];
              reduce(hcat, rows)')

panels = Any[]
for (n, dir) in RUNS
    xlo, dx = -L5, 2L5 / n
    c = [xlo + (i - 0.5) * dx for i in 1:n] ./ KPC
    x, rho = readf(dir, n, "x"), readf(dir, n, "rho")
    hm(z, title; kw...) = heatmap(c, c, permutedims(z[:, :, n÷2]); aspect_ratio=1, colorbar=false, xlims=extrema(c),
                                  ylims=extrema(c), xlabel="x (kpc)", ylabel="y (kpc)", title, kw...)
    push!(panels, hm(1 .- x, "$(n)^3, 500 Myr: x_H0, 0 (dark) to 1"; c=:viridis, clims=(0, 1)))
    push!(panels, hm(rho, "$(n)^3: n / n0, 0 (dark) to 3"; c=:magma, clims=(0, 3)))
    phis, mus = range(-pi, pi, length=96), range(-1, 1, length=48)
    R = [front_radius(x, (sqrt(1 - m^2) * cos(p), sqrt(1 - m^2) * sin(p), m), xlo, dx) for m in mus, p in phis]
    push!(panels, heatmap(phis, mus, R ./ mean(filter(!isnan, R)) .- 1; c=:balance, clims=(-0.15, 0.15),
                          xlabel="phi", ylabel="cos theta", title="$(n)^3: front radius, R / R_mean - 1"))
end
pr = plot(xlabel="t (Myr)", ylabel="radius (kpc)", title="mean front and shock radius", legend=:topleft)
ps = plot(xlabel="t (Myr)", ylabel="std(R) / R_mean (%)", title="spread", legend=:topleft)
for (i, (n, dir)) in enumerate(RUNS)
    d = readt(dir)
    s = d[:, 11] .> 1.1                 # a shock only once the gas is compressed
    plot!(pr, d[:, 1], d[:, 3]; c=i, m=:circle, label="$(n)^3 front")
    plot!(pr, d[s, 1], d[s, 7]; c=i, m=:utriangle, ls=:dash, label="$(n)^3 shock")
    plot!(ps, d[:, 1], 100d[:, 4]; c=i, m=:circle, label="$(n)^3 front")
    plot!(ps, d[s, 1], 100d[s, 8]; c=i, m=:utriangle, ls=:dash, label="$(n)^3 shock")
end
append!(panels, [pr, ps, plot(framestyle=:none)])
p = plot(panels...; layout=grid(3, 3, widths=[0.31, 0.31, 0.38]), size=(1800, 1450), MARGINS...)
out = joinpath(study_dir("dtype"; n=2N), "dtype_resolution_$(kernel)_be.png")
save_figure(p, out)
println("  wrote $out")
