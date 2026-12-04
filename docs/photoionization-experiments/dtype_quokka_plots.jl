#!/usr/bin/env julia
#
# Figures from the output of dtype_quokka.jl.
#
#   julia --project=. docs/photoionization-experiments/dtype_quokka_plots.jl [run ...] [--n=64] [--outdir=DIR] [--docs]
#
# A run is the tag of a table, quokka_<run>.txt, such as wendland2_be or wendland2_be_centered;
# all tables in the folder by default. Writes:
#   quokka_checks.png        Quokka's checks against time, one line per run: the effective
#                            radius and the Spitzer radius, their difference in cells with the
#                            tolerance, and the median temperatures with their 5% bands
#   quokka_<run>.png         at the end of the run: mid-plane slices of x_H0, n / n0 and T, and
#                            (centred runs) the front radius over all directions

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
include(joinpath(@__DIR__, "dtype_quokka.jl"))
using Plots
default(fontfamily="sans-serif", framestyle=:box, dpi=140, titlefontsize=9, guidefontsize=8,
        legendfontsize=7)
const MARGINS = (left_margin=22Plots.mm, right_margin=4Plots.mm, bottom_margin=8Plots.mm, top_margin=3Plots.mm)
const PC = 3.0856775814913673e18

readq(run) = (rows = [parse.(Float64, split(l)) for l in eachline(joinpath(Q_OUT, "quokka_$run.txt"))
                      if !startswith(l, "#")]; reduce(hcat, rows)')
readf(tag, run) = (a = Array{Float32}(undef, N, N, N); read!(joinpath(Q_OUT, "$(tag)_$run.f32"), a); Float64.(a))

function checks_figure(runs)
    Teq = P.dtype_equilibrium_temperatures()
    tol = 3sqrt(3) / 2
    pr = plot(xlabel="t / t_s", ylabel="radius (pc)", title="effective radius", legend=:topleft)
    pd = plot(xlabel="t / t_s", ylabel="(r - r_Spitzer) / dx", title="Quokka's check 1", legend=:bottomright)
    pt = plot(xlabel="t / t_s", ylabel="T / T_eq - 1 (%)", title="Quokka's check 2: median T", legend=:bottomright)
    hspan!(pd, [-tol, tol]; c=:gray, alpha=0.15, label="tolerance")
    hspan!(pt, [-5, 5]; c=:gray, alpha=0.15, label="tolerance")
    for (i, run) in enumerate(runs)
        d = readq(run)
        i == 1 && plot!(pr, d[:, 2], d[:, 4] ./ PC; c=:black, ls=:dash, lw=2, label="Spitzer")
        plot!(pr, d[:, 2], d[:, 3] ./ PC; c=i, m=:circle, ms=3, label=run)
        plot!(pd, d[:, 2], d[:, 5]; c=i, m=:circle, ms=3, label=run)
        plot!(pt, d[:, 2], 100 .* (d[:, 6] ./ Teq.ionized .- 1); c=i, m=:circle, ms=3, label="$run, cavity")
        plot!(pt, d[:, 2], 100 .* (d[:, 7] ./ Teq.neutral .- 1); c=i, m=:utriangle, ms=3, ls=:dash, label="$run, neutral")
    end
    save_figure(plot(pr, pd, pt; layout=(1, 3), size=(1650, 480), MARGINS...), joinpath(Q_OUT, "quokka_checks.png"))
end

function end_figure(run)
    centered = endswith(run, "_centered")
    L = 1.596e19
    xlo, dx = centered ? (-L, 2L / N) : (0.0, L / N)
    c = [xlo + (i - 0.5) * dx for i in 1:N] ./ PC
    k = centered ? N ÷ 2 : 1                  # the plane through the source
    x, rho, T = readf("x", run), readf("rho", run), readf("T", run)
    sl(f) = permutedims(f[:, :, k])
    hm(z, title; kw...) = heatmap(c, c, z; aspect_ratio=1, colorbar=false, xlims=extrema(c), ylims=extrema(c),
                                  xlabel="x (pc)", ylabel="y (pc)", title, kw...)
    panels = Any[hm(sl(1 .- x), "$run: x_H0, 0 (dark) to 1"; c=:viridis, clims=(0, 1)),
                 hm(sl(rho), "n / n0, 0 (dark) to 4"; c=:magma, clims=(0, 4)),
                 hm(sl(log10.(T)), "log10 T (K), 1.5 (dark) to 4"; c=:inferno, clims=(1.5, 4))]
    if centered
        phis = range(-pi, pi, length=96)
        mus = range(-1, 1, length=48)
        R = [front_radius_box(x, (sqrt(1 - m^2) * cos(p), sqrt(1 - m^2) * sin(p), m), xlo, dx, -xlo * 0.98)
             for m in mus, p in phis]
        push!(panels, heatmap(phis, mus, R ./ mean(filter(!isnan, R)) .- 1; c=:balance, clims=(-0.15, 0.15),
                              xlabel="phi", ylabel="cos theta", title="front radius, R / R_mean - 1"))
    end
    np = length(panels)
    p = plot(panels...; layout=grid(1, np, widths=np == 4 ? [0.24, 0.24, 0.24, 0.28] : fill(1 / 3, 3)),
             size=(np == 4 ? 2100 : 1600, 520), MARGINS...)
    save_figure(p, joinpath(Q_OUT, "quokka_$run.png"))
end

runs = filter(a -> !startswith(a, "--"), ARGS)
runs = isempty(runs) ? [replace(f, "quokka_" => "", ".txt" => "") for f in readdir(Q_OUT)
                        if startswith(f, "quokka_") && endswith(f, ".txt")] : runs
checks_figure(runs)
foreach(end_figure, runs)
println("  wrote figures for ", join(runs, ", "), " to $Q_OUT")
