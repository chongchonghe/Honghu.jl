#!/usr/bin/env julia
#
# Regenerate the figures embedded in the test problem pages of the site (docs/tests-*.md).
#
#   julia --project=. -t auto docs/make_figures.jl              # all of them
#   julia --project=. -t auto docs/make_figures.jl stromgren    # only the named ones
#   julia --project=. -t auto docs/make_figures.jl --outdir=DIR # elsewhere than docs/figures/
#
# FFTW, the transforms of self-gravity on the CPU, comes from the test suite's
# environment, set up once with
#
#   julia --project=test/ka -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
#
# Every panel compares the code against something independent: an exact Riemann
# solution, an analytic diffusion solution, a measured convergence slope, or a
# similarity solution. Takes a couple of minutes, plus a few for the Stromgren spheres.

ENV["GKSwstype"] = "100"          # headless GR

using Honghu
using Plots
using Printf
const P = Honghu.Problems

# before the first figure, so that a missing FFTW does not stop a long run half way
push!(LOAD_PATH, joinpath(@__DIR__, "..", "test", "ka"))
Base.find_package("FFTW") === nothing &&
    error("the figures of self-gravity need FFTW: set up test/ka once (the command is in this script's header)")
import FFTW
FFTW.set_num_threads(Threads.nthreads())          # its default is one

# The site's figures by default; `test/runtests.jl --figures` writes to the
# git-ignored `figures/` instead, so a test run leaves the checkout clean. The flag
# is taken out of ARGS, which from here on holds only the names of figures to make.
const OUT = let i = findfirst(a -> startswith(a, "--outdir="), ARGS)
    i === nothing ? joinpath(@__DIR__, "figures") : abspath(popat!(ARGS, i)[length("--outdir=")+1:end])
end
mkpath(OUT)
default(fontfamily="sans-serif", framestyle=:box, grid=true, gridalpha=0.15,
        legendfontsize=8, titlefontsize=10, guidefontsize=9, dpi=140)

save(p, name) = (savefig(p, joinpath(OUT, name)); println("  wrote $name"))

# --- 1. Sod shock tube vs the exact Riemann solution ------------------------
function figure_sod(nx=256)
    l1 = default_metrics(P.sod_shock_tube).l1_density
    for n in (64, 128, 256)
        s, t = P.sod_shock_tube(; n)
        run!(s; tmax=t, verbose=false)
        @printf("  sod n = %d: L1 density error %.3e, floor repairs %d\n", n, l1(s), nrepaired(s))
    end
    s, t = P.sod_shock_tube(; n=256, riemann=LLF())
    run!(s; tmax=t, verbose=false)
    @printf("  sod n = 256 with LLF: L1 density error %.3e\n", l1(s))
    sim, tmax = P.sod_shock_tube(; nx)
    run!(sim; tmax, verbose=false)
    pr = primitives(sim)
    g = sim.grid
    x = coordinates(g, 1)
    xe = range(0, 1; length=2000)
    ex = [P.sod_exact(xi, sim.t) for xi in xe]
    eint(rho, p) = p / (1.4 - 1) / rho

    panels = []
    for (idx, (num, exact, lbl)) in enumerate((
        (pr[1, :, 1, 1], [e[1] for e in ex], "density"),
        (pr[2, :, 1, 1], [e[2] for e in ex], "velocity"),
        (pr[5, :, 1, 1], [e[3] for e in ex], "pressure"),
        (eint.(pr[1, :, 1, 1], pr[5, :, 1, 1]), [eint(e[1], e[3]) for e in ex],
         "specific internal energy")))
        pl = plot(xe, exact; lw=2, c=:black, label=idx == 1 ? "exact" : "",
                  xlabel="x", ylabel=lbl)
        scatter!(pl, x, num; ms=2, msw=0, c=1, label=idx == 1 ? "Honghu (PPM, $nx cells)" : "")
        push!(panels, pl)
    end
    save(plot(panels...; layout=(2, 2), size=(900, 620),
              plot_title=@sprintf("Sod shock tube at t = %.2f", sim.t),
              plot_titlevspan=0.08), "sod.png")
end

# --- 2. Order of accuracy on smooth advection -------------------------------
function figure_convergence(ns=(16, 32, 64, 128, 256))
    schemes = ((PCM(), "PCM", 1), (PLM(), "PLM", 2), (PPM(), "PPM", 3))
    pl = plot(; xscale=:log10, yscale=:log10, xlabel="cells", ylabel="L1 density error",
              legend=:bottomleft, title="Convergence on smooth advection")
    l1 = default_metrics(P.smooth_advection).l1_density
    for (i, (recon, name, _)) in enumerate(schemes)
        errs = Float64[]
        for nx in ns
            # SSPRK3, so that the slope is the reconstruction's and not the
            # second order of the default SSPRK2
            sim, tmax = P.smooth_advection(; nx, reconstruction=recon, integrator=SSPRK3())
            run!(sim; tmax, verbose=false)
            push!(errs, l1(sim))
        end
        slope = log2(errs[end-1] / errs[end])
        println("  convergence $name: ", join((@sprintf("n = %d: %.3e", n, e) for (n, e) in zip(ns, errs)), ", "),
                @sprintf("; last slope %.2f", slope))
        plot!(pl, collect(ns), errs; marker=:circle, ms=4, c=i, lw=2,
              label=@sprintf("%s  (measured %.2f)", name, slope))
    end
    # reference slopes
    for (o, st) in ((1, :dot), (2, :dash), (3, :dashdot))
        ref = 3e-2 .* (first(ns) ./ collect(ns)) .^ o
        plot!(pl, collect(ns), ref; c=:gray, ls=st, lw=1, label="order $o")
    end
    save(plot(pl; size=(620, 480)), "convergence.png")
end

# --- 3. Radiation diffusion vs the analytic Gaussian ------------------------
function figure_diffusion()
    D = 1 / (3 * 300.0)
    xa = range(0, 1; length=1000)
    pl = plot(xa, [P.diffusion_exact(x, 1.0; D=D) for x in xa]; lw=2.5, c=:black,
              label="analytic, sigma^2 = sigma0^2 + 2Dt", xlabel="x",
              ylabel="radiation energy density",
              title="Static diffusion limit at t = 1  (D = c/3(rho kappa))")
    plot!(pl, xa, [P.diffusion_exact(x, 0.0; D=D) for x in xa]; lw=1.5, c=:gray,
          ls=:dash, label="initial condition")
    for (i, nx) in enumerate((32, 64, 128))
        sim, tmax = P.radiation_diffusion(; nx)
        run!(sim; tmax, verbose=false)
        g = sim.grid
        E, _ = field(sim, :Erad)
        scatter!(pl, coordinates(g, 1), vec(E); ms=3, msw=0, c=i, label="$nx cells")
        @printf("  diffusion n = %d: relative L1 error in E %.3e\n", nx,
                default_metrics(P.radiation_diffusion).l1_Erad(sim))
    end
    save(plot(pl; xlims=(0.2, 0.8), size=(700, 500)), "diffusion.png")
end

# --- 4. Non-equilibrium Marshak wave ----------------------------------------
function figure_marshak(nx=256)
    sim, tmax = P.marshak_wave(; nx)
    x = coordinates(sim.grid, 1)
    pl = plot(; xlabel="x", ylabel="temperature", xlims=(0, 0.12),
              title="Marshak wave: radiation runs ahead of the matter",
              legend=:topright)
    for (i, t) in enumerate((0.1, 0.3, 1.0))
        run!(sim; tmax=t, verbose=false)
        Tr, _ = field(sim, :Trad)
        Tg, _ = field(sim, :temperature)
        plot!(pl, x, vec(Tr); lw=2, c=i, label=@sprintf("T_rad, t = %.1f", t))
        plot!(pl, x, vec(Tg); lw=2, c=i, ls=:dash, label=@sprintf("T_gas, t = %.1f", t))
    end
    save(plot(pl; size=(700, 500)), "marshak.png")
end

# --- 4b. Radiative shock (Lowrie & Edwards Mach 3) --------------------------
function figure_radshock(nx=256)
    xe, rhoe, ve, Tme, Tre = P.radhydro_shock_exact()
    sim, tmax = P.radhydro_shock(; nx)
    run!(sim; tmax, verbose=false)
    g = sim.grid
    x = coordinates(g, 1)
    Tg = gas_temperature(sim)[:, 1, 1]
    Tr = radiation_temperature(sim)[:, 1, 1]
    m = default_metrics(P.radhydro_shock)
    err = m.l1_Trad(sim)
    @printf("  radshock n = %d: relative L1 error in T_rad %.4f%%, spike %.3f, floor repairs %d\n",
            nx, 100err, m.spike(sim), nrepaired(sim))

    full = plot(xe, Tme; lw=2, c=:black, label="T_matter, semi-analytic",
                xlabel="x", ylabel="temperature", legend=:topleft)
    plot!(full, xe, Tre; lw=2, c=:gray, ls=:dash, label="T_radiation, semi-analytic")
    scatter!(full, x, Tg; ms=2.2, msw=0, c=1, label="T_matter, Honghu")
    scatter!(full, x, Tr; ms=2.2, msw=0, c=2, label="T_radiation, Honghu")

    # the Zel'dovich spike is the reason this test is hard: zoom in on it
    zoom = plot(xe, Tme; lw=2, c=:black, label="", xlabel="x", ylabel="temperature",
                xlims=(0.0120, 0.0142), ylims=(3.2, 4.5),
                title="Zel'dovich spike")
    plot!(zoom, xe, Tre; lw=2, c=:gray, ls=:dash, label="")
    scatter!(zoom, x, Tg; ms=3, msw=0, c=1, label="")
    scatter!(zoom, x, Tr; ms=3, msw=0, c=2, label="")

    save(plot(full, zoom; layout=(1, 2), size=(1050, 450),
              plot_title=@sprintf("Mach 3 radiative shock, %d cells (relative L1 in T_rad = %.3f%%)",
                                  nx, 100err),
              plot_titlevspan=0.09, bottom_margin=5Plots.mm,
              left_margin=5Plots.mm), "radshock.png")
end

# --- 5. Shadow: what M1 buys over flux-limited diffusion --------------------
function figure_shadow()
    sim, tmax = P.radiation_shadow()
    run!(sim; tmax, verbose=false)
    g = sim.grid
    E, _ = field(sim, :Erad)
    z = log10.(max.(E[:, :, 1], 1e-12))
    pl = heatmap(coordinates(g, 1), coordinates(g, 2), permutedims(z);
                 xlabel="x", ylabel="y", colorbar_title="log10 E_rad", right_margin=6Plots.mm,
                 aspect_ratio=:equal, xlims=(0, 1), ylims=(-0.2, 0.2), c=:inferno,
                 title="M1 shadow behind an opaque clump")
    # outline the clump
    th = range(0, 2pi; length=200)
    plot!(pl, 0.25 .+ 0.10 .* cos.(th), 0.06 .* sin.(th); c=:cyan, lw=1.5, label="")

    for xq in (0.5, 0.75, 1.0)
        i = clamp(round(Int, xq * g.n[1]), 1, g.n[1])
        @printf("  shadow x = %.2f: E behind the clump / E in the beam = %.2e\n", xq,
                E[i, cld(g.n[2], 2), 1] / E[i, 3, 1])
    end
    cut = plot(coordinates(g, 1), E[:, cld(g.n[2], 2), 1]; lw=2, c=1, label="behind clump (y = 0)",
               yscale=:log10, xlabel="x", ylabel="radiation energy", legend=:bottomleft)
    plot!(cut, coordinates(g, 1), E[:, 3, 1]; lw=2, c=2, label="unobstructed beam")
    save(plot(pl, cut; layout=@layout([a{0.6h}; b]), size=(760, 720)), "shadow.png")
end

# --- 6. Kelvin-Helmholtz ----------------------------------------------------
function figure_kh(n=256)
    sim, _ = P.kelvin_helmholtz(; n)
    panels = []
    for t in (0.8, 1.4, 2.0)
        run!(sim; tmax=t, verbose=false)
        push!(panels, plotstate(sim; var=:density, c=:magma, colorbar=false,
                                title=@sprintf("t = %.1f", t), xlabel="x",
                                ylabel=(t == 0.8 ? "y" : "")))
    end
    save(plot(panels...; layout=(1, 3), size=(1050, 380),
              plot_title="Kelvin-Helmholtz instability, $(n)^2, PPM + SSPRK2",
              plot_titlevspan=0.14, bottom_margin=5Plots.mm), "kh.png")
end

# --- 7. Sedov blast: spherical symmetry on a Cartesian grid -----------------
function figure_sedov(n=96)
    sim, tmax = P.sedov_blast(; n)
    run!(sim; tmax, verbose=false)
    @printf("  sedov n = %d: relative error of the shock radius %.3e, floor repairs %d\n", n,
            default_metrics(P.sedov_blast).radius_error(sim), nrepaired(sim))
    g = sim.grid
    rho, _ = field(sim, :density)
    ic = cld(n, 2)
    sl = heatmap(coordinates(g, 1), coordinates(g, 2), permutedims(rho[:, :, ic]);
                 xlabel="x", ylabel="y", aspect_ratio=:equal, c=:viridis,
                 colorbar_title="", title="z = 0 slice", left_margin=5Plots.mm)
    # radial scatter of every cell, against the similarity radius
    r = Float64[]
    d = Float64[]
    xs, ys, zs = coordinates(g, 1), coordinates(g, 2), coordinates(g, 3)
    for k in 1:n, j in 1:n, i in 1:n
        push!(r, sqrt(xs[i]^2 + ys[j]^2 + zs[k]^2))
        push!(d, rho[i, j, k])
    end
    rp = scatter(r, d; ms=0.6, msw=0, alpha=0.15, c=1, label="all cells",
                 xlabel="radius", ylabel="density", xlims=(0, 0.5), legend=:topleft)
    vline!(rp, [1.152 * (tmax^2)^(1 / 5)]; c=:black, lw=2, ls=:dash,
           label="Sedov-Taylor radius")
    save(plot(sl, rp; layout=(1, 2), size=(1000, 430),
              plot_title=@sprintf("Sedov blast, %d^3, t = %.3f", n, tmax),
              plot_titlevspan=0.12, bottom_margin=6Plots.mm), "sedov.png")
end

# --- 8. Stromgren spheres: Iliev et al. (2006) Tests 1 and 2 --------------------
const MYR = 1e6 * Honghu.CGS.year
const KPC = 1e3 * Honghu.CGS.parsec

# The spherical average of the (n, n, n) array `q` about the source at the origin, in `nb`
# radial bins out to the box side. Returns the bin centres in kpc and the averages.
function radial_average(sim, q; nb=32)
    g = sim.grid
    xs = [coordinates(g, d) for d in 1:3]
    L = g.xhi[1] - g.xlo[1]
    s, c = zeros(nb), zeros(Int, nb)
    for k in axes(q, 3), j in axes(q, 2), i in axes(q, 1)
        b = floor(Int, sqrt(xs[1][i]^2 + xs[2][j]^2 + xs[3][k]^2) / L * nb) + 1
        b <= nb || continue
        s[b] += q[i, j, k]
        c[b] += 1
    end
    keep = c .> 0
    return ((1:nb) .- 0.5)[keep] .* (L / nb / KPC), (s./max.(c, 1))[keep]
end

# The radius history against the two references, and spherically averaged profiles. Prints
# the radii at the paper's output times, which the photochemistry test problem page tabulates; for Test 2
# also the median temperature of the ionized gas (x_HII > 0.9). Test 2 has no analytic
# solution, and its reference curves are Test 1's, for scale.
function figure_stromgren(test; n=32, chat_factor=1e-3, snaps=(10, 100, 500))
    sim, _ = P.stromgren_iliev(; test, n, chat_factor)
    x0 = test == 1 ? 1.2e-3 : 0.0
    chat = chat_factor * Honghu.CGS.c_light
    ht, hr = [0.0], [0.0]
    record(s) = (push!(ht, s.t / MYR); push!(hr, P.ionized_radius(s; x0) / KPC); true)
    profiles = []
    for tm in (10, 30, 100, 200, 500)
        run!(sim; tmax=tm * MYR, verbose=false, callback=record)
        rf = P.stromgren_radius_finite_c(tm * MYR; chat) / KPC
        ra = P.stromgren_radius_analytic(tm * MYR) / KPC
        @printf("  Test %d, %3d Myr: r_I = %.3f kpc, finite chat %.3f (%+.1f%%), chat = c %.3f (%+.1f%%)",
                test, tm, hr[end], rf, 100 * (hr[end] / rf - 1), ra, 100 * (hr[end] / ra - 1))
        T = gas_temperature(sim)
        if test == 2
            Tion = sort(T[first(field(sim, :X_2)).>0.9])
            @printf(", median T(x > 0.9) = %.0f K", Tion[cld(length(Tion), 2)])
        end
        println()
        if tm in snaps
            r, xHI = radial_average(sim, first(field(sim, :X_1)))
            push!(profiles, (tm, r, xHI, radial_average(sim, T)[2]))
        end
    end
    println("  Test $test: $(sim.diag.chem_failures) failed chemistry solves")

    tg = range(0.5, 500; length=200)
    pre = test == 1 ? "" : "Test 1, "
    pr = plot(tg, [P.stromgren_radius_analytic(t * MYR) / KPC for t in tg]; c=:black, lw=1.5,
              label=pre * "analytic", xlabel="t (Myr)", ylabel="ionized radius (kpc)",
              legend=:bottomright)
    plot!(pr, tg, [P.stromgren_radius_finite_c(t * MYR; chat) / KPC for t in tg]; c=:black,
          ls=:dash, label=pre * "finite chat")
    plot!(pr, ht, hr; c=1, lw=2, label="Honghu")
    px = plot(; xlabel="r (kpc)", ylabel="neutral fraction", yscale=:log10, ylims=(1e-5, 2),
              legend=:bottomright)
    for (m, (tm, r, xHI, _)) in enumerate(profiles)
        plot!(px, r, max.(xHI, 1e-5); c=m, lw=1.5, label="$tm Myr")
    end
    panels = Any[pr, px]
    if test == 2
        pT = plot(; xlabel="r (kpc)", ylabel="temperature (K)", yscale=:log10, legend=:topright)
        for (m, (tm, r, _, T)) in enumerate(profiles)
            plot!(pT, r, T; c=m, lw=1.5, label="$tm Myr")
        end
        push!(panels, pT)
    end
    save(plot(panels...; layout=(1, length(panels)), size=(470 * length(panels), 400),
              plot_title=@sprintf("Iliev et al. Test %d, %d^3 octant, chat = %g c", test, n,
                                  chat_factor),
              plot_titlevspan=0.08, bottom_margin=5Plots.mm, left_margin=8Plots.mm),
         "stromgren_test$test.png")
end

# The ionized fraction of hydrogen, x_H+ = X_H+ / (X_H0 + X_H+), of every interior cell.
hydrogen_ionization(sim) = (a = first(field(sim, :X_1)); b = first(field(sim, :X_2)); b ./ (a .+ b))
median_of(v) = isempty(v) ? NaN : sort(v)[cld(length(v), 2)]

# Iliev et al. (2009) Test 5: the ionized radius against two approximate D-type solutions,
# and spherically averaged profiles of the density and the temperature. Prints the radius,
# the peak density and the median temperature of the ionized gas at the output times, which
# the test problem page tabulates.
function figure_stromgren5(; n=32, chat_factor=3e-4)
    sim, _ = P.stromgren_iliev(; test=5, n, chat_factor)
    rho0 = first(field(sim, :density))[1, 1, 1]
    ht, hr = [0.0], [0.0]
    record(s) = (push!(ht, s.t / MYR); push!(hr, P.ionized_radius(s) / KPC); true)
    profiles = []
    for tm in (10, 30, 100, 200, 300, 400, 500)
        run!(sim; tmax=tm * MYR, verbose=false, callback=record)
        rho, T, x = first(field(sim, :density)) ./ rho0, gas_temperature(sim), hydrogen_ionization(sim)
        @printf("  Test 5, %3d Myr: r_I = %.3f kpc, n_max/n_0 = %.2f, median T(x > 0.9) = %.0f K\n",
                tm, hr[end], maximum(rho), median_of(T[x.>0.9]))
        if tm in (100, 300, 500)
            r, rr = radial_average(sim, rho)
            push!(profiles, (tm, r, rr, radial_average(sim, T)[2]))
        end
    end
    d = sim.diag
    println("  Test 5: $(d.chem_failures) failed chemistry solves in $(d.chem_cells), $(d.floors_hydro) gas floors")

    # Spitzer (1978) and Hosokawa & Inutsuka (2006), from the Stromgren radius at t = 0, with
    # the sound speed of ionized hydrogen at 1e4 K. Neither has the R-type phase.
    tg = range(0, 500; length=200)
    RS, c = 5.39, 12.85e5 * MYR / KPC
    pr = plot(tg, RS .* (1 .+ 7c .* tg ./ 4RS) .^ (4 / 7); c=:black, ls=:dash, label="Spitzer",
              xlabel="t (Myr)", ylabel="ionized radius (kpc)", legend=:bottomright)
    plot!(pr, tg, RS .* (1 .+ 7sqrt(4 / 3) * c .* tg ./ 4RS) .^ (4 / 7); c=:black, ls=:dot,
          label="Hosokawa & Inutsuka")
    plot!(pr, ht, hr; c=1, lw=2, label="Honghu")
    pn = plot(; xlabel="r (kpc)", ylabel="n / n_0", legend=:topleft)
    pT = plot(; xlabel="r (kpc)", ylabel="temperature (K)", yscale=:log10, legend=:topright)
    for (m, (tm, r, rr, T)) in enumerate(profiles)
        plot!(pn, r, rr; c=m, lw=1.5, label="$tm Myr")
        plot!(pT, r, T; c=m, lw=1.5, label="$tm Myr")
    end
    save(plot(pr, pn, pT; layout=(1, 3), size=(1410, 400),
              plot_title=@sprintf("Iliev et al. (2009) Test 5, %d^3 octant, chat = %g c", n, chat_factor),
              plot_titlevspan=0.08, bottom_margin=5Plots.mm, left_margin=8Plots.mm),
         "stromgren_test5.png")
end

# The D-type front against time: the effective radius against the Spitzer radius and the
# radius of Hosokawa & Inutsuka (2006), which includes the inertia of the shell, and the
# median temperatures of the cavity and of the neutral gas against their equilibria, each with
# the bound of test/test_stromgren.jl (which runs 16^3 to 0.3 of the end time). Prints both at
# five times, which the test problem page tabulates.
# The page shows n = 32 (`dtype_front`, about 3 minutes); `dtype_front64` makes the same figure
# at n = 64, 8 times the cells and about twice the steps, into artifacts/dtype_front/.
function figure_dtype_front(; n=32, dir=OUT, file="dtype_front.png")
    sim, tmax = P.dtype_front(; n, solver=BackwardEulerChem())
    dx = sim.grid.dx[1]
    Teq = P.dtype_equilibrium_temperatures()
    ts, dr, er, eh, rr, rs, rh, Tc, Tn = (Float64[] for _ in 1:9)
    for m in 1:20
        run!(sim; tmax=m * tmax / 20, verbose=false)
        ref = P.dtype_front_reference(sim.t)
        r, T, x = P.ionized_radius(sim), gas_temperature(sim), hydrogen_ionization(sim)
        push!(ts, sim.t / ref.t_s); push!(rr, r / dx); push!(rs, ref.r_spitzer / dx); push!(rh, ref.r_hi / dx)
        push!(dr, (r - ref.r_spitzer) / dx); push!(er, r / ref.r_spitzer - 1); push!(eh, ref.r_hi / ref.r_spitzer - 1)
        push!(Tc, median_of(T[x.>0.9]) / Teq.ionized - 1); push!(Tn, median_of(T[x.<1e-4]) / Teq.neutral - 1)
        m % 4 == 0 && @printf("  D-type front, t = %5.2f t_s: r / r_Spitzer - 1 = %+.2f%% (%+.2f cells), T_cavity %+.2f%%, T_neutral %+.2f%%\n",
                              ts[end], 100er[end], dr[end], 100Tc[end], 100Tn[end])
    end
    d = sim.diag
    println("  D-type front: $(d.chem_failures) failed chemistry solves in $(d.chem_cells), $(sim.step) steps")
    rtol_r, rtol_T = 5.0, 1.0                  # the test's bounds, in per cent
    pr = plot(ts, rs; c=:black, ls=:dash, label="Spitzer", xlabel="t / t_s", ylabel="radius (cells)",
              legend=:bottomright)
    plot!(pr, ts, rh; c=:black, ls=:dot, label="Hosokawa & Inutsuka")
    plot!(pr, ts, rr; c=1, lw=2, m=:circle, ms=3, label="Honghu")
    pd = plot(ts, 100er; c=1, lw=2, m=:circle, ms=3, label="Honghu", xlabel="t / t_s",
              ylabel="r / r_Spitzer - 1 (%)", ylims=(-2rtol_r, 2rtol_r), legend=:bottomright)
    plot!(pd, ts, 100eh; c=:black, ls=:dot, label="Hosokawa & Inutsuka")
    hline!(pd, [-rtol_r, rtol_r]; c=:gray, ls=:dash, label="test bound")
    pT = plot(ts, 100Tc; c=1, lw=2, m=:circle, ms=3, label="cavity", xlabel="t / t_s",
              ylabel="T / T_eq - 1 (%)", ylims=(-1.3rtol_T, 1.3rtol_T), legend=:bottomright)
    plot!(pT, ts, 100Tn; c=2, lw=2, m=:utriangle, ms=3, label="neutral gas")
    hline!(pT, [-rtol_T, rtol_T]; c=:gray, ls=:dash, label="test bound")
    p = plot(pr, pd, pT; layout=(1, 3), size=(1410, 400),
             plot_title="D-type front, $(n)^3 octant",
             plot_titlevspan=0.08, bottom_margin=5Plots.mm, left_margin=8Plots.mm)
    mkpath(dir)
    savefig(p, joinpath(dir, file))
    println("  wrote ", joinpath(dir, file))
end

# --- MHD: the shock tubes against Quokka, the Alfven wave, Orszag-Tang ----------

readline_quokka(name) =
    permutedims(reduce(hcat, [parse.(Float64, split(l))
                              for l in eachline(joinpath(@__DIR__, "..", "test", "data", "quokka", name))
                              if !startswith(l, "#")]))

# One shock tube against Quokka's run with the same scheme and step: the PLM profiles,
# and the L1 difference of every variable for PCM, PLM and PPM. Ryu-Jones is scored on
# x < 0.9, as in the tests (Quokka holds the boundary states, this run has outflow).
function figure_mhd_tube(tag, problem, title, cols, xmax)
    names = ("density", "x velocity", "y velocity", "z velocity", "pressure", "b_y", "b_z")
    profiles = nothing
    println("  $title, L1 difference from Quokka (x < $xmax):")
    for (rtag, recon) in (("pcm", PCM()), ("plm", PLM(Sweby(1.5))), ("ppm", PPM()))
        ref = readline_quokka("$(tag)_$(rtag).txt")
        sim, tmax = problem(n=size(ref, 1), reconstruction=recon, integrator=SSPRK2())
        for _ in 1:round(Int, tmax / 2.5e-4)
            step!(sim, 2.5e-4)
        end
        pr = primitives(sim)
        mine = hcat(pr[1, :, 1, 1], pr[2, :, 1, 1], pr[3, :, 1, 1], pr[4, :, 1, 1], pr[5, :, 1, 1],
                    first(field(sim, :by))[:, 1, 1], first(field(sim, :bz))[:, 1, 1])
        w = ref[:, 1] .< xmax
        diffs = [any(!=(0), ref[w, c+1]) ?
                 @sprintf("%.1e", sum(abs, mine[w, c] .- ref[w, c+1]) / sum(abs, ref[w, c+1])) : "--"
                 for c in 1:7]
        println("    ", rpad(uppercase(rtag), 4), join((@sprintf("%s %s", names[c], diffs[c]) for c in 1:7), ", "))
        rtag == "plm" && (profiles = (ref, mine))
    end
    ref, mine = profiles
    panels = map(enumerate(cols)) do (m, c)
        pl = plot(ref[:, 1], ref[:, c+1]; lw=1.5, c=:black, label=m == 1 ? "Quokka" : "",
                  xlabel="x", ylabel=names[c])
        scatter!(pl, ref[:, 1], mine[:, c]; ms=1.5, msw=0, c=1, label=m == 1 ? "Honghu" : "")
    end
    save(plot(panels...; layout=(1, length(cols)), size=(1250, 300), plot_title=title,
              plot_titlevspan=0.1, bottom_margin=6Plots.mm, left_margin=5Plots.mm),
         "mhd_$(tag).png")
end

# The oblique circularly polarised Alfven wave after one period: L1 error of b_z over
# the amplitude against resolution, with PLM and PPM.
function figure_mhd_alfven(ns=(16, 32, 64, 128))
    function err(n, recon)
        sim, tmax = P.alfven_wave(; n, reconstruction=recon, integrator=SSPRK2())
        g = sim.grid
        bz(s) = [Honghu.cell_centred_field(s.B, 3, i, j, 1) for i in g.lo[1]:g.hi[1], j in g.lo[2]:g.hi[2]]
        b0 = bz(sim)
        run!(sim; tmax, verbose=false)
        sum(abs, bz(sim) .- b0) / length(b0) / 0.1
    end
    pl = plot(xscale=:log10, yscale=:log10, xlabel="cells per side (n, the box is 2n x n)",
              ylabel="L1 error of b_z / amplitude", legend=:bottomleft,
              title="circularly polarised Alfven wave, one period")
    for (lbl, recon) in (("PLM (Sweby 1.5)", PLM(Sweby(1.5))), ("PPM", PPM()))
        e = [err(n, recon) for n in ns]
        println("  Alfven wave, ", lbl, ": ", join((@sprintf("n=%d %.3e", n, x) for (n, x) in zip(ns, e)), ", "),
                "; orders ", join((@sprintf("%.2f", log2(e[i] / e[i+1])) for i in 1:length(e)-1), ", "))
        plot!(pl, collect(ns), e; marker=:o, label=lbl)
    end
    plot!(pl, collect(ns), 0.05 .* (16 ./ collect(ns)) .^ 2; ls=:dash, c=:gray, label="second order")
    save(plot(pl; size=(520, 400)), "mhd_alfven.png")
end

# --- Hydrodynamics in Float64, mixed and single precision ---------------------
# The hydrodynamic test problems in the three precisions of docs/hydrodynamics.md §2.8: the
# table, and the error against resolution of a wave of density and of a sound wave.
const PRECISIONS = ("Float64" => (;), "mixed" => (; flux_precision=Float32), "single" => (; T=Float32))

function figure_precision()
    row(name, f) = println("  | ", name, " | ", join((f(kw) for (_, kw) in PRECISIONS), " | "), " |")
    function finish!(sim, tmax)
        run!(sim; tmax, verbose=false)
        nrepaired(sim) == 0 || error("floor repairs in a run of figure_precision")
        return sim
    end
    # the L1 error of the density along x against `exact(x)`
    l1(sim, exact) = (n = sim.grid.n[1]; r = primitives(sim)[1, :, 1, 1];
                      sum(abs(r[i] - exact((i - 0.5) / n)) for i in 1:n) / n)
    drift(sim, t0) = (t1 = conserved_totals(sim);
                      max(abs(t1.mass / t0.mass - 1), abs(t1.energy_total / t0.energy_total - 1)))
    println("  | problem | ", join(first.(PRECISIONS), " | "), " |")
    for n in (256, 4096)
        row("Sod, $n cells, L1 of rho", kw -> begin
            s = finish!(P.sod_shock_tube(; n, kw...)...)
            @sprintf("%.4e", l1(s, x -> P.sod_exact(x, Float64(s.t))[1]))
        end)
    end
    tubes = (("Toro 2 (123)", (1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.15),
             ("Toro 3 (blast)", (1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), 0.012),
             ("Toro 4 (blast)", (1.0, 0.0, 0.01), (1.0, 0.0, 100.0), 0.035),
             ("Toro 5 (collision)", (5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095), 0.035))
    for (name, L, R, tmax) in tubes
        row("$name, 200 cells, L1 of rho", kw -> begin
            s = Simulation(; n=(200, 1, 1), eos=IdealGas(gamma=1.4), boundaries=Boundaries(Outflow()), kw...)
            set_initial_conditions!(s) do x, y, z
                x < 0.5 ? (rho=L[1], vx=L[2], p=L[3]) : (rho=R[1], vx=R[2], p=R[3])
            end
            finish!(s, tmax)
            @sprintf("%.4e", l1(s, x -> P.sod_exact(x, Float64(s.t); rhoL=L[1], uL=L[2], pL=L[3], rhoR=R[1],
                                                    uR=R[2], pR=R[3], gamma=1.4)[1]))
        end)
    end
    row("Kelvin-Helmholtz, 128^2, change of mass and energy", kw -> begin
        s, _ = P.kelvin_helmholtz(; n=128, kw...)
        t0 = conserved_totals(s)
        @sprintf("%.1e", drift(finish!(s, 1.0), t0))
    end)
    ref = nothing
    row("Sedov, 96^3, change of mass and energy; shock radius over the exact one; largest difference of rho", kw -> begin
        s, tmax = P.sedov_blast(; n=96, kw...)
        t0 = conserved_totals(s)
        finish!(s, tmax)
        r = Float64.(primitives(s)[1, :, :, :])
        ref === nothing && (ref = r)
        R = coordinates(s.grid, 1)[47+argmax(r[48:end, 48, 48])]
        @sprintf("%.1e; %.4f; %.1e", drift(s, t0), R / (1.152 * tmax^0.4), maximum(abs, r .- ref) / maximum(ref))
    end)

    # a wave of density carried at uniform pressure and velocity: the round-off of the total energy
    # shows in the pressure, as the square of the Mach number
    for M in (10, 100, 300, 1000)
        row("Density wave at Mach $M, rms error of p", kw -> begin
            p0 = 1 / (5 / 3 * M^2)
            s = Simulation(; n=(256, 1, 1), boundaries=Boundaries(Periodic()), kw...)
            set_initial_conditions!((x, y, z) -> (rho=1 + 0.3sinpi(2x), vx=0.8, vy=0.6, p=p0), s)
            run!(s; tmax=0.2, verbose=false)
            p = Float64.(primitives(s)[5, :, 1, 1]) ./ p0 .- 1
            @sprintf("%.1e (%d repairs)", sqrt(sum(abs2, p) / 256), nrepaired(s))
        end)
    end
    for (name, kw) in PRECISIONS[[1, 3]]
        s = finish!(P.cold_compression(; dual_energy=DualEnergy(), kw...)...)
        q = Float64.(primitives(s))
        println("  cold compression at Mach 1000 with DualEnergy, $name: largest error of the entropy ",
                @sprintf("%.1e", maximum(abs, q[5, :, 1, 1] ./ q[1, :, 1, 1] .^ (5 / 3) .* (5 / 3 * 1e6) .- 1)))
    end

    waves(n, A) = kw -> begin
        s, tmax = P.linear_wave(; n, amplitude=A, cfl=0.4, kw...)
        U0 = copy(s.U)
        finish!(s, tmax)
        Float64(P.linear_wave_errors(s, U0).rms) / A
    end
    advect(n) = kw -> l1(finish!(P.smooth_advection(; n, integrator=SSPRK3(), kw...)...), x -> 1 + 0.5sinpi(2x))
    panels = []
    for (f, ns, name, title, ylab) in
        ((advect, (16, 64, 256, 1024), "smooth advection", "Smooth advection, PPM, SSP-RK3", "L1 error of density"),
         (n -> waves(n, 1e-4), (16, 32, 64), "sound wave, A = 1e-4", "3D sound wave, amplitude 1e-4", "RMS-L1 error / amplitude"),
         (n -> waves(n, 1e-6), (16, 32, 64), "sound wave, A = 1e-6", "3D sound wave, amplitude 1e-6", "RMS-L1 error / amplitude"))
        errs = [[f(n)(kw) for (_, kw) in PRECISIONS] for n in ns]
        for (n, e) in zip(ns, errs)
            println("  | $name, n = $n | ", join((@sprintf("%.3e", x) for x in e), " | "), " |")
        end
        pl = plot(; xscale=:log10, yscale=:log10, xlabel="n", ylabel=ylab, title, xticks=(collect(ns), string.(ns)))
        for (i, (lbl, _)) in enumerate(PRECISIONS)
            plot!(pl, collect(ns), getindex.(errs, i); marker=(:circle, :diamond, :utriangle)[i], c=i, lw=1.5,
                  ls=(:solid, :dash, :dot)[i], label=isempty(panels) ? lbl : "")
        end
        push!(panels, pl)
    end
    save(plot(panels...; layout=(1, 3), size=(1150, 340), left_margin=5Plots.mm, bottom_margin=5Plots.mm), "precision.png")
end

# AthenaK's 3D linear wave (Problems.linear_wave), hydrodynamics (left sound wave) and MHD
# (left fast wave), after one period: the RMS of the L1 errors over the amplitude, with
# PLM with the van Leer limiter, LLF and SSPRK2 at AthenaK's step, and with
# Honghu's default (PPM, HLLC or HLLD, SSPRK2, Courant number 0.9), and with that at 0.4,
# where the time error is small. Amplitude 1e-6, so that
# the nonlinear distortion stays below the truncation error at n = 128.
function figure_linear_wave(ns=(16, 32, 64, 128); amplitude=1e-6)
    schemes = (("PLM (van Leer), LLF", mhd -> (reconstruction=PLM(VanLeer()),
                                                         riemann=mhd ? LLFMHD() : LLF(), cfl=0.9)),
               ("default: PPM, HLLC / HLLD, cfl = 0.9", mhd -> (;)),
               ("PPM, HLLC / HLLD, cfl = 0.4", mhd -> (; cfl=0.4)))
    panels = map((false, true)) do mhd
        pl = plot(xscale=:log10, yscale=:log10, xlabel="n (the grid is 2n x n x n)",
                  ylabel="RMS L1 error / amplitude", legend=:bottomleft,
                  title=mhd ? "MHD, left fast wave" : "hydrodynamics, left sound wave")
        for (lbl, kw) in schemes
            e = map(collect(ns)) do n
                sim, tmax = P.linear_wave(; n, mhd, amplitude, kw(mhd)...)
                U0, B0 = copy(sim.U), mhd ? deepcopy(sim.B) : nothing
                run!(sim; tmax, verbose=false)
                nrepaired(sim) == 0 || @warn "floor repairs" n mhd lbl nrepaired(sim)
                P.linear_wave_errors(sim, U0, B0).rms / amplitude
            end
            println("  linear wave, ", mhd ? "MHD" : "hydro", ", ", lbl, ": ",
                    join((@sprintf("n=%d %.3e", n, x) for (n, x) in zip(ns, e)), ", "),
                    "; orders ", join((@sprintf("%.2f", log2(e[i] / e[i+1])) for i in 1:length(e)-1), ", "))
            plot!(pl, collect(ns), e; marker=:o, label=lbl)
        end
        plot!(pl, collect(ns), 0.2 .* (16 ./ collect(ns)) .^ 2; ls=:dash, c=:gray, label="second order")
    end
    save(plot(panels...; layout=(1, 2), size=(1000, 400), left_margin=4Plots.mm,
              bottom_margin=4Plots.mm), "linear_wave.png")
end

# The Courant number of the default (docs/hydrodynamics.md): the error of a sound wave along x
# after one period, where one direction carries the whole Courant number.
function table_courant(ns=(32, 64, 128); amplitude=1e-6)
    for (lbl, kw) in (("PPM, SSPRK2", (;)), ("PLM, SSPRK2", (; reconstruction=PLM())),
                      ("PPM, SSPRK3", (; integrator=SSPRK3()))), cfl in (0.3, 0.6, 0.9)
        e = map(ns) do n
            sim, tmax = P.linear_wave(; nx=n, ny=1, nz=1, amplitude, cfl, kw...)
            U0 = copy(sim.U)
            run!(sim; tmax, verbose=false)
            P.linear_wave_errors(sim, U0).rms / amplitude
        end
        println("  1D sound wave, ", lbl, ", cfl ", cfl, ": ",
                join((@sprintf("n=%d %.3e", n, x) for (n, x) in zip(ns, e)), ", "))
    end
end

function figure_mhd_orszag_tang(n=256)
    sim, tmax = P.orszag_tang(; n, integrator=SSPRK2())
    t0 = conserved_totals(sim)
    run!(sim; tmax, verbose=false)
    t1 = conserved_totals(sim)
    bmax = maximum(maximum(abs, sim.B[d]) for d in 1:3)
    @printf("  Orszag-Tang %d^2 to t = %.2f: %d steps, max |div b| dx / max |b| = %.1e, mass drift %.1e, energy drift %.1e, %d repairs\n",
            n, sim.t, sim.step, maximum(abs, Honghu.divergence_b(sim)) * sim.grid.dx[1] / bmax,
            abs(t1.mass - t0.mass) / t0.mass, abs(t1.energy_total - t0.energy_total) / t0.energy_total,
            nrepaired(sim))
    panels = [plotstate(sim; var=v, c=:viridis, title=t)
              for (v, t) in ((:density, "density"), (:pressure, "pressure"),
                             (:magnetic_pressure, "magnetic pressure"))]
    save(plot(panels...; layout=(1, 3), size=(1300, 400)), "mhd_orszag_tang.png")
end

# The Boris correction (docs/boris.md): ideal MHD (GlobalBoris(Inf)), the global and the adaptive
# correction at c_B0 = 2, PPM of the specific internal energy, SSPRK2, HLLD, CFL 0.3.
const BORIS_RUNS = (("ideal", GlobalBoris(Inf)), ("global", GlobalBoris(2.0)), ("adaptive", AdaptiveBoris(2.0)))
const BORIS_KW = (reconstruction=PPM(), integrator=SSPRK2(), riemann=HLLD(), cfl=0.3, reconstruct_eint=true, flattening=true)

function figure_boris_pulse()
    pl = plot(xlabel="x", ylabel="b_y / 10^-6", xlims=(0.15, 0.55), legend=:topleft)
    println("  pulse, rho_low = 1e-4, c_B0 = 2, 256 cells, t = 0.2:")
    println("  | run | steps | L1 error of b_y (dense gas) |")
    for (lab, b) in BORIS_RUNS
        sim, _, exact = P.boris_pulse(; n=256, rho_low=1e-4, boris=b, BORIS_KW...)
        tmax = 0.2
        run!(sim; tmax, verbose=false)
        x = coordinates(sim.grid, 1)
        by = field(sim, :by)[1][:, 1, 1]
        d = x .< 0.5
        ex = exact.(x, tmax)
        @printf("  | %s | %d | %.2f%% |\n", lab, sim.step, 100 * sum(abs, by[d] .- ex[d]) / sum(abs, ex[d]))
        lab == "ideal" && plot!(pl, x, ex ./ 1e-6; c=:black, ls=:dot, label="exact")
        plot!(pl, x, by ./ 1e-6; label=lab, lw=lab == "ideal" ? 3 : 1.5, alpha=lab == "ideal" ? 0.4 : 1)
    end
    save(plot(pl; size=(560, 360)), "boris_pulse.png")
end

function figure_boris_tube()
    prof = Dict{String,Any}()
    println("  Brio-Wu (gamma = 5/3), c_B0 = 2, 256 cells, t = 0.1:")
    println("  | run | steps | rho | b_y | corrected |")
    ref = nothing
    for (lab, b) in BORIS_RUNS
        sim, tmax = P.brio_wu(; n=256, gamma=5 / 3, boris=b, BORIS_KW...)
        frac, gfull, prev, dts = 0.0, nothing, nothing, (0.0, 0.0)
        cb = s -> begin
            g = Honghu.has_boris(s) ? field(s, :gamma_A)[1][:, 1, 1] : ones(256)
            frac += count(>(1), g) / 256
            prev, gfull = gfull, g
            dts = (dts[2], s.dt)
            true
        end
        run!(sim; tmax, verbose=false, callback=cb)
        f = (field(sim, :density)[1][:, 1, 1], field(sim, :by)[1][:, 1, 1])
        lab == "ideal" && (ref = f)
        @printf("  | %s | %d | %.1e | %.1e | %.0f%% |\n", lab, sim.step, sum(abs, f[1] .- ref[1]) / 256,
                sum(abs, f[2] .- ref[2]) / 256, 100 * frac / sim.step)
        prof[lab] = (coordinates(sim.grid, 1), f..., dts[2] >= dts[1] ? gfull : prev)
    end
    panels = map(((2, "density"), (3, "b_y"))) do (c, lbl)
        p = plot(xlabel="x", ylabel=lbl, legend=c == 2 ? :bottomleft : false)
        for (lab, _) in BORIS_RUNS
            plot!(p, prof[lab][1], prof[lab][c]; label=lab, lw=lab == "ideal" ? 3 : 1.5, alpha=lab == "ideal" ? 0.4 : 1)
        end
        p
    end
    pg = plot(xlabel="x", ylabel="gamma_A", legend=false)
    for (c, lab) in ((2, "global"), (3, "adaptive"))
        plot!(pg, prof[lab][1], prof[lab][4]; c, lw=1.5)
    end
    save(plot(panels..., pg; layout=(1, 3), size=(1250, 320), bottom_margin=6Plots.mm, left_margin=5Plots.mm),
         "boris_tube.png")
end

# --- Boris with momentum sources: a periodic atmosphere and a Jeans wave along the field ---

# The periodic isothermal atmosphere: rho = p = exp(2 (cos 2 pi x - 1)), b_x = 1, gravity
# g = -4 pi sin 2 pi x through strang_sources, in the form of the gravity kick.
bsrc_rho(x) = exp(2 * (cospi(2x) - 1))
function bsrc_gravity!(sim, t, dt, order)
    g, U = sim.grid, sim.U
    for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]
        x = Honghu.cellcenter(g, i, j, k)[1]
        rho, px = U[Honghu.IRHO, i, j, k], U[Honghu.IMX, i, j, k]
        pn = px - dt * rho * 4pi * sinpi(2x)
        U[Honghu.IEGAS, i, j, k] += (pn^2 - px^2) / (2rho)
        U[Honghu.IMX, i, j, k] = pn
    end
end

# Over three sound crossings: the largest Mach number over the run (sampled 20 times), the
# relative L1 density error at the end, the steps and the range of gamma_A at the start. With
# `old_kick = true` the same gravity is kicked by hand around each step instead of through
# strang_sources, so the Boris rescaling never sees it: the kick of rho u, not
# (rho + rho_A) u. That run stops at its first floor repair, and `tend` says when.
function bsrc_atmosphere(n, boris; old_kick=false)
    sim = Simulation(n=(n, 1, 1), mhd=true, boris=boris, cfl=0.4, reconstruction=PLM(),
                     boundaries=Boundaries(Periodic()), strang_sources=old_kick ? nothing : bsrc_gravity!)
    set_initial_conditions!((x, y, z) -> (rho=bsrc_rho(x), p=bsrc_rho(x), bx=1.0), sim)
    g = sim.grid
    ir = g.lo[1]:g.hi[1]
    gA = (1.0, 1.0)
    if boris !== nothing
        Honghu.boris_inertia!(sim, timestep(sim))
        gA = extrema(1 .+ sim.mw.rhoA[1, ir, 1, 1] ./ sim.U[1, ir, 1, 1])
    end
    req = [bsrc_rho(Honghu.cellcenter(g, i, 1, 1)[1]) for i in ir]
    tmax = 3 / sqrt(5 / 3)
    mach = 0.0
    for c in 1:20
        tc = c * tmax / 20
        if old_kick
            while sim.t < tc * (1 - 1e-12) && nrepaired(sim) == 0
                dt = min(timestep(sim), tc - sim.t)
                bsrc_gravity!(sim, sim.t, dt / 2, Honghu.SourceForward)
                step!(sim, dt)
                bsrc_gravity!(sim, sim.t, dt / 2, Honghu.SourceReverse)
                Honghu.enforce_state!(sim)
            end
        else
            run!(sim; tmax=tc, verbose=false)
        end
        mach = max(mach, maximum(field(sim, :mach)[1]))
        nrepaired(sim) > 0 && break
    end
    dens = sum(abs, vec(field(sim, :density)[1]) .- req) / sum(req)
    (mach=mach, density=dens, steps=sim.step, gA=gA, repaired=nrepaired(sim), tend=sim.t)
end

# The Jeans wave of `jeans_wave` along b_x = 2, with GlobalBoris(1) (rho_A = 4, gamma_A = 5) or
# without Boris. With `old_kick = true` the simulation has no gravity of its own: the
# acceleration of a twin with self-gravity, solved for the same density, is kicked into rho u
# by hand around each step. Measured: for k_J/k = 1/2, omega = pi / (2 t0) from the first zero
# t0 of the mode amplitude, or, if the amplitude has not crossed zero by the time the relation
# puts it there, the growth rate acosh(A/A0)/t then; for k_J/k = 2, the growth rate at
# gamma t = 2 of the relation.
function bsrc_jeans(kJ, boris; old_kick=false)
    twin, _ = P.jeans_wave(; n=64, kJ_over_k=kJ, mhd=true, boris, cfl=boris === nothing ? 0.4 : nothing)
    sim = old_kick ? Simulation(n=(64, 1, 1), eos=IdealGas(gamma=5 / 3), boundaries=Boundaries(Periodic()),
                                mhd=true, boris=boris) : twin
    set_initial_conditions!(sim) do x, y, z
        rho = 1 + 1e-4 * cospi(2x)
        (rho=rho, p=rho^(5 / 3) / (5 / 3), bx=2.0)
    end
    g = sim.grid
    function kick!(dt)
        copyto!(twin.U, sim.U)
        acc = Honghu._gravitational_acceleration(twin, 1)
        for i in 1:g.n[1]
            Honghu._kick_cell!(sim.U, i + g.ng[1], g.lo[2], g.lo[3], dt, acc[i, 1, 1], 0.0, 0.0)
        end
    end
    function advance!()
        dt = timestep(sim)
        old_kick && kick!(dt / 2)
        step!(sim, dt)
        old_kick && (kick!(dt / 2); Honghu.enforce_state!(sim))
    end
    gA = boris === nothing ? 1.0 : 5.0
    w2 = (2pi)^2 * (1 - kJ^2) / gA
    amp() = first(P.jeans_amplitude(sim; kJ_over_k=kJ))
    if w2 > 0
        tz = pi / (2sqrt(w2))                       # the first zero of the relation
        a0 = amp()
        while sim.t < 1.5tz
            advance!()
            a1 = amp()
            a1 <= 0 && return (relation=sqrt(w2), quantity="omega",
                               measured=pi / (2(sim.t - sim.dt * a1 / (a1 - a0))), steps=sim.step)
            a0 = a1
            if sim.t >= tz && a1 > 1e-4                 # past the zero, and grown
                return (relation=sqrt(w2), quantity="growth rate", measured=acosh(a1 / 1e-4) / sim.t,
                        steps=sim.step)
            end
        end
        error("the Jeans wave neither crossed zero nor grew")
    else
        tend = 2 / sqrt(-w2)
        while sim.t < tend * (1 - 1e-12)
            advance!()
        end
        return (relation=sqrt(-w2), quantity="growth rate", measured=acosh(amp() / 1e-4) / sim.t,
                steps=sim.step)
    end
end

function table_boris_sources()
    for n in (32, 64)
        for (lbl, b, ok) in (("no Boris", nothing, false), ("adaptive Boris correction", AdaptiveBoris(2.0), false),
                             ("adaptive Boris correction, old kick", AdaptiveBoris(2.0), true))
            r = bsrc_atmosphere(n, b; old_kick=ok)
            @printf("  boris_sources atmosphere n = %d, %-36s steps %5d, gamma_A %.3g-%.3g, max Mach %.2e, L1 density %.2e, repairs %d, t = %.3f\n",
                    n, lbl, r.steps, r.gA..., r.mach, r.density, r.repaired, r.tend)
        end
    end
    for kJ in (0.5, 2.0), (lbl, b, ok) in (("no Boris", nothing, false), ("Boris correction", GlobalBoris(1.0), false),
                                            ("Boris correction, old kick", GlobalBoris(1.0), true))
        r = bsrc_jeans(kJ, b; old_kick=ok)
        @printf("  boris_sources Jeans kJ/k = %.1f, %-27s relation %s %.5f, measured %s %.5f, steps %d\n",
                kJ, lbl, kJ < 1 ? "omega" : "growth rate", r.relation, r.quantity, r.measured, r.steps)
    end
end

# The radiation drag on a gas with Boris inertia, `boris_radiation_drag` (docs/tests-mhd.md,
# "Boris: radiation force"): with no Boris, with GlobalBoris(1) (rho_A = 1), and with the
# impulse given to rho u, which in this uniform box is the run with no Boris, measured against
# the corrected solution. At the step dt: u at the end, the largest |u - u_exact| / v0 over the
# run, and the relative changes of (rho + rho_A) u + F/(c chat), E + rho_A u^2/2 + (c/chat) E
# and E + (c/chat) E from the end of the first step to the end, with rho_A = `rA`.
function brad_run(boris, ref, rA, dt)
    sim, tmax, _ = P.boris_radiation_drag(; boris)
    _, _, exact = P.boris_radiation_drag(; boris=ref)
    g = sim.grid
    function sums()
        I = (g.lo[1]:g.hi[1], 1, 1)
        rho, u = sim.U[1, I...], sim.U[2, I...] ./ sim.U[1, I...]
        e, er, f = sim.U[5, I...], sim.R[Honghu.IERAD, I...], sim.R[Honghu.IFRX, I...]
        (sum((rho .+ rA) .* u .+ f ./ 100), sum(e .+ rA .* u .^ 2 ./ 2 .+ er), sum(e .+ er))  # c = chat = 10
    end
    err = 0.0
    s0 = nothing
    for n in 1:round(Int, tmax / dt)
        step!(sim, dt)
        n == 1 && (s0 = sums())
        err = max(err, abs(field(sim, :vx)[1][1] - exact(sim.t)) / 0.1)
    end
    (u=field(sim, :vx)[1][1], exact=exact(sim.t), err=err, drift=(sums() .- s0) ./ s0,
     repaired=nrepaired(sim))
end

function table_boris_radiation()
    for (lbl, b, ref, rA) in (("no Boris", nothing, nothing, 0.0),
                              ("Boris correction", GlobalBoris(1.0), GlobalBoris(1.0), 1.0),
                              ("Boris correction, impulse to rho u", nothing, GlobalBoris(1.0), 1.0))
        r2 = brad_run(b, ref, rA, 2e-3)
        r1 = brad_run(b, ref, rA, 1e-3)
        @printf("  boris_radiation %-35s u/v0 %.5f, exact %.5f, max error/v0 %.2e (dt = 2e-3) %.2e (dt = 1e-3), drift P_B %+.1e, E_B %+.1e, E %+.1e, repairs %d\n",
                lbl, r1.u / 0.1, r1.exact / 0.1, r2.err, r1.err, r1.drift..., r1.repaired)
    end
end

# --- Self-gravity: analytic potentials, the Jeans wave, the spherical collapse ---------

include(joinpath(@__DIR__, "..", "test", "quokka_hllc.jl"))   # Quokka's current HLLC

# L1 errors of phi and |g| (central differences) of a solver's answer against `phi_ex`
# and `g_ex` of the distance r from the centre (or of x in 1D).
function _gravity_errors(s, n, dx, coord, phi_ex, g_ex)
    p = s.phi
    g = Honghu._ghosts(n)
    ep = eg = 0.0
    for k in 1:n[3], j in 1:n[2], i in 1:n[1]
        I = (i + g[1], j + g[2], k + g[3])
        r = coord(i, j, k)
        ep += abs(p[I...] - phi_ex(r))
        gs = 0.0
        for d in 1:3
            n[d] > 1 || continue
            e = ntuple(q -> q == d ? 1 : 0, 3)
            gs += ((p[(I .+ e)...] - p[(I .- e)...]) / (2dx[d]))^2
        end
        eg += abs(sqrt(gs) - g_ex(r))
    end
    return ep / prod(n), eg / prod(n)
end

# The three analytic potentials of the tests, each against resolution: a periodic
# sinusoid (3D, along the diagonal), the isolated uniform sphere (3D, volume
# fractions) and the isolated uniform slab (1D). L f = 4 pi G rho with 4 pi G rho = 1.
function figure_gravity_convergence()
    cases = Dict{String,Vector{NTuple{3,Float64}}}()
    # periodic: f = -3 (2 pi)^2 sin(2 pi (x + y + z)), phi = that sinusoid
    for n in (16, 32, 64)
        h = 1 / n
        mg = Honghu.MultigridPoisson((n, n, n), (h, h, h); periodic=(true, true, true))
        s3(i, j, k) = sin(2pi * ((i - 0.5) + (j - 0.5) + (k - 0.5)) * h)
        for k in 1:n, j in 1:n, i in 1:n
            mg.rhs[i+1, j+1, k+1] = -3 * (2pi)^2 * s3(i, j, k)
        end
        Honghu.poisson_solve!(mg; reltol=1e-12)
        # phi and |g| along the diagonal wave, as functions of the cell
        ep = sum(abs(mg.phi[i+1, j+1, k+1] - s3(i, j, k)) for k in 1:n, j in 1:n, i in 1:n) / n^3
        gex(i, j, k) = 2pi * sqrt(3) * abs(cos(2pi * ((i - 0.5) + (j - 0.5) + (k - 0.5)) * h))
        p = mg.phi
        eg = sum(abs(sqrt(sum(((p[(i+1, j+1, k+1) .+ e...] - p[(i+1, j+1, k+1) .- e...]) / 2h)^2
                              for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))) - gex(i, j, k))
                 for k in 1:n, j in 1:n, i in 1:n) / n^3
        push!(get!(cases, "periodic sinusoid (3D)", NTuple{3,Float64}[]), (n, ep, eg))
    end
    # isolated uniform sphere of radius 0.3
    R = 0.3
    function frac(x, y, z, h; ns=16)
        r = sqrt((x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2)
        r < R - 0.87h && return 1.0
        r > R + 0.87h && return 0.0
        c = 0
        for a in 1:ns, b in 1:ns, q in 1:ns
            c += (x + ((a - 0.5) / ns - 0.5) * h - 0.5)^2 + (y + ((b - 0.5) / ns - 0.5) * h - 0.5)^2 +
                 (z + ((q - 0.5) / ns - 0.5) * h - 0.5)^2 < R^2
        end
        return c / ns^3
    end
    for n in (16, 32, 64)
        h = 1 / n
        ob = Honghu.OpenBoundaryPoisson((n, n, n), (h, h, h))
        rhs = Honghu.poisson_rhs(ob)
        Threads.@threads for k in 1:n
            for j in 1:n, i in 1:n
                rhs[i+1, j+1, k+1] = frac((i - 0.5)h, (j - 0.5)h, (k - 0.5)h, h)
            end
        end
        Honghu.poisson_solve!(ob; reltol=1e-12)
        ep, eg = _gravity_errors(ob, (n, n, n), (h, h, h),
                                 (i, j, k) -> sqrt(((i - 0.5)h - 0.5)^2 + ((j - 0.5)h - 0.5)^2 + ((k - 0.5)h - 0.5)^2),
                                 r -> r < R ? r^2 / 6 - R^2 / 2 : -R^3 / (3r), r -> r < R ? r / 3 : R^3 / (3r^2))
        push!(get!(cases, "isolated uniform sphere (3D)", NTuple{3,Float64}[]), (n, ep, eg))
    end
    # isolated uniform slab of half-width a = 1/4, its edges on cell faces:
    # phi = (x^2 + a^2)/2 inside, a|x| outside
    a = 0.25
    for n in (16, 32, 64, 128)
        h = 1 / n
        ob = Honghu.OpenBoundaryPoisson((n, 1, 1), (h, 1.0, 1.0))
        rhs = Honghu.poisson_rhs(ob)
        for i in 1:n
            lo, hi = (i - 1) * h - 0.5, i * h - 0.5
            rhs[i+1, 1, 1] = max(0.0, min(hi, a) - max(lo, -a)) / h
        end
        Honghu.poisson_solve!(ob; reltol=1e-12)
        ep, eg = _gravity_errors(ob, (n, 1, 1), (h, 1.0, 1.0), (i, j, k) -> abs((i - 0.5)h - 0.5),
                                 x -> x < a ? (x^2 + a^2) / 2 : a * x, x -> x < a ? x : a)
        push!(get!(cases, "isolated uniform slab (1D)", NTuple{3,Float64}[]), (n, ep, eg))
    end
    pl = plot(xscale=:log10, yscale=:log10, xlabel="cells per side", ylabel="L1 error",
              legend=:outerright, title="potential (solid) and acceleration (dashed)")
    for (m, name) in enumerate(sort(collect(keys(cases))))
        v = cases[name]
        ns = [x[1] for x in v]
        println("  ", name, ": ", join((@sprintf("n=%d phi %.2e g %.2e", x...) for x in v), ", "),
                "; orders phi ", join((@sprintf("%.2f", log2(v[i][2] / v[i+1][2])) for i in 1:length(v)-1), ", "),
                ", g ", join((@sprintf("%.2f", log2(v[i][3] / v[i+1][3])) for i in 1:length(v)-1), ", "))
        plot!(pl, ns, [x[2] for x in v]; marker=:o, c=m, label=name)
        # the slab's g is exact to round-off (the central difference of the discrete
        # Green's function sum), so it has no place on a log axis
        maximum(x[3] for x in v) > 1e-9 && plot!(pl, ns, [x[3] for x in v]; marker=:o, ls=:dash, c=m, label="")
    end
    plot!(pl, [16, 128], 1e-2 .* ([16, 128] ./ 16) .^ -2; c=:gray, ls=:dot, label="second order")
    save(plot(pl; size=(820, 420)), "gravity_convergence.png")
end

# The Jeans wave, oscillating (kJ/k = 1/2) and growing (kJ/k = 2), in 1D and along the
# diagonal of a 2D box: the mode amplitude against linear theory.
function figure_gravity_jeans()
    panels = map((0.5, 2.0)) do r
        pl = plot(xlabel=r < 1 ? "omega t" : "gamma t", ylabel="amplitude / A",
                  title=r < 1 ? "kJ/k = 1/2: oscillation" : "kJ/k = 2: growth")
        for (m, n) in enumerate((32, 128, (64, 64, 1)))
            sim, tmax = P.jeans_wave(; n, kJ_over_k=r)
            rate = sqrt(abs(1 - r^2)) * 2pi * sqrt(count(>(1), sim.grid.n))   # omega or gamma
            ts, as = [0.0], [1.0]
            while sim.t < tmax * (1 - 1e-12)
                step!(sim, min(timestep(sim), tmax - sim.t))
                push!(ts, sim.t)
                push!(as, P.jeans_amplitude(sim; kJ_over_k=r)[1] / 1e-4)
            end
            mm, l = P.jeans_amplitude(sim; kJ_over_k=r)
            lbl = n isa Integer ? "1D, $n cells" : "2D oblique, $(n[1])^2"
            @printf("  Jeans kJ/k = %.1f, %s: amplitude %.6e, linear %.6e, relative error %.1e\n",
                    r, lbl, mm, l, abs(mm - l) / abs(l))
            scatter!(pl, rate .* ts[1:max(1, length(ts) ÷ 25):end], as[1:max(1, length(ts) ÷ 25):end];
                     ms=2.5, msw=0, c=m, label=lbl)
        end
        tl = range(0, r < 1 ? pi : 2, length=200)
        plot!(pl, tl, r < 1 ? cos.(tl) : cosh.(tl); c=:black, label="linear theory")
    end
    save(plot(panels...; layout=(1, 2), size=(1000, 380), bottom_margin=5Plots.mm), "gravity_jeans.png")
end

# Quokka's SphericalCollapse to t = 0.05. The physics: the central density against cold
# free fall at 16^3, 32^3 and 64^3, with PCM (the scheme of Quokka's run) and PPM, the
# step scaled with the cell so the Courant number is that of Quokka's run. The check of
# the transliteration, against Quokka's run (test/data/quokka) at 32^3: the line through
# the centre with Honghu's HLLC and with Quokka's, and the difference of the Strang
# kicks from Quokka's ordering at 16^3 for three steps.
function figure_gravity_collapse()
    # cold free fall of a uniform sphere from rest: r = r0 cos^2(b), rho = rho0 / cos^6(b)
    w = sqrt(2 * (4 / 3) * pi * 10)
    # (the nested functions declare their names local: a name the enclosing function also
    # assigns would otherwise be shared with it, and the last run would overwrite `sim`)
    function freefall_beta(t)
        local b = 0.0
        for _ in 1:50
            b -= ((b + sin(b) * cos(b)) / w - t) / ((1 + cos(2b)) / w)
        end
        return b
    end
    central(sim) = (c = sim.grid.n[1] ÷ 2; sum(first(field(sim, :density))[c:c+1, c:c+1, c:c+1]) / 8)
    function freefall_run(n, reconstruction; dt=5e-5 * 32 / n, p=0.1)
        local sim, _ = P.spherical_collapse(; n, reconstruction, integrator=SSPRK2(),
                                      gravity=SelfGravity(G=1.0, reltol=1e-12, abstol=0.0, solver=:multigrid))
        p == 0.1 || set_initial_conditions!(sim) do x, y, z
            (rho=max(1e-5, 10 * (tanh((0.5 - sqrt(x^2 + y^2 + z^2)) / 0.025) + 1) / 2), p=p)
        end
        for _ in 1:round(Int, 0.05 / dt)
            step!(sim, dt)
        end
        return central(sim) / (10 / cos(freefall_beta(sim.t))^6) - 1
    end
    println("  collapse, t = 0.05, central density against cold free fall (relative error, order):")
    ep = [freefall_run(n, PCM()) for n in (16, 32, 64)]
    @printf("    PCM: 16^3 %.2e, 32^3 %.2e, 64^3 %.2e; orders %.2f, %.2f\n", ep...,
            log2(abs(ep[1] / ep[2])), log2(abs(ep[2] / ep[3])))
    # PPM's error at the centre is so small that SSPRK2's time error is a part of it: each
    # grid runs again with the step halved, and the time error, of second order, is removed
    # by Richardson extrapolation, e_x = (4 e(dt/2) - e(dt)) / 3; at 16^3 a quarter step
    # checks that the time error is of second order
    e1 = [freefall_run(n, PPM()) for n in (16, 32, 64)]
    e2 = [freefall_run(n, PPM(); dt=2.5e-5 * 32 / n) for n in (16, 32, 64)]
    ex = @. (4 * e2 - e1) / 3
    @printf("    PPM, step as above: 16^3 %.3e, 32^3 %.3e, 64^3 %.3e\n", e1...)
    @printf("    PPM, step halved:   16^3 %.3e, 32^3 %.3e, 64^3 %.3e\n", e2...)
    @printf("    PPM, time error at the step above, 4/3 (e(dt) - e(dt/2)): %s\n",
            join((@sprintf("%.2e", 4 / 3 * (a - b)) for (a, b) in zip(e1, e2)), ", "))
    @printf("    PPM, spatial error (time error removed): 16^3 %.2e, 32^3 %.2e, 64^3 %.2e; orders %.2f, %.2f\n",
            ex..., log2(abs(ex[1] / ex[2])), log2(abs(ex[2] / ex[3])))
    let e4 = freefall_run(16, PPM(); dt=2.5e-5)
        @printf("    PPM 16^3, steps 1e-4, 5e-5, 2.5e-5: %.4e, %.4e, %.4e; ratio of differences %.2f\n",
                e1[1], e2[1], e4, (e1[1] - e2[1]) / (e2[1] - e4))
    end
    # the velocity jump between cells of the falling core, u = -alpha x, against its sound
    # speed after adiabatic compression from rho = 10, p = 0.1 (or p = 1)
    b = freefall_beta(0.05)
    alpha, rho = w * sin(b) / cos(b)^3, 10 / cos(b)^6
    cs(p0, rho) = sqrt(5 / 3 * p0 * (rho / 10)^(5 / 3) / rho)
    du = [alpha * 1.2 / n / cs(0.1, rho) for n in (16, 32, 64)]
    @printf("    t = 0.05: alpha %.3f, core sound speed %.3f; du/cs %s, and %.2f at 16^3 with p = 1\n",
            alpha, cs(0.1, rho), join((@sprintf("%.2f", d) for d in du), ", "), alpha * 1.2 / 16 / cs(1.0, rho))
    # the rarefaction from the edge moves in no faster than the core's sound speed at t = 0.05
    @printf("    core sound speed %.3f at t = 0, %.3f at t = 0.05; rarefaction travels at most %.4f by t = 0.05 (%.4f with p = 1)\n",
            cs(0.1, 10.0), cs(0.1, rho), 0.05 * cs(0.1, rho), 0.05 * cs(1.0, rho))
    @printf("    initial density at r = 0.4: 1 - rho/rho0 = %.1e\n", 1 - (1 + tanh(0.1 / 0.025)) / 2)
    # what sets the PCM error: the step, and the sound speed of the core (pressure x 10,
    # with the step halved, since the ambient sound speed rises to 408)
    eh, e10 = freefall_run(16, PCM(); dt=5e-5), freefall_run(16, PCM(); dt=5e-5, p=1.0)
    @printf("    PCM 16^3: step halved %.2e, pressure 1 instead of 0.1 %.2e\n", eh, e10)
    # the four PCM errors against du/cs: least-squares slope of log e on log(du/cs)
    let X = log.([du; alpha * 1.2 / 16 / cs(1.0, rho)]), Y = log.([ep; e10])
        @printf("    PCM error against du/cs, fitted exponent %.2f\n",
                sum((X .- sum(X) / 4) .* (Y .- sum(Y) / 4)) / sum((X .- sum(X) / 4) .^ 2))
    end
    ref(dt) = readline_quokka("collapse32_t0.05_dt$(dt).txt")
    function line(dt, riemann, order)
        local sim, _ = P.spherical_collapse(; n=32, reconstruction=PCM(), integrator=SSPRK2(), riemann,
                                      gravity=SelfGravity(G=1.0, reltol=1e-12, abstol=0.0, solver=:multigrid))
        for _ in 1:round(Int, 0.05 / dt)
            order === :quokka ? Honghu._step_quokka_order!(sim, dt) : step!(sim, dt)
        end
        return hcat(first(field(sim, :density))[:, 16, 16], first(field(sim, :vx))[:, 16, 16],
                    first(field(sim, :phi))[:, 16, 16]), sim
    end
    rel(m, q, w=2:31) = [maximum(abs, m[w, c] .- q[w, c+1]) / maximum(abs, q[w, c+1]) for c in 1:3]
    q = ref("5e-5")
    q0 = readline_quokka("collapse32_init.txt")
    s0, _ = P.spherical_collapse(n=32, gravity=SelfGravity(G=1.0, reltol=1e-12, abstol=0.0, solver=:multigrid))
    @printf("  collapse 32^3, initial potential: max relative difference from Quokka %.1e\n",
            maximum(abs, gravitational_potential(s0)[:, 16, 16] .- q0[:, 4]) / maximum(abs, q0[:, 4]))
    hh, sim = line(5e-5, HLLC(), :strang)
    hq, _ = line(5e-5, QuokkaHLLC(), :strang)
    oq, _ = line(5e-5, QuokkaHLLC(), :quokka)
    b = freefall_beta(sim.t)
    @printf("  collapse 32^3, t = 0.05: central density %.6f, cold free fall %.6f\n", central(sim), 10 / cos(b)^6)
    for (lbl, m) in (("Strang, Honghu's HLLC", hh), ("Strang, Quokka's HLLC", hq), ("Quokka's order and HLLC", oq))
        d = rel(m, q)
        @printf("  %-24s max relative difference from Quokka (x cells 2-31): rho %.1e, vx %.1e, phi %.1e\n",
                lbl, d...)
    end
    # the ordering alone: Strang against Quokka at 16^3, t = 0.004, three steps
    ds = map(("1e-4", "5e-5", "2.5e-5")) do t
        dt = parse(Float64, t)
        local sim, _ = P.spherical_collapse(; n=16, reconstruction=PCM(), integrator=SSPRK2(), riemann=QuokkaHLLC(),
                                      gravity=SelfGravity(G=1.0, reltol=1e-12, abstol=0.0, solver=:multigrid))
        for _ in 1:round(Int, 0.004 / dt)
            step!(sim, dt)
        end
        r = readline_quokka("collapse16_t0.004_dt$(t).txt")
        vx = first(field(sim, :vx))[:, 8, 8]
        (t, maximum(abs, vx[2:15] .- r[2:15, 3]) / maximum(abs, r[2:15, 3]))
    end
    println("  Strang vs Quokka at 16^3, t = 0.004, vx: ", join((@sprintf("dt=%s %.2e", t, d) for (t, d) in ds), ", "),
            "; ratios ", join((@sprintf("%.2f", ds[i][2] / ds[i+1][2]) for i in 1:2), ", "))
    x = q[:, 1]
    names = ("density", "x velocity", "potential")
    # free fall of the shells that start inside r0 = 0.4, where the tanh edge leaves the
    # density uniform to 3.4e-4 (printed above): rho = rho0 / cos^6(b), u = -w sin(b) / cos^3(b) x
    xf = range(-0.4, 0.4; length=2) .* cos(b)^2
    ff = (fill(10 / cos(b)^6, 2), -w * sin(b) / cos(b)^3 .* xf)
    panels = map(1:3) do k
        pl = plot(x, q[:, k+1]; lw=1.5, c=:black, label=k == 1 ? "Quokka" : "", xlabel="x", ylabel=names[k],
                  legend=:bottom)
        k <= 2 && plot!(pl, xf, ff[k]; lw=2, ls=:dash, c=:red, label=k == 1 ? "cold free fall" : "")
        scatter!(pl, x, hq[:, k]; ms=2.5, msw=0, c=1, label=k == 1 ? "Honghu, Quokka's HLLC" : "")
        scatter!(pl, x, hh[:, k]; ms=2.5, msw=0, c=2, marker=:diamond, label=k == 1 ? "Honghu's HLLC" : "")
    end
    save(plot(panels...; layout=(1, 3), size=(1200, 340), bottom_margin=6Plots.mm, left_margin=5Plots.mm,
              plot_title="spherical collapse, 32^3, t = 0.05", plot_titlevspan=0.1),
         "gravity_collapse.png")
end

# What `reltol` buys: the solver's share of the error, the L1 norm of the difference
# between the answer and a solve to 1e-10 (1e-9 in 1D), near round-off, as a percentage
# of the truncation error,
# the converged answer's error against the exact one. The isolated uniform sphere
# (James's method, cold) under two stopping rules, the source-relative one Honghu uses
# and AMReX's reltol max(|rhs|, r0), emulated by giving each solve that target as
# abstol; and the 1D Jeans wave (kJ/k = 1/2, half a period, warm) under Honghu's.
function table_gravity_reltol(tols=(1e-4, 1e-5, 1e-6))
    R = 0.3
    function frac(x, y, z, h; ns=16)
        r = sqrt((x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2)
        r < R - 0.87h && return 1.0
        r > R + 0.87h && return 0.0
        c = 0
        for a in 1:ns, b in 1:ns, q in 1:ns
            c += (x + ((a - 0.5) / ns - 0.5) * h - 0.5)^2 + (y + ((b - 0.5) / ns - 0.5) * h - 0.5)^2 +
                 (z + ((q - 0.5) / ns - 0.5) * h - 0.5)^2 < R^2
        end
        return c / ns^3
    end
    # one Dirichlet solve to `tol` by the rule: AMReX's target from a zero-cycle call's r0
    function rsolve!(mg, tol, amrex)
        amrex || return Honghu.poisson_solve!(mg; reltol=tol).cycles
        r0 = Honghu.poisson_solve!(mg; reltol=0.0, abstol=floatmax(Float64)).res0
        f = maximum(abs, view(mg.rhs, Honghu.interior_ranges(mg)...))
        return Honghu.poisson_solve!(mg; reltol=0.0, abstol=tol * max(f, r0)).cycles
    end
    function james!(ob, tol, amrex)
        c = rsolve!(ob.inner, tol, amrex)
        nb = Honghu._compute_moments!(ob)
        Honghu._compute_node_potential!(ob, nb)
        Honghu._interpolate_potential!(ob)
        Honghu._mg_launch!(Honghu._backend(ob), true, Honghu.interior_ranges(ob.inner),
                           Honghu._shifted_in_cell!, ob.outer.rhs, ob.inner.rhs, ob.ngrow)
        c += rsolve!(ob.outer, tol, amrex)
        Honghu._mg_launch!(Honghu._backend(ob), true, map(r -> 1:r, size(ob.phi)),
                           Honghu._shifted_out_cell!, ob.phi, ob.outer.phi, ob.ngrow)
        return c
    end
    println("  isolated uniform sphere, cold: solver share of the L1 error of |g|, % of truncation (V-cycles)")
    for n in (32, 64, 128)
        h = 1 / n
        function mk()
            ob = Honghu.OpenBoundaryPoisson((n, n, n), (h, h, h))
            rhs = Honghu.poisson_rhs(ob)
            Threads.@threads for k in 1:n
                for j in 1:n, i in 1:n
                    rhs[i+1, j+1, k+1] = frac((i - 0.5)h, (j - 0.5)h, (k - 0.5)h, h)
                end
            end
            ob
        end
        coord(i, j, k) = sqrt(((i - 0.5)h - 0.5)^2 + ((j - 0.5)h - 0.5)^2 + ((k - 0.5)h - 0.5)^2)
        pex(r) = r < R ? r^2 / 6 - R^2 / 2 : -R^3 / (3r)
        gex(r) = r < R ? r / 3 : R^3 / (3r^2)
        ref = mk(); james!(ref, 1e-10, false)
        _, gref = _gravity_errors(ref, (n, n, n), (h, h, h), coord, pex, gex)
        # g of an answer by central differences, interior cells
        gvec(p) = [((p[i+1, j, k] - p[i-1, j, k]) / 2h, (p[i, j+1, k] - p[i, j-1, k]) / 2h,
                    (p[i, j, k+1] - p[i, j, k-1]) / 2h) for i in 2:n+1, j in 2:n+1, k in 2:n+1]
        Gref = gvec(ref.phi)
        for amrex in (true, false)
            row = map(tols) do tol
                ob = mk(); c = james!(ob, tol, amrex)
                d = sum(splat(hypot), map((a, b) -> a .- b, gvec(ob.phi), Gref)) / n^3
                @sprintf("%.1f%% (%d)", 100 * d / gref, c)
            end
            @printf("    %3d^3 %-16s %s\n", n, amrex ? "AMReX's rule" : "source-relative", join(row, "   "))
        end
    end
    println("  Jeans wave 1D, warm: solver share of the amplitude error, % of truncation (V-cycles per solve)")
    G = (0.5 * 2pi)^2 / (4pi)
    for n in (32, 128)
        function run(tol)
            sim, tmax = P.jeans_wave(; n, kJ_over_k=0.5, gravity=SelfGravity(; G, reltol=tol, abstol=0.0, solver=:multigrid))
            while sim.t < tmax * (1 - 1e-12)
                step!(sim, min(timestep(sim), tmax - sim.t))
            end
            m, l = P.jeans_amplitude(sim; kJ_over_k=0.5)
            return m, l, sim.diag.gravity_cycles / sim.diag.gravity_solves
        end
        # not tighter: the mode passes through zero, where a relative 1e-9 is below round-off
        mref, l, _ = run(1e-8)
        row = map(tols) do tol
            m, _, cps = run(tol)
            @sprintf("%.1f%% (%.1f)", 100abs(m - mref) / abs(mref - l), cps)
        end
        @printf("    n = %3d %s\n", n, join(row, "   "))
    end
end

# The error of the potentials that `:auto` keeps, against a run that solves for every
# density (`:fft`), as a share of the truncation error, the difference of that run from one
# with cells half as wide: the collapse, isolated, and a self-gravitating sheet in a box
# periodic along x only, whose y faces have phi = 0.
function table_gravity_auto(tols=(1e-5, 1e-4, 1e-3))
    function collapse(n, gravity)
        sim, tmax = P.spherical_collapse(; n, gravity)
        return sim, 0.05tmax          # the start, where the density changes least and most potentials are kept
    end
    function sheet(n, gravity)
        sim = Simulation(; n=(n, n, 1), xlo=(0, -1, 0), xhi=(2, 1, 1), eos=IdealGas(gamma=5 / 3), reconstruction=PLM(),
                         boundaries=Boundaries((Periodic(), Periodic()), (Outflow(), Outflow()), (Periodic(), Periodic())), gravity)
        H = 0.2
        set_initial_conditions!(sim) do x, y, z
            (rho=(1 + 0.1cospi(x)) * sech(y / H)^2 + 0.01, p=2pi * H^2 * (sech(y / H)^2 + 0.01))
        end
        return sim, 0.3
    end
    function final(mk, n, gravity)
        sim, tmax = mk(n, gravity)
        while sim.t < tmax * (1 - 1e-12)
            step!(sim, min(timestep(sim), tmax - sim.t))
        end
        g = sim.grid
        return sim.U[1:4, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]], 1 - (sim.diag.gravity_solves - 1) / sim.step   # the first solve is before the first step
    end
    # the mean over blocks of `r` cells
    function coarsen(A, r)
        B = zeros(4, (size(A)[2:4] .÷ r)...)
        for K in CartesianIndices(size(A)[2:4])
            B[:, ((Tuple(K) .- 1) .÷ r .+ 1)...] .+= A[:, K]
        end
        return B ./ prod(r)
    end
    l1(A, B, v) = sum(abs, A[v, :, :, :] .- B[v, :, :, :])
    println("  :auto: L1 share of the truncation error in rho and in momentum, %, and the steps that keep the potential, %")
    for (name, mk, n, r) in (("collapse", collapse, 32, (2, 2, 2)), ("collapse", collapse, 64, (2, 2, 2)),
                             ("sheet", sheet, 64, (2, 2, 1)))
        every, _ = final(mk, n, SelfGravity(G=1.0, solver=:fft))
        fine = coarsen(first(final(mk, 2n, SelfGravity(G=1.0, solver=:fft))), r)
        for tol in tols
            U, kept = final(mk, n, SelfGravity(G=1.0, reltol=tol))
            @printf("    %-8s n = %2d reltol %.0e: %.1e %.1e  %.0f\n", name, n, tol,
                    (100l1(U, every, v) / l1(every, fine, v) for v in (1, 2:4))..., 100kept)
        end
    end
end

# Warm and cold starts on the same sequence of densities: V-cycles and wall time per
# solve, on the Jeans wave (periodic) and the collapse (isolated), 64^3.
function table_gravity_warm_start(nsteps=40)
    function measure(mk)
        sim = mk(true)
        states = [copy(sim.U)]
        for _ in 1:nsteps
            step!(sim)
            push!(states, copy(sim.U))
        end
        map((true, false)) do warm
            s = mk(warm)
            Honghu.update_potential!(s)
            cyc, t = 0, 0.0
            for U in states[2:end]
                copyto!(s.U, U)
                c0 = s.diag.gravity_cycles
                t += @elapsed Honghu.update_potential!(s)
                cyc += s.diag.gravity_cycles - c0
            end
            (cyc / nsteps, 1e9 * t / nsteps / 64^3)
        end
    end
    G = (2 * 2pi * sqrt(3))^2 / (4pi)
    for (lbl, mk) in (("Jeans wave 64^3, periodic", w -> first(P.jeans_wave(n=(64, 64, 64), kJ_over_k=2.0, cfl=0.4, gravity=SelfGravity(; G, warm_start=w, solver=:multigrid)))),
                      ("collapse 64^3, isolated", w -> first(P.spherical_collapse(n=64, gravity=SelfGravity(G=1.0, warm_start=w, solver=:multigrid)))))
        (wc, wt), (cc, ct) = measure(mk)
        @printf("  %-26s warm %.1f cycles %.0f ns, cold %.1f cycles %.0f ns per cell and solve (%d threads)\n",
                lbl, wc, wt, cc, ct, Threads.nthreads())
    end
end

# The solvers of `SelfGravity(solver = ...)` against each other. The isolated uniform sphere:
# the errors of James's method, of the FFT with the lattice's Green's function (Honghu's)
# and of the FFT with the continuum's at cell separations (Hockney & Eastwood 1988, the
# cell average at zero), and what each leaves of L phi = f. Then what gravity adds to a step
# of the three problems of `test/amdgpu/gravity_gpu.jl`, here on the CPU at 64^3.
function table_gravity_solvers(nsteps=20)
    R = 0.3
    function frac(x, y, z, h; ns=16)
        r = sqrt((x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2)
        r < R - 0.87h && return 1.0
        r > R + 0.87h && return 0.0
        pts = [((a - 0.5) / ns - 0.5) * h - 0.5 for a in 1:ns]
        return count(p -> (x + p[1])^2 + (y + p[2])^2 + (z + p[3])^2 < R^2, Iterators.product(pts, pts, pts)) / ns^3
    end
    # -1/(4 pi r) at the separations of the lattice's table, for a source of one cell
    continuum(n, h) = [(r = h * sqrt(i^2 + j^2 + k^2); -h^3 / (4pi) * (r == 0 ? 2.3800774 / h : 1 / r))
                       for i in 0:n, j in 0:n, k in 0:n]
    println("  isolated uniform sphere: L1 errors of phi and |g|, max |L phi - f|")
    for n in (32, 64, 128)
        h = 1 / n
        f = zeros(n, n, n)
        Threads.@threads for k in 1:n
            for j in 1:n, i in 1:n
                f[i, j, k] = frac((i - 0.5)h, (j - 0.5)h, (k - 0.5)h, h)
            end
        end
        for (lbl, mk) in (("James, multigrid", () -> Honghu.OpenBoundaryPoisson((n, n, n), (h, h, h))),
                          ("FFT, lattice", () -> Honghu.FFTPoisson((n, n, n), (h, h, h); periodic=(false, false, false))),
                          ("FFT, continuum", () -> begin
                              fp = Honghu.FFTPoisson((n, n, n), (h, h, h); periodic=(false, false, false))
                              fp.work = Honghu._fft_work(fp, continuum(n, h))
                              fp
                          end))
            s = mk()
            r = Honghu.interior_ranges(s)
            Honghu.poisson_rhs(s)[r...] .= f
            Honghu.poisson_solve!(s; reltol=1e-5)
            ep, eg = _gravity_errors(s, (n, n, n), (h, h, h),
                                     (i, j, k) -> h * sqrt((i - 0.5 - n / 2)^2 + (j - 0.5 - n / 2)^2 + (k - 0.5 - n / 2)^2),
                                     r -> r < R ? r^2 / 6 - R^2 / 2 : -R^3 / (3r), r -> r < R ? r / 3 : R^3 / (3r^2))
            res = maximum(I -> abs(Honghu._laplacian(s.phi, Tuple(I)..., (n^2.0, n^2.0, n^2.0), Val((true, true, true))) -
                                   f[(Tuple(I) .- 1)...]), CartesianIndices(r))
            @printf("    %3d^3 %-17s phi %.3e  g %.3e  residual %.1e\n", n, lbl, ep, eg, res)
        end
    end
    println("  the lattice's Green's function: largest relative error, against half the step")
    for (n, dx) in (((256, 2, 2), (1.0, 1.0, 1.0)), ((2048, 2, 2), (1.0, 1.0, 1.0)), ((256, 256, 1), (1.0, 1.0, 1.0)),
                    ((256, 2, 2), (1.0, 1.0, 0.01)), ((64, 64, 64), (1.0, 1.0, 0.01)), ((256, 256, 1), (1.0, 0.01, 1.0)))
        G, ref = Honghu._lattice_green(n, dx), Honghu._lattice_green(n, dx; h=0.0075)
        # relative to the largest near the source in 2D, where G ~ ln r passes through zero
        scale = n[3] == 1 ? max.(abs.(ref), abs(ref[1])) : abs.(ref)
        println("    ", n, " cells of ", dx, ": ", @sprintf("%.1e", maximum(abs.(G .- ref) ./ scale)))
    end
    println("  James's method against the FFT, a smooth clump, reltol 1e-12: largest difference over the largest phi")
    for n in ((64, 1, 1), (32, 32, 1), (64, 64, 1), (16, 16, 16), (32, 32, 32), (64, 64, 64))
        dx = ntuple(d -> n[d] > 1 ? 1 / n[d] : 1.0, 3)
        ob = Honghu.OpenBoundaryPoisson(n, dx)
        fp = Honghu.FFTPoisson(n, dx; periodic=(false, false, false))
        r = Honghu.interior_ranges(fp)
        x(d, i) = n[d] > 1 ? (i - 0.5) * dx[d] - (0.42, 0.5, 0.55)[d] : 0.0
        for s in (ob, fp)
            Honghu.poisson_rhs(s)[r...] .= [exp(-(x(1, i)^2 + x(2, j)^2 + x(3, k)^2) / 0.1^2) for i in 1:n[1], j in 1:n[2], k in 1:n[3]]
            Honghu.poisson_solve!(s; reltol=1e-12)
        end
        println("    ", n, ": ", @sprintf("%.1e", maximum(abs, ob.phi .- fp.phi) / maximum(abs, fp.phi)))
    end
    println("  wall ns per cell update, 64^3, $(Threads.nthreads()) threads")
    grav(G, s) = s === nothing ? nothing : SelfGravity(; G, solver=s)
    for (lbl, mk) in (("Jeans wave, periodic", s -> P.jeans_wave(n=(64, 64, 64), kJ_over_k=0.5, amplitude=1e-2, gravity=grav(3pi / 4, s))[1]),
                      ("spherical collapse, isolated", s -> P.spherical_collapse(n=64, gravity=grav(1.0, s))[1]),
                      ("Sedov blast, isolated", s -> P.sedov_blast(n=64, reconstruction=PLM(), gravity=grav(1.0, s))[1]))
        t = map((nothing, :multigrid, :fft, :auto)) do s
            sim = mk(s)
            step!(sim); step!(sim)
            solves = sim.diag.gravity_solves
            dt = @elapsed for _ in 1:nsteps
                step!(sim)
            end
            (1e9dt / nsteps / 64^3, (sim.diag.gravity_solves - solves) / nsteps)
        end
        @printf("    %-29s step without gravity %.0f; multigrid adds %.0f, FFT %.0f, auto %.0f (auto: %.2f solves per step)\n",
                lbl, t[1][1], (t[q][1] - t[1][1] for q in 2:4)..., t[4][2])
    end
end

# --- Hydrostatic equilibrium: the isothermal atmosphere and the Bonnor-Ebert sphere ---

# The isothermal atmosphere over three sound-crossing times: the largest mean Mach number
# of the spurious flow over the run and the L1 density error at the end against resolution,
# in 1D (PLM and SSPRK2, the problem's default; PPM with SSPRK3; PPM with SSPRK2,
# Simulation's default) and along the diagonal of a 2D box; and the mean Mach number
# against time at n = 128.
function figure_hydrostatic_atmosphere()
    runs = (("1D, PLM, SSPRK2", (32, 64, 128, 256), n -> n, ()),
            ("1D, PPM, SSPRK3", (32, 64, 128, 256), n -> n, (integrator=SSPRK3(),)),
            ("1D, PPM, SSPRK2", (32, 64, 128, 256), n -> n, (reconstruction=PPM(),)),
            ("2D oblique, PLM, SSPRK2", (32, 64, 128), n -> (n, n, 1), ()))
    pl = plot(xscale=:log10, yscale=:log10, xlabel="cells along a side", ylabel="error",
              xticks=([32, 64, 128, 256], ["32", "64", "128", "256"]),
              title="largest mean Mach number (solid), density L1 at the end (dashed)",
              legend=:bottomleft)
    for (m, (lbl, ns, nn, kw)) in enumerate(runs)
        es = map(ns) do n
            sim, tmax = P.isothermal_atmosphere(; n=nn(n), kw...)
            peak = peakmax = 0.0
            for c in 1:30
                run!(sim; tmax=c * tmax / 30, verbose=false)
                e = P.atmosphere_errors(sim)
                peak, peakmax = max(peak, e.mean_mach), max(peakmax, e.mach)
            end
            e = P.atmosphere_errors(sim)
            @printf("  atmosphere %-24s n = %4d: largest mean Mach %.2e, largest Mach %.2e, density L1 %.2e, repairs %d\n",
                    lbl, n, peak, peakmax, e.density, nrepaired(sim))
            (mach=peak, density=e.density)
        end
        for q in (:mach, :density)
            v = [e[q] for e in es]
            @printf("    %-8s orders %s\n", q, join((@sprintf("%.2f", log2(v[i] / v[i+1])) for i in 1:length(v)-1), " "))
        end
        plot!(pl, collect(ns), [e.mach for e in es]; marker=:o, c=m, label=lbl)
        plot!(pl, collect(ns), [e.density for e in es]; marker=:square, ls=:dash, c=m, label="")
    end
    plot!(pl, [32, 256], 1e-3 .* ([32, 256] ./ 32) .^ -2; c=:gray, ls=:dot, label="second order")
    pt = plot(yscale=:log10, xlabel="t / sound-crossing time", ylabel="mean Mach number",
              title="1D, 128 cells", legend=:bottomright)
    for (m, (lbl, kw)) in enumerate((("PLM, SSPRK2", ()), ("PPM, SSPRK3", (integrator=SSPRK3(),)),
                                     ("PPM, SSPRK2", (reconstruction=PPM(),))))
        sim, tmax = P.isothermal_atmosphere(; n=128, kw...)
        ts, ms = Float64[], Float64[]
        for c in 1:60
            run!(sim; tmax=c * tmax / 60, verbose=false)
            push!(ts, 3sim.t / tmax)
            push!(ms, P.atmosphere_errors(sim).mean_mach)
        end
        plot!(pt, ts, ms; c=m, label=lbl)
    end
    save(plot(pl, pt; layout=(1, 2), size=(1100, 420), bottom_margin=5Plots.mm, left_margin=3Plots.mm),
         "hydrostatic_atmosphere.png")
end

# The Bonnor-Ebert sphere (xi_max = 5, a medium 10 times hotter) over two sound-crossing
# times at 16^3, 32^3 and 64^3: the spherically averaged density at the end against the
# Lane-Emden profile, and the central density and the radius against time.
function figure_hydrostatic_bonnor_ebert()
    a = 1 / sqrt(4pi)
    R = 5a
    pr = plot(xlabel="r / R", ylabel="density", yscale=:log10, title="t = 2 R / c_s, spherical average",
              legend=:bottomleft)
    pc = plot(xlabel="t / (R / c_s)", ylabel="relative change", title="central density (solid), radius (dashed)",
              legend=:bottomleft)
    tab = P._bonnor_ebert_table(5.0, 10.0, 12.0)
    rr = range(0, 1.25sqrt(3), length=400)
    plot!(pr, rr, [P._be_density_at(r * 5, 5.0, tab, 10.0) for r in rr]; c=:black, label="Lane-Emden")
    for (m, n) in enumerate((16, 32, 64))
        sim, tmax = P.bonnor_ebert(; n)
        m0 = P.bonnor_ebert_measures(sim)
        ts, drho, drad = [0.0], [0.0], [0.0]
        for c in 1:16
            run!(sim; tmax=c * tmax / 16, verbose=false)
            mm = P.bonnor_ebert_measures(sim)
            push!(ts, sim.t / R)
            push!(drho, mm.rho_c / m0.rho_c - 1)
            push!(drad, mm.radius / m0.radius - 1)
        end
        mm = P.bonnor_ebert_measures(sim)
        @printf("  Bonnor-Ebert %2d^3, t = %.2f R/c_s: central density %+.2e, radius %+.2e, max Mach %.2e, mean Mach %.2e, %d steps, repairs %d\n",
                n, sim.t / R, drho[end], drad[end], mm.mach, mm.mean_mach, sim.step, nrepaired(sim))
        plot!(pc, ts, drho; c=m, label="$(n)^3")
        plot!(pc, ts, drad; c=m, ls=:dash, label="")
        g = sim.grid
        rho, _ = field(sim, :density)
        nb = 2n
        s, k = zeros(nb), zeros(nb)
        for kk in 1:n, j in 1:n, i in 1:n
            x = Honghu.cellcenter(g, i + g.ng[1], j + g.ng[2], kk + g.ng[3])
            b = floor(Int, sqrt(sum(abs2, x)) / (1.25sqrt(3) * R) * nb) + 1
            b <= nb && (s[b] += rho[i, j, kk]; k[b] += 1)
        end
        ok = k .> 0
        rb = ((1:nb) .- 0.5) ./ nb .* 1.25sqrt(3)
        scatter!(pr, rb[ok], s[ok] ./ k[ok]; ms=2.5, msw=0, c=m, label="$(n)^3")
    end
    hline!(pc, [0.0]; c=:gray, ls=:dot, label="")
    save(plot(pr, pc; layout=(1, 2), size=(1100, 420), bottom_margin=5Plots.mm, left_margin=3Plots.mm),
         "hydrostatic_bonnor_ebert.png")
end

# --- Particles: the mesh force, the binary orbit, oscillation through a uniform body ---

# The acceleration of a massless particle at `sepc` cells from a unit mass, along
# `dir` ((1,0,0) an axis, (1,1,0) a face diagonal), against Newton's G m / d^2, in a
# 3D isolated box of 32^3. The pair is centred on a cell corner.
function _particle_force_error(sepc, dir; n=32)
    pt = Gravitating(name=:p)
    sim = Simulation(n=(n, n, n), xlo=(-1.0, -1.0, -1.0), xhi=(1.0, 1.0, 1.0), hydro=false,
                     gravity=SelfGravity(G=1.0, reltol=1e-10, abstol=0.0, solver=:multigrid),
                     boundaries=Boundaries(Outflow()), particles=(pt,))
    set_initial_conditions!((x, y, z) -> (rho=0.0, p=1.0), sim)
    d = sepc * 2 / n
    u = dir ./ sqrt(sum(abs2, dir))
    add_particles!(sim, :p; x=[-d / 2, d / 2] .* u[1], y=[-d / 2, d / 2] .* u[2],
                   z=[-d / 2, d / 2] .* u[3], mass=[1.0, 0.0])
    Honghu.apply_gravity!(sim, 1.0)
    s = sim.particles.p
    a = -(s.vx[2] * u[1] + s.vy[2] * u[2] + s.vz[2] * u[3])
    return a * d^2 - 1
end

# Run a binary_orbit for `orbits` periods; the phase error per orbit and the largest
# relative changes of energy, angular momentum and separation.
function _binary_errors(; n, dims, separation, orbits)
    sim, tmax = P.binary_orbit(; n, dims, separation, orbits)
    s0 = P.binary_state(sim)
    prev, turns, dE, dL, dr = s0.angle, 0.0, 0.0, 0.0, 0.0
    while sim.t < tmax
        step!(sim, min(timestep(sim), tmax - sim.t))
        s = P.binary_state(sim)
        turns += rem2pi(s.angle - prev, RoundNearest)
        prev = s.angle
        dE = max(dE, abs(s.energy / s0.energy - 1))
        dL = max(dL, abs(s.angular_momentum / s0.angular_momentum - 1))
        dr = max(dr, abs(s.separation / s0.separation - 1))
    end
    return (phase=(turns / (2pi * orbits) - 1), dE=dE, dL=dL, dr=dr, steps=sim.step / orbits)
end

function figure_particles_binary(; seps=(4, 8, 16), orbits=10)
    pf = plot(xscale=:log2, yscale=:log10, xlabel="separation / dx", ylabel="|a / a_Newton - 1|",
              title="mesh force between two particles, 3D", legend=:bottomleft,
              xticks=([2, 4, 8, 16], ["2", "4", "8", "16"]))
    sf = [2, 4, 8, 16]
    for (lbl, dir) in (("along an axis", (1.0, 0.0, 0.0)), ("along a face diagonal", (1.0, 1.0, 0.0)))
        e = [_particle_force_error(sc, dir) for sc in sf]
        for (sc, ei) in zip(sf, e)
            @printf("  force at %2d cells %s: a/a_N - 1 = %+.3e\n", sc, lbl, ei)
        end
        plot!(pf, sf, abs.(e); marker=:circle, label=lbl)
    end
    plot!(pf, sf, 2 .* (1 ./ sf) .^ 2; ls=:dash, c=:black, label="2 (dx/d)^2")
    po = plot(xscale=:log2, yscale=:log10, xlabel="separation / dx", ylabel="error",
              title="circular binary, $orbits orbits", legend=:topright,
              xticks=(collect(seps), string.(seps)))
    for (dims, ls) in ((3, :solid), (2, :dash))
        r = [_binary_errors(; n=32, dims, separation=sc, orbits) for sc in seps]
        for (sc, ri) in zip(seps, r)
            @printf("  binary %dD, %2d cells, %4.0f steps per orbit: phase per orbit %+.3e, max|dE/E| %.2e, max|dL/L| %.2e, max|dr/r| %.2e\n",
                    dims, sc, ri.steps, ri.phase, ri.dE, ri.dL, ri.dr)
        end
        plot!(po, collect(seps), abs.(getfield.(r, :phase)); ls, marker=:circle, c=1, label="$(dims)D phase per orbit")
        plot!(po, collect(seps), getfield.(r, :dE); ls, marker=:square, c=2, label="$(dims)D max |dE/E|")
        plot!(po, collect(seps), getfield.(r, :dL); ls, marker=:diamond, c=3, label="$(dims)D max |dL/L|")
    end
    save(plot(pf, po; layout=(1, 2), size=(1000, 400), bottom_margin=5Plots.mm, left_margin=3Plots.mm),
         "particles_binary.png")
end

# The 3D binary over three orbits with the Poisson solve started from the previous
# potential (warm) and from zero (cold, the default with particles), at reltol 1e-5:
# the change of energy and separation, and the V-cycles per solve.
function table_particles_warm_start(; orbits=3)
    for sep in (8, 16), warm in (true, false)
        sim, tmax = P.binary_orbit(; n=32, dims=3, separation=sep, orbits,
                                   gravity=SelfGravity(G=1.0, warm_start=warm, solver=:multigrid))
        s0 = P.binary_state(sim)
        while sim.t < tmax
            step!(sim, min(timestep(sim), tmax - sim.t))
        end
        s = P.binary_state(sim)
        @printf("  binary 3D, %2d cells, %s: after %d orbits E/E0 - 1 = %+.2e, r/r0 - 1 = %+.2e, %.1f V-cycles per solve\n",
                sep, warm ? "warm" : "cold", orbits, s.energy / s0.energy - 1,
                s.separation / s0.separation - 1, sim.diag.gravity_cycles / sim.diag.gravity_solves)
    end
end

# A massless particle through a uniform slab (1D), cylinder (2D) and sphere (3D), with
# a fixed step of P/200 for three periods: the trajectory and the period error.
function figure_particles_oscillation()
    tight = SelfGravity(G=1.0, reltol=1e-12, abstol=0.0, solver=:multigrid)
    function run(dims, n; nstep=200, nper=3)
        sim, Pd = P.oscillation_in_sphere(; n, dims, gravity=tight)
        dt = Pd / nstep
        ts, xs = [0.0], [0.0]
        for _ in 1:nper*nstep
            step!(sim, dt)
            push!(ts, sim.t)
            push!(xs, sim.particles.gravitating.x[1])
        end
        c = Float64[]
        for i in 2:length(xs)
            xs[i-1] < 0 <= xs[i] && push!(c, ts[i-1] + dt * (-xs[i-1]) / (xs[i] - xs[i-1]))
        end
        return ts ./ Pd, xs, (c[end] - c[1]) / (length(c) - 1) / Pd - 1
    end
    pt = plot(xlabel="t / P", ylabel="x / amplitude", title="trajectory", legend=:bottomleft)
    tl = range(0, 3, length=400)
    plot!(pt, tl, sin.(2pi .* tl); c=:black, lw=2, label="sin(2 pi t / P)")
    pe = plot(xscale=:log2, yscale=:log10, xlabel="n", ylabel="|P_measured / P - 1|",
              title="period error, step P/200", legend=:topright,
              xticks=([16, 32, 64, 128], ["16", "32", "64", "128"]))
    for (m, (dims, ns)) in enumerate(((1, (32, 64, 128)), (2, (32, 64, 128)), (3, (16, 32, 64))))
        errs = Float64[]
        for n in ns
            t, x, e = run(dims, n)
            push!(errs, e)
            @printf("  oscillation %dD, n = %3d: period error %+.3e\n", dims, n, e)
            n == ns[2] && scatter!(pt, t[m:12:end], x[m:12:end] ./ 0.25; ms=3, msw=0, c=m,
                                   shape=(:circle, :diamond, :utriangle)[m],
                                   label="$(dims)D, n = $n")
        end
        plot!(pe, collect(ns), abs.(errs); marker=:circle, c=m, label="$(dims)D")
    end
    w = 2pi / 200
    hline!(pe, [w^2 / 24]; ls=:dash, c=:black, label="leapfrog, (omega dt)^2 / 24")
    save(plot(pt, pe; layout=(1, 2), size=(1000, 400), bottom_margin=5Plots.mm, left_margin=3Plots.mm),
         "particles_oscillation.png")
end

# Quokka's three sink tests. Left: the density along x through the sinks of
# `sink_overlap` after its step, at rest and boosted, against the four-sink profile.
# Right: the rate of `sink_bondi_hoyle` over the exact one, per step. The numbers of the
# tables: mass of gas plus sinks, the L1 error of the line, the accreted angular
# momentum in the two frames, and what `sink_formation` forms.
function figure_particles_sinks()
    # summed in BigFloat, as test_sinks.jl does: a floating-point sum rounds at the level
    # of the change it would measure
    total_mass(sim) = (g = sim.grid;
                       Float64(sum(big, @view sim.U[1, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]]) * prod(g.dx) +
                               sum(big, sim.particles.sink.mass; init=big(0.0))))
    pl = plot(xlabel="x / dx", ylabel="rho / rho_0", title="four sinks, one step (uniform kernel)", ylims=(0.895, 1.005), legend=:bottomleft)
    Ls = Dict{Float64,Vector{NTuple{3,Float64}}}()
    for (m, boost) in enumerate((0.0, 1e7))
        # the operator alone on the uniform state, against the exact answer, then a step
        sim, dt = P.sink_overlap(; boost)
        Honghu.sink_step!(sim, dt)
        alone = sim
        sim, dt = P.sink_overlap(; boost)
        m0 = total_mass(sim)
        step!(sim, dt)
        g = sim.grid
        dx = g.dx[1]
        mu, B0, mp = P._Q_MP, 3.715708546e-8, P._Q_MP
        Mdot = P.bondi_hoyle_rate(; M=1.988409871e34, rho=mp, cs=sqrt(P._Q_KB * 10.0 / mu),
                                  beta=mp / mu * P._Q_KB * 10.0 / (B0^2 / 2))
        drho = Mdot * dt / (7dx)^3
        xs = [g.xlo[1] + (ii - 0.5) * dx for ii in 1:g.n[1]]
        ex = [abs(x) <= 1.5001dx ? mp - 4drho : abs(x) <= 5.0001dx ? mp - 2drho : mp for x in xs]
        line = [sim.U[1, ii+g.ng[1], g.lo[2]+16, g.lo[3]+16] for ii in 1:g.n[1]]
        l1 = sum(abs.(line .- ex)) / sum(ex)
        aline = [alone.U[1, ii+g.ng[1], g.lo[2]+16, g.lo[3]+16] for ii in 1:g.n[1]]
        @printf("  sink_overlap alone, boost %.0e: max |rho - exact| / rho0 %.1e, max |Mdot / exact - 1| %.1e\n",
                boost, maximum(abs.(aline .- ex)) / mp, maximum(abs.(alone.particles.sink.mdot ./ Mdot .- 1)))
        m == 1 && plot!(pl, xs ./ dx, ex ./ mp; c=:black, lw=2, seriestype=:stepmid,
                        label="exact")
        scatter!(pl, xs ./ dx, line ./ mp; c=m, ms=(6, 3)[m], msw=0, shape=(:circle, :diamond)[m],
                 label=boost == 0 ? "at rest" : "boosted")
        ps = sim.particles.sink
        Ls[boost] = [(ps.Lx[p], ps.Ly[p], ps.Lz[p]) for p in 1:4]
        @printf("  sink_overlap, boost %.0e: drho/rho0 = %.4e, L1 error of the line %.2e, mass of gas plus sinks %+.2e, mdot / exact %.6f\n",
                boost, drho / mp, l1, total_mass(sim) / m0 - 1, ps.mdot[1] / Mdot)
    end
    dL = maximum(sqrt(sum(abs2, Ls[1e7][p] .- Ls[0.0][p])) / sqrt(sum(abs2, Ls[0.0][p])) for p in 1:4)
    @printf("  sink_overlap: largest relative change of the accreted L under the boost %.2e\n", dL)

    pr = plot(xlabel="step", ylabel="Mdot / Mdot_BHL - 1", title="a moving sink, Gaussian kernel",
              legend=:topleft)
    sim, exact = P.sink_bondi_hoyle()
    Honghu.sink_step!(sim, timestep(sim))
    @printf("  sink_bondi_hoyle alone: |Mdot / exact - 1| %.1e\n", abs(sim.particles.sink.mdot[1] / exact - 1))
    for (m, n) in enumerate((32, 64))
        sim, exact = P.sink_bondi_hoyle(; n)
        ps = sim.particles.sink
        r = Float64[]
        for _ in 1:8
            step!(sim)
            push!(r, ps.mdot[1] / exact - 1)
        end
        plot!(pr, 1:8, r; marker=:circle, c=m, label="n = $n")
        @printf("  sink_bondi_hoyle, n = %d: Mdot / exact - 1 over 8 steps: first %+.2e, last %+.2e\n",
                n, r[1], r[end])
    end

    # the operator alone against the mass above the Jeans density of the cell [0, dx)^3
    sim, dt = P.sink_formation()
    g = sim.grid
    dx = g.dx[1]
    ic = (g.lo[1] + 16, g.lo[2] + 16, g.lo[3] + 16)
    rho = sim.U[1, ic...]
    cs2 = P._Q_KB * 10.0 / P._Q_MP
    rhoJ = pi * cs2 * (1 + 0.74 / (rho * cs2 / (1e-7^2 / 2))) / (16 * P._Q_G * dx^2)
    Honghu.sink_step!(sim, dt)
    @printf("  sink_formation alone: %d sink(s), mass / ((rho - rho_J) dx^3) - 1 = %.1e, cell / rho_J - 1 = %.1e, rho / rho_J = %.3f\n",
            length(sim.particles.sink), sim.particles.sink.mass[1] / ((rho - rhoJ) * dx^3) - 1,
            sim.U[1, ic...] / rhoJ - 1, rho / rhoJ)
    sim, dt = P.sink_formation()
    m0 = total_mass(sim)
    step!(sim, dt)
    ps = sim.particles.sink
    @printf("  sink_formation: %d sink(s) after the first step, at (%.3f, %.3f, %.3f) dx, mass %.4e g; mass of gas plus sinks %+.2e\n",
            length(ps), ps.x[1] / dx, ps.y[1] / dx, ps.z[1] / dx, ps.mass[1], total_mass(sim) / m0 - 1)
    for _ in 1:20
        step!(sim)
    end
    @printf("  sink_formation: after 20 more steps (t = %.3e s) %d sink(s), mass %.4e g, mass of gas plus sinks %+.2e\n",
            sim.t, length(ps), ps.mass[1], total_mass(sim) / m0 - 1)
    save(plot(pl, pr; layout=(1, 2), size=(1000, 400), bottom_margin=5Plots.mm, left_margin=3Plots.mm),
         "particles_sinks.png")
end

# Names on the command line select figures; none selects all of them.
# --- Supernova remnants: the terminal momentum against the ambient density --------------
# He et al. (2026), Sec. 4.4: one supernova in uniform gas with cooling, 4 pc cells in a
# box of 256 pc, n_H from 0.1 to 100 at 0.2 dex, the composite scheme beside heat alone.
function _sn_run(n_H, scheme)
    sim, tmax = P.sn_remnant(; n_H, scheme)
    c = P.sn_center(sim)
    pmax = radial_momentum(sim, c)
    Tmax = maximum(gas_temperature(sim))       # just after the deposit
    while sim.t < tmax                         # at least 100 steps, so p_r(t) is sampled
        step!(sim, min(timestep(sim), tmax / 100, tmax - sim.t))
        pmax = max(pmax, radial_momentum(sim, c))
        Tmax = max(Tmax, maximum(gas_temperature(sim)))
    end
    return (; pmax, Tmax, steps=sim.step, floors=sim.diag.floors_hydro)
end

function figure_sn_remnant(; nHs=exp10.(range(-1, 2; length=16)))
    CGS = Honghu.CGS
    pu = CGS.M_sun * 1e5
    rK = 3 * 4 * CGS.parsec
    # the regime of the composite scheme at each density, from the kernel's mass
    s = SNThermalOrThermalMomentum()
    regime(n) = begin
        rho = n * CGS.m_u / Honghu._SN_X_H
        Msnr = rho * Honghu.SN_STENCIL_VOLUME * (4 * CGS.parsec)^3 + s.M_ej
        _, RM = sn_momentum_fraction(s, Msnr, n)
        RM >= 1 ? "MC" : RM > 0.027 ? "ST" : "EJ"
    end
    runs = Dict{String,Vector}()
    for (name, sch) in (("composite", s), ("thermal", SNThermalOnly()))
        runs[name] = [_sn_run(n, sch) for n in nHs]
    end
    println("  | n_H | r_K/r_sf | regime | p_r,max / p_emp (composite) | (thermal only) | T_max (K) (composite) | (thermal only) | steps | floors |")
    for (i, n) in enumerate(nHs)
        a, b = runs["composite"][i], runs["thermal"][i]
        pe = P.sn_terminal_momentum(n)
        @printf("  | %6.3g | %5.2f | %s | %.3f (%.3g) | %.3f (%.3g) | %.3g | %.3g | %d / %d | %d / %d |\n",
                n, rK / P.shell_formation(n).r_sf, regime(n), a.pmax / pe, a.pmax / pu, b.pmax / pe,
                b.pmax / pu, a.Tmax, b.Tmax, a.steps, b.steps, a.floors, b.floors)
    end
    nf = exp10.(range(-1, 2; length=200))
    pe = P.sn_terminal_momentum.(nf) ./ pu
    ticks = ([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    pp = plot(; xscale=:log10, yscale=:log10, ylabel="p_r,max (M_sun km/s)", legend=:bottomleft,
              ylims=(1e4, 1e6), xlims=(0.1, 100), xticks=(ticks[1], fill("", 4)),
              title="single supernova, 4 pc cells, 256 pc box")
    pT = plot(; xscale=:log10, yscale=:log10, xlabel="n_H (cm^-3)", ylabel="T_max (K)", legend=false,
              xlims=(0.1, 100), xticks=ticks)
    # the regimes, shaded
    edges = [nf[1]; [nf[i] for i in 2:length(nf) if regime(nf[i]) != regime(nf[i-1])]; nf[end]]
    for (k, pl) in enumerate((pp, pT)), i in 1:length(edges)-1
        r = regime(sqrt(edges[i] * edges[i+1]))
        col = r == "EJ" ? :lightblue : r == "ST" ? :lightgreen : :mistyrose
        vspan!(pl, [edges[i], edges[i+1]]; c=col, alpha=0.5, label="")
        k == 1 && annotate!(pl, sqrt(edges[i] * edges[i+1]), 7e5, text(r, 9))
    end
    plot!(pp, nf, pe; ribbon=0.25 .* pe, c=:gray, fillalpha=0.4, lw=1, label="2.8e5 n_H^-0.17 ± 25%")
    for (name, lbl, c, ms) in (("thermal", "heat alone (SNThermalOnly)", 1, 7),
                               ("composite", "composite (SNThermalOrThermalMomentum)", 2, 4))
        plot!(pp, nHs, [r.pmax / pu for r in runs[name]]; marker=:circle, ms, c, label=lbl)
        plot!(pT, nHs, [r.Tmax for r in runs[name]]; marker=:circle, ms, c)
    end
    save(plot(pp, pT; layout=grid(2, 1; heights=[0.55, 0.45]), size=(620, 720), left_margin=4Plots.mm),
         "sn_remnant.png")
end

# --- Cooling: the isochoric test, the two solvers over the table, the power law -------
const QUOKKA_DATA = joinpath(@__DIR__, "..", "test", "data", "quokka")

# The reference linearly interpolated onto the run's times, held at its ends: Quokka's
# relative L1 norm (`testResampledCoolingTest.cpp`).
function _cooling_l1(ts, Ts, tr, Tr)
    Ti = map(ts) do t
        t <= tr[1] && return Tr[1]
        t >= tr[end] && return Tr[end]
        i = searchsortedlast(tr, t)
        w = (t - tr[i]) / (tr[i+1] - tr[i])
        (1 - w) * Tr[i] + w * Tr[i+1]
    end
    return sum(abs.(Ts .- Ti)) / sum(abs.(Ti))
end

function figure_cooling_isochoric()
    tr, Tr = P.cooling_reference()
    rows = filter(l -> !startswith(l, '#'), readlines(joinpath(QUOKKA_DATA, "resampled_cooling.txt")))
    tq = [parse(Float64, split(l)[1]) for l in rows]
    Tq = [parse(Float64, split(l)[2]) for l in rows]
    @printf("  Quokka (3D, MHD): %d steps, L1 vs Grackle %.4f, T_final %.6f K\n",
            length(tq) - 1, _cooling_l1(tq, Tq, tr, Tr), Tq[end])
    yr = Honghu.CGS.year
    pl = plot(; xscale=:log10, yscale=:log10, xlabel="t (yr)", ylabel="T (K)", legend=:bottomleft,
              title="isochoric cooling from 1e7 K, rho = 1e-26 g/cm^3")
    plot!(pl, tr[2:end] ./ yr, Tr[2:end]; c=:black, lw=3, label="Grackle")
    plot!(pl, tq[2:end] ./ yr, Tq[2:end]; c=:gray, lw=1.5, ls=:dash, label="Quokka (MHD)")
    for solver in (HeunEulerCooling(), ExactCooling()), mhd in (false, true)
        sim, tmax = P.resampled_cooling(; mhd, solver)
        ts, Ts = [0.0], [1.0e7]
        while sim.t < tmax
            step!(sim, min(timestep(sim), tmax - sim.t))
            push!(ts, sim.t)
            push!(Ts, gas_temperature(sim)[4, 1, 1])
        end
        d = sim.diag
        @printf("  %s, %s: %d steps, L1 vs Grackle %.4f, vs Quokka %.2e, T_final %.6f K, work per cell %.2f mean / %d max, %d failures\n",
                nameof(typeof(solver)), mhd ? "MHD" : "hydro", length(ts) - 1,
                _cooling_l1(ts, Ts, tr, Tr), _cooling_l1(ts, Ts, tq, Tq), Ts[end],
                d.cool_steps / d.cool_cells, d.cool_max, d.cool_failures)
        solver isa ExactCooling &&
            scatter!(pl, ts[2:3:end] ./ yr, Ts[2:3:end]; ms=2.5, msw=0, c=mhd ? 2 : 1,
                     label=mhd ? "Honghu (MHD)" : "Honghu (hydro)")
    end
    save(plot(pl; size=(640, 440)), "cooling_isochoric.png")
end

# One half step of the table's cooling in each of 480 cells: densities 1e-30 to 1e-21
# g cm^-3, temperatures 10 K to 3e8 K, steps of 1e3, 1e5 and 1e7 yr. The error is against
# ExactCooling, which a Heun-Euler pair converges to as its tolerance shrinks.
function table_cooling_solvers()
    tab = read_cooling_table()
    f, eos = ResampledCooling(tab), TabulatedEOS(tab)
    yr = Honghu.CGS.year
    cells = [(10.0^lr, 10.0^lT, dt) for lr in -30:1:-21, lT in 1:0.5:8.5, dt in (1e3yr, 1e5yr, 1e7yr)]
    function sweep(solver)
        E = Vector{Float64}(undef, length(cells))
        work, wmax, fails = 0, 0, 0
        t = @elapsed for (c, (rho, T, dt)) in enumerate(cells)
            E0 = Honghu.eint_from_temperature(eos, rho, T)
            Ef = Honghu.eint_from_temperature(eos, rho, 2.7)
            y, n, ok = Honghu.integrate_cooling(solver, f, eos, rho, 0.0, E0, dt, Ef)
            E[c] = max(y, Ef)
            work += n
            wmax = max(wmax, n)
            fails += !ok
        end
        return E, work / length(cells), wmax, fails, t / length(cells)
    end
    solvers = (("HeunEulerCooling() (Quokka's tolerances)", HeunEulerCooling()),
               ("HeunEulerCooling(reltol = 1e-8, abstol_fraction = 1e-8)",
                HeunEulerCooling(; reltol=1e-8, abstol_fraction=1e-8, max_steps=10^8)),
               ("ExactCooling()", ExactCooling()))
    sweep.(last.(solvers))                       # compile
    Eex = first(sweep(ExactCooling()))
    println("  | solver | max relative error | mean work | max work | failures | time per cell |")
    for (name, s) in solvers
        E, mean, wmax, fails, t = sweep(s)
        @printf("  | %s | %.1e | %.1f | %d | %d | %.2f us |\n", name,
                maximum(abs.(E ./ Eex .- 1)), mean, wmax, fails, 1e6t)
    end
end

# Heun-Euler on the power law against its closed form, at three tolerances (with room for
# the substeps a tight tolerance needs).
function table_cooling_power_law()
    for alpha in (0.5, -0.5), reltol in (1e-4, 1e-6, 1e-8)
        sim, tmax = P.power_law_cooling(; n=(4, 1, 1), alpha,
                                        solver=HeunEulerCooling(; reltol, abstol_fraction=reltol,
                                                                max_steps=10^6))
        run!(sim; tmax, verbose=false)
        T = gas_temperature(sim)[2, 1, 1]
        d = sim.diag
        @printf("  alpha = %4.1f, reltol = %.0e: %d steps, relative error of T(t_end) %.1e, %.1f substeps per cell (max %d), %d failures\n",
                alpha, reltol, d.steps, abs(T / P.power_law_cooling_exact(sim, sim.t) - 1),
                d.cool_steps / d.cool_cells, d.cool_max, d.cool_failures)
    end
end

# --- Turbulence driving: the driven box, the mean flow, the cost of the cached pattern --------

# A driven box run to `tmax`, recording the volume-weighted dispersion and the gas's mean
# velocity (its momentum over its mass) after every step.
function _turb_run(; n=32, kw...)
    sim, _ = P.turbulent_box(; n, kw...)
    tmax = 4 * sim.turbulence.t_turb
    ts, vs, ms = Float64[], Float64[], Float64[]
    box = Honghu.interior_box(sim.grid)
    run!(sim; tmax, verbose=false, callback=s -> begin
        push!(ts, s.t / s.turbulence.t_turb)
        push!(vs, sqrt(sum(abs2, velocity_dispersion(s))))
        M = sum(@view s.U[Honghu.IRHO, box...])
        push!(ms, sqrt(sum(abs2, sum(@view s.U[d, box...]) / M for d in (Honghu.IMX, Honghu.IMY, Honghu.IMZ))))
        true
    end)
    return sim, ts, vs, ms
end

function figure_turbulence()
    # Quokka's test (inputs/Turbulence.toml) at 32^3: Mach 0.2, the natural mix
    sim, ts, vs, _ = _turb_run()
    # Quokka's `Turbulence` test, with the same seed and parameters, from rest at t = 0
    rows = filter(l -> !startswith(l, '#'), readlines(joinpath(QUOKKA_DATA, "turbulence_vdisp.txt")))
    tq = [0.0; [parse(Float64, split(l)[1]) for l in rows] ./ sim.turbulence.t_turb]
    vq = [0.0; [parse(Float64, split(l)[2]) for l in rows]]
    diff = map(ts, vs) do t, v
        i = clamp(searchsortedlast(tq, t), 1, length(tq) - 1)
        w = clamp((t - tq[i]) / (tq[i+1] - tq[i]), 0.0, 1.0)
        v / ((1 - w) * vq[i] + w * vq[i+1]) - 1
    end
    p1 = plot(ts, vs; label="Honghu, 32^3", ylabel="velocity dispersion",
              title="Driven turbulence, target 0.2", lw=3, alpha=0.6, legend=:bottomright)
    plot!(p1, tq, vq; label="Quokka, 32^3", lw=1.5, ls=:dash, color=:red)
    hline!(p1, [0.2]; ls=:dot, color=:black, label="target")
    hspan!(p1, [0.2 * 0.925, 0.2 * 1.075]; color=:gray, alpha=0.15, label="Quokka's tolerance, 7.5%")
    p2 = plot(ts, 100 .* diff; label="", xlabel="t / t_turb", ylabel="Honghu / Quokka - 1 (%)", lw=1.5)
    hline!(p2, [0.0]; ls=:dot, color=:black, label="")
    p = plot(p1, p2; layout=grid(2, 1; heights=[0.68, 0.32]), size=(700, 640), link=:x,
             left_margin=4Plots.mm)
    for (lo, hi) in ((0.0, 0.095), (0.095, 0.5), (0.5, 1.0), (1.0, 4.0))
        @printf("  Honghu against Quokka, t / t_turb in (%.3g, %.3g]: largest difference %.2f%%\n", lo, hi,
                100 * maximum(abs, diff[lo .< ts .<= hi]))
    end
    @printf("  Quokka: dispersion %.4f at t = 4 t_turb, largest %.4f; Honghu's largest %.4f\n",
            vq[end], maximum(vq), maximum(vs))
    save(p, "turbulence_vdisp.png")
    @printf("  Mach 0.2, 32^3: dispersion %.4f at t = 4 t_turb (%.1f%% from the target), %d steps, %d repairs\n",
            vs[end], 100 * abs(vs[end] / 0.2 - 1), sim.step, nrepaired(sim))
    # the mean flow the density-weighted forcing injects, removed or not, in weakly and
    # strongly compressible turbulence
    println("  | driving | remove_mean_flow | dispersion at 4 t_turb | mean gas velocity / dispersion | repairs |")
    for (label, kw) in (("Mach 0.2, natural mix", (;)),
                        ("Mach 2, compressive", (velocity_dispersion=2.0, solenoidal_weight=0.0)))
        for rm in (false, true)
            s, _, v, m = _turb_run(; remove_mean_flow=rm, kw...)
            @printf("  | %s | %s | %.3f | %.1e | %d |\n", label, rm, v[end], m[end] / v[end], nrepaired(s))
        end
    end
    # the cost of a source call: the cached pattern against the mode sum evaluated every
    # call, as Quokka does, and a whole step
    s, _ = P.turbulent_box(n=64)
    step!(s)
    d = s.turbulence
    cached() = turbulence_step!(s, s.t, 1e-6)
    fresh() = (d.valid = false; turbulence_step!(s, s.t, 1e-6))
    whole() = step!(s, 1e-6)
    t = map((cached, fresh, whole)) do f
        f()
        minimum(@elapsed(f()) for _ in 1:5)
    end
    @printf("  64^3, %d modes, %d threads: a source call %.1f wall ns per cell with the cached pattern, %.0f evaluating it (Quokka's way); a step %.0f\n",
            length(d.modes), Threads.nthreads(), (1e9 .* t ./ 64^3)...)
end

# --- Dual energy: the entropy method beside the total energy alone and Quokka's method ---
#
# Quokka's method, as its commit a6c2f0f runs it with RK2 (`QuokkaSimulation.hpp`, and
# `AddInternalEnergyPdV` and `SyncDualEnergy` of `hydro_system.hpp`): the internal energy `e`
# is advected as a scalar with the source `-p div u`, and after each stage a cell takes it
# where `E - E_kin <= 1e-3 E` of its own. The second stage starts again from the old state,
# with the mean of the two stages' fluxes and face velocities and the old pressure. Here, in
# 1D, `e` is the mass scalar of the simulation, reconstructed per volume (Quokka's default is
# per mass), and the face velocity is the mass flux over the upwind density.
function quokka_dual_energy_step!(sim, dt; eta=1e-3)
    U, hw, g = sim.U, sim.hw, sim.grid
    iq, ir = Honghu.scalar_index(1), g.lo[1]:g.hi[1]
    U0, p0 = copy(U), zeros(size(U, 2))
    rhs, vel = zero(hw.dU), zeros(g.hi[1] + 1)
    for stage in 1:2
        Honghu.hydro_rhs!(hw.dU, U, sim)
        stage == 1 && (p0 .= hw.prim[5, :, 1, 1])
        rhs .+= (hw.dU .- rhs) ./ stage                 # the mean over the stages so far
        for f in g.lo[1]:g.hi[1]+1
            F = hw.flux[1, f, 1, 1]
            vel[f] += (F / (F > 0 ? hw.qL : hw.qR)[1, f, 1, 1] - vel[f]) / stage
        end
        for i in ir
            U[:, i, 1, 1] .= U0[:, i, 1, 1] .+ dt .* rhs[:, i, 1, 1]
            U[iq, i, 1, 1] -= dt * p0[i] * (vel[i+1] - vel[i]) / g.dx[1]
            kin = sum(abs2, U[2:4, i, 1, 1]) / (2U[1, i, 1, 1])
            e = U[5, i, 1, 1] - kin
            e > eta * U[5, i, 1, 1] ? (U[iq, i, 1, 1] = e) : (U[5, i, 1, 1] = kin + U[iq, i, 1, 1])
        end
    end
    sim.t += dt
    sim.step += 1
    return sim
end

function table_dual_energy()
    K(sim, K0) = (q = primitives(sim); g = sim.eos.gamma; q[5, :, 1, 1] ./ q[1, :, 1, 1] .^ g ./ K0)
    function run_to!(sim, tmax, quokka)
        quokka || return run!(sim; tmax, verbose=false)
        while sim.t < tmax * (1 - 1e-14)
            quokka_dual_energy_step!(sim, min(timestep(sim), tmax - sim.t))
        end
        return sim
    end
    schemes = (("total energy only", (;), false), ("Quokka's: e, own cell, 1e-3", (; nscalars=1), true),
               ("DualEnergy(eta = 1e-3)", (; dual_energy=DualEnergy(eta=1e-3)), false),
               ("DualEnergy(eta = 3e-3)", (; dual_energy=DualEnergy(eta=3e-3)), false),
               ("DualEnergy()", (; dual_energy=DualEnergy()), false))
    # the internal energy as Quokka's method starts it
    seed!(sim, quokka) = quokka && (sim.U[6, :, :, :] .= sim.U[5, :, :, :] .-
        (sim.U[2, :, :, :] .^ 2 .+ sim.U[3, :, :, :] .^ 2 .+ sim.U[4, :, :, :] .^ 2) ./ (2 .* sim.U[1, :, :, :]))
    println("  cold compression at Mach 1000, t = 0.1, exact K/K0 = 1")
    @printf("  %-28s %4s %10s %10s %6s %7s %10s\n", "scheme", "n", "min K/K0", "max K/K0", "off10%", "floors", "dE/E")
    for (name, kw, quokka) in schemes, n in (64, 128, 256)
        sim, tmax = P.cold_compression(; n, tile=nothing, kw...)
        seed!(sim, quokka)
        e0 = conserved_totals(sim).energy_gas
        run_to!(sim, tmax, quokka)
        k = K(sim, 0.6e-6)
        @printf("  %-28s %4d %10.3g %10.3g %6d %7d %10.1e\n", name, n, extrema(k)...,
                count(x -> abs(x - 1) > 0.1, k), nrepaired(sim), conserved_totals(sim).energy_gas / e0 - 1)
    end
    println("  cold compression at lower Mach numbers: K/K0, cells off by more than 10%")
    for mach in (10, 30, 100, 300), n in (64, 128),
        (name, d) in (("total energy only", nothing), ("DualEnergy()", DualEnergy()),
                      ("DualEnergy(eta = 0.1)", DualEnergy(eta=0.1)))
        sim, tmax = P.cold_compression(; n, mach=float(mach), dual_energy=d)
        run!(sim; tmax, verbose=false)
        k = K(sim, 0.6 / mach^2)
        @printf("  Mach %3d n = %3d %-22s %10.3g %10.3g %4d floors %d\n", mach, n, name,
                extrema(k)..., count(x -> abs(x - 1) > 0.1, k), nrepaired(sim))
    end
    println("  cost of a step at 64^3, $(Threads.nthreads()) threads")
    for (name, kw) in (("PPM HLLC", (;)), ("MHD, PPM HLLD", (; mhd=true)))
        t = map((nothing, DualEnergy())) do dual_energy
            sim = Simulation(; n=(64, 64, 64), boundaries=Boundaries(Periodic()), dual_energy, kw...)
            set_initial_conditions!((x, y, z) -> (rho=1.0, vx=0.5sinpi(2y), vy=0.5sinpi(2z), p=1e-3), sim)
            foreach(_ -> step!(sim), 1:3)
            minimum(@elapsed(step!(sim)) for _ in 1:20)
        end
        @printf("  %-14s %.4f s, with DualEnergy() %.4f s (%+.0f%%)\n", name, t..., 100 * (t[2] / t[1] - 1))
    end
    println("  Sod's tube and its mirror image in a periodic box moving at u0, t = 0.1, 512 cells: L1(p)")
    for (name, kw, quokka) in schemes, u0 in (0.0, 30.0)
        sim = Simulation(; n=(512, 1, 1), xhi=(2.0, 1.0, 1.0), eos=IdealGas(gamma=1.4),
                         boundaries=Boundaries(Periodic()), tile=nothing, kw...)
        set_initial_conditions!((x, y, z) -> 0.5 < x < 1.5 ? (rho=1.0, vx=u0, p=1.0) :
                                             (rho=0.125, vx=u0, p=0.1), sim)
        seed!(sim, quokka)
        run_to!(sim, 0.1, quokka)
        x = [mod(xi - u0 * sim.t, 2.0) for xi in coordinates(sim.grid, 1)]
        ex = [P.sod_exact(xi < 1 ? 1 - xi : xi - 1, sim.t)[3] for xi in x]
        @printf("  %-28s u0 = %2g  %.4f  floors %d\n", name, u0,
                Honghu.relative_l1(primitives(sim)[5, :, 1, 1], ex), nrepaired(sim))
    end
    println("  cold compression in a field of 3 at 45 degrees (beta = 1.3e-7), n = 64")
    for (name, kw) in (("total energy only", (;)), ("DualEnergy()", (; dual_energy=DualEnergy()))),
        (scheme, b) in (("no Boris", nothing), ("adaptive Boris correction", AdaptiveBoris(5.0)))
        sim, tmax = P.cold_compression(; n=64, field=3.0, boris=b, kw...)
        e0 = conserved_totals(sim).energy_gas
        run!(sim; tmax, verbose=false)
        @printf("  %-20s %-26s K/K0 %.3g to %.3g, |K/K0 - 1| <= %.1e, floors %d, dE/E %.1e\n", name, scheme,
                extrema(K(sim, 0.6e-6))..., maximum(abs, K(sim, 0.6e-6) .- 1), nrepaired(sim),
                conserved_totals(sim).energy_gas / e0 - 1)
    end
    println("  Sedov blast, t = 0.05")
    for (name, kw) in (("total energy only", (;)), ("DualEnergy(eta = 1e-3)", (; dual_energy=DualEnergy(eta=1e-3))),
                       ("DualEnergy(eta = 3e-3)", (; dual_energy=DualEnergy(eta=3e-3))),
                       ("DualEnergy()", (; dual_energy=DualEnergy())),
                       ("DualEnergy(eta = 0.1)", (; dual_energy=DualEnergy(eta=0.1)))),
        n in (name in ("DualEnergy(eta = 1e-3)", "DualEnergy(eta = 0.1)") ? (32, 64) : (32, 64, 128))      # 128 is slow
        sim, tmax = P.sedov_blast(; n, kw...)
        e0 = conserved_totals(sim).energy_gas
        run!(sim; tmax, verbose=false)
        # the front: where the density falls halfway from its peak to the 1 ahead, between two
        # cells (the metric of `sedov_blast` moves by whole cells)
        x, rho = coordinates(sim.grid, 1), primitives(sim)[1, :, n÷2+1, n÷2+1]
        half = (1 + maximum(rho)) / 2
        i = findlast(>(half), rho)
        front = x[i] + (rho[i] - half) / (rho[i] - rho[i+1]) * (x[i+1] - x[i])
        @printf("  %-24s n = %d: dE/E %.1e, front at x = %.5f, floors %d\n", name, n,
                conserved_totals(sim).energy_gas / e0 - 1, front, nrepaired(sim))
    end
end

want(name) = isempty(ARGS) || name in ARGS

println("writing figures to $OUT")
want("sod") && figure_sod()
want("convergence") && figure_convergence()
want("diffusion") && figure_diffusion()
want("marshak") && figure_marshak()
want("radshock") && figure_radshock()
want("shadow") && figure_shadow()
want("kh") && figure_kh()
want("sedov") && figure_sedov()
want("dual_energy") && table_dual_energy()
want("linear_wave") && figure_linear_wave()
want("courant") && table_courant()
want("precision") && figure_precision()
for t in (1, 2)          # `stromgren` makes both, `stromgren1` or `stromgren2` one
    (want("stromgren") || "stromgren$t" in ARGS) && figure_stromgren(t)
end
(want("stromgren") || "stromgren5" in ARGS) && figure_stromgren5()
want("dtype_front") && figure_dtype_front()
# not part of the default set: 64^3, into artifacts/ rather than the site
"dtype_front64" in ARGS && figure_dtype_front(n=64, dir=joinpath(@__DIR__, "..", "artifacts", "dtype_front"),
                                             file="dtype_front_64.png")
if want("mhd")            # `mhd` makes all four
    figure_mhd_tube("bw", P.brio_wu, "Brio-Wu, t = 0.1, PLM", (1, 2, 3, 6), 1.0)
    figure_mhd_tube("rj", P.ryu_jones_2a, "Ryu-Jones 2a, t = 0.2, PLM", (1, 3, 5, 6), 0.9)
    figure_mhd_alfven()
    figure_mhd_orszag_tang()
end
if want("boris")          # `boris` makes both figures of docs/boris.md
    figure_boris_pulse()
    figure_boris_tube()
end
(want("boris") || "boris_sources" in ARGS) && table_boris_sources()
(want("boris") || "boris_radiation" in ARGS) && table_boris_radiation()
# `gravity` makes all three, the warm-start, the reltol, the auto and the solvers tables, `gravity_<name>` one of them
gwant(name) = want("gravity") || "gravity_$name" in ARGS
gwant("convergence") && figure_gravity_convergence()
gwant("jeans") && figure_gravity_jeans()
gwant("collapse") && figure_gravity_collapse()
gwant("warm") && table_gravity_warm_start()
gwant("reltol") && table_gravity_reltol()
gwant("auto") && table_gravity_auto()
gwant("solvers") && table_gravity_solvers()
# `hydrostatic` makes both, `hydrostatic_<name>` one
hwant(name) = want("hydrostatic") || "hydrostatic_$name" in ARGS
hwant("atmosphere") && figure_hydrostatic_atmosphere()
hwant("bonnor_ebert") && figure_hydrostatic_bonnor_ebert()
# `particles` makes them all, `particles_<name>` one
pwant(name) = want("particles") || "particles_$name" in ARGS
pwant("binary") && figure_particles_binary()
pwant("oscillation") && figure_particles_oscillation()
pwant("warm") && table_particles_warm_start()
pwant("sinks") && figure_particles_sinks()
# `cooling` makes the figure and both tables, `cooling_<name>` one of them
cwant(name) = want("cooling") || "cooling_$name" in ARGS
cwant("isochoric") && figure_cooling_isochoric()
cwant("solvers") && table_cooling_solvers()
cwant("power_law") && table_cooling_power_law()
want("sn_remnant") && figure_sn_remnant()
want("turbulence") && figure_turbulence()
println("done")
