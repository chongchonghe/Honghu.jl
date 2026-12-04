#!/usr/bin/env julia
#
# Quokka's DTypeFront_JAFF test in Honghu (`Honghu.Problems.dtype_front`), with Quokka's two
# checks and the shape of the front.
#
#   julia --project=. -t auto docs/photoionization-experiments/dtype_quokka.jl [kernel ...] [--n=64] [--solver=be|ros] [--centered] [--outdir=DIR]
#
# It writes to artifacts/dtype_quokka/ at the root of the repository (artifacts/dtype_quokka/n<N>/
# for n other than 64), or to DIR.
#
# Kernels: wendland2 (Quokka's, the default), and any kernel of sphericity.jl. --centered puts
# the source at the centre of [-L, L]^3 (the whole sphere) instead of Quokka's corner octant.
#
# At 20 times evenly spaced to the end it writes, to quokka_<kernel>_<solver>[_centered].txt:
# the effective radius of the ionized gas (Quokka's: no background subtracted), the Spitzer
# reference, their difference in cells, the median temperature of the cavity (x_H+ > 0.9) and
# of the neutral gas (x_H0 > 0.9999), and the spread of the front radius (x_H+ = 0.5) over the
# directions of the box. At the end it applies Quokka's checks: |r - r_Spitzer| within
# 3 sqrt(3) / 2 cells, and both median temperatures within 5% of equilibrium. The fields x_H+,
# n / n0 and T at the end go to raw Float32 files for dtype_quokka_plots.jl.

include(joinpath(@__DIR__, "sphericity.jl"))      # kernels, ionization, trilinear, directions

const Q_OUT = opt("outdir", study_dir("dtype_quokka"))
const CENTERED = "--centered" in ARGS

median(v) = isempty(v) ? NaN : (s = sort(v); m = length(s); isodd(m) ? s[(m+1)÷2] : (s[m÷2] + s[m÷2+1]) / 2)

# The front radius along d from the source at the origin, out to rmax, with the cell centres of
# a box starting at xlo. The interpolation is clamped to the outermost cell centres, so in the
# octant the first half cell reads the corner cell.
function front_radius_box(f, d, xlo, dx, rmax; level=0.5)
    h = dx / 20
    rprev, fprev = 0.0, trilinear(f, (0.0, 0.0, 0.0), xlo, dx)
    r = h
    while r < rmax
        fr = trilinear(f, (r * d[1], r * d[2], r * d[3]), xlo, dx)
        fprev >= level > fr && return rprev + (fprev - level) / (fprev - fr) * h
        rprev, fprev = r, fr
        r += h
    end
    return NaN
end

function run_quokka(name)
    mkpath(Q_OUT)
    solver = SOLVER == "be" ? BackwardEulerChem() : RosenbrockChem()
    sim, tmax = P.dtype_front(; n=N, centered=CENTERED, solver, kernel=KERNELS[name])
    g = sim.grid
    xlo, dx = g.xlo[1], g.dx[1]
    rmax = (CENTERED ? -xlo : g.xhi[1]) * 0.98
    dirs = CENTERED ? DIRS : filter(d -> all(>=(0), d), DIRS)
    Teq = P.dtype_equilibrium_temperatures()
    rho0 = first(field(sim, :density))[1, 1, 1]
    tag = "$(name)_$(SOLVER)" * (CENTERED ? "_centered" : "")
    file = joinpath(Q_OUT, "quokka_$(tag).txt")
    io = open(file, "w")
    println(io, "# Quokka DTypeFront_JAFF in Honghu, n = $N, ", CENTERED ? "centred" : "octant",
            ", kernel $name, solver $SOLVER, dx = $(dx) cm; T_eq = $(Teq.ionized) K ionized, $(Teq.neutral) K neutral")
    println(io, "# t_s  t/t_s  r_eff_cm  r_spitzer_cm  (r_eff-r_spitzer)/dx  T_cavity  T_neutral  front_spread  wall_s")
    t0 = time()
    local x, T, rho
    for m in 1:20
        run!(sim; tmax=m * tmax / 20, verbose=false)
        ref = P.dtype_front_reference(sim.t)
        r = P.ionized_radius(sim; centered=CENTERED)
        x = ionization(sim)
        T = gas_temperature(sim)
        rho = first(field(sim, :density)) ./ rho0
        Tc, Tn = median(T[x.>0.9]), median(T[x.<1e-4])
        R = filter(!isnan, [front_radius_box(x, d, xlo, dx, rmax) for d in dirs])
        spread = length(R) > 1 ? std(R) / mean(R) : NaN
        wall = time() - t0
        @printf(io, "%.5e %.3f %.5e %.5e %+.3f %.1f %.3f %.4f %.0f\n", sim.t, sim.t / ref.t_s, r, ref.r_spitzer,
                (r - ref.r_spitzer) / dx, Tc, Tn, spread, wall)
        @printf("%-10s t/t_s %5.2f  r/dx %6.2f  Spitzer/dx %6.2f  diff %+5.2f cells  T_cav %6.0f  T_neu %6.2f  spread %5.2f%%  (%.0f s)\n",
                name, sim.t / ref.t_s, r / dx, ref.r_spitzer / dx, (r - ref.r_spitzer) / dx, Tc, Tn, 100spread, wall)
        flush(io)
    end
    ref = P.dtype_front_reference(sim.t)
    r = P.ionized_radius(sim; centered=CENTERED)
    tol = 3sqrt(3) / 2
    Tc, Tn = median(T[x.>0.9]), median(T[x.<1e-4])
    checks = ((abs(r - ref.r_spitzer) / dx <= tol, @sprintf("radius within %.2f cells of Spitzer: %+.2f cells", tol, (r - ref.r_spitzer) / dx)),
              (abs(Tc / Teq.ionized - 1) <= 0.05, @sprintf("cavity median T within 5%% of %.0f K: %.0f K (%+.2f%%)", Teq.ionized, Tc, 100(Tc / Teq.ionized - 1))),
              (abs(Tn / Teq.neutral - 1) <= 0.05, @sprintf("neutral median T within 5%% of %.2f K: %.2f K (%+.2f%%)", Teq.neutral, Tn, 100(Tn / Teq.neutral - 1))))
    d = sim.diag
    for (ok, msg) in checks
        println(io, "# check ", ok ? "PASSED" : "FAILED", ": ", msg)
        println("  ", ok ? "PASSED" : "FAILED", ": ", msg)
    end
    @printf(io, "# chemistry: %d solves, %.2f steps per cell, %d failed; %d steps; floors: %d gas, %d radiation\n",
            d.chem_cells, d.chem_steps / d.chem_cells, d.chem_failures, sim.step, d.floors_hydro, d.floors_rad)
    close(io)
    for (t, f) in (("x", x), ("rho", rho), ("T", T))
        write(joinpath(Q_OUT, "$(t)_$(tag).f32"), Float32.(f))
    end
    println("  wrote $file")
end

if abspath(PROGRAM_FILE) == @__FILE__
    names = filter(a -> !startswith(a, "--"), ARGS)
    for name in (isempty(names) ? ("wendland2",) : names)
        run_quokka(name)
    end
end
