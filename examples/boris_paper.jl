# Every number and data file behind the numerical tests of the adaptive Boris correction
# paper (He 2026, arXiv:2612.00378).
#
# This script reproduces the paper's results bit for bit, except stability, the tube profiles,
# tube_res, the vortex table, pulse, jump, standing and rempel, which agree within 1e-3, and
# loop_sweep, whose errors in Fig. 5 agree within 3.6%. The differences come from commit 59336ed,
# which vectorised the CPU kernels (SIMD loops, HLLD multiplying by reciprocals instead of dividing,
# subnormals flushed to zero) and so changed the floating-point rounding. Measured at a69bbe8
# against the paper's tables (loop and strat not rerun): 1e-3 is relative, and the largest change
# is 7.6e-4, in standing. Values that are themselves roundoff (~1e-12) differ more, and one peak
# position in jump moves by one cell. In loop_sweep the ideal-MHD runs take 0.4% more steps
# (rho_c = 1e-3) and 1.5% fewer (rho_c = 1e-4), so single table columns change by up to 32%.
#
#     julia --project=. -t 8 examples/boris_paper.jl --outdir=DIR [--quick] [section ...]
#
# The script prints one line per run (mode, cells, end time, steps, wall time) and the time of each
# section. When Plots is available and `--no-plot` is not given, each section with a figure in the paper
# also draws a plain version of it from the data in memory: DIR/fig1_vortex.png, fig2a_waves.png,
# fig2b_stability.png, fig3_tube.png, fig4_pulse.png, fig4d_jump.png and fig5_loop_sweep.png.
#
# Sections (all by default): waves stability tube tube_res vortex pulse loop jump strat
# standing rempel. Each writes text tables and profiles into DIR/<section>/, every file with
# the command, the Honghu commit and the date in its header. `--quick` divides the
# resolutions by 4 and shortens the long runs, for a smoke test.
#
# Settings unless a section says otherwise: PPM of the specific internal energy with Quokka's shock
# flattening (both Quokka's
# defaults; the pulse and the layer reconstruct the pressure, as Quokka's second build did for the
# jump and the layer, because with the specific internal energy a corrected contact with a
# transverse field is unstable), SSP-RK2,
# HLLD (two-inertia wherever a side has rho_A > 0), gamma = 5/3 and CFL number 0.3; an adaptive
# cell uses the whole budget of the step (beta = 1, BORIS_SAFETY). "ideal" is ideal MHD with the step rule of the
# corrections, GlobalBoris(Inf). Differences from ideal MHD are mean absolute differences
# over the cells. Statistics of gamma_A ("corrected": fraction of cells with gamma_A > 1;
# "mean gamma_A") are averaged over the steps; a profile or plane of gamma_A is that of the
# last full step, since the last step of a run is shortened to reach tmax and then needs
# less inertia.

println("boris_paper.jl: loading Honghu", "--no-plot" in ARGS ? "" : " and Plots",
        " (precompiling after an update can take minutes)")
flush(stdout)
const T_START = time()
include("common.jl")
using Honghu
using Honghu.Problems
using Printf
using Dates

const QUICK = "--quick" in ARGS
const SECTIONS = isempty(OPTS) ?
    ["waves", "stability", "tube", "tube_res", "vortex", "pulse", "loop", "loop_sweep", "jump", "strat",
     "standing", "rempel"] : OPTS
const COMMIT = try
    readchomp(`git -C $(@__DIR__) rev-parse --short HEAD`)
catch
    "unknown"
end
const BASE = (reconstruction=PPM(), integrator=SSPRK2(), riemann=HLLD(), cfl=0.3, reconstruct_eint=true, flattening=true)
const IDEAL = GlobalBoris(Inf)

res(n) = QUICK ? max(8, n ÷ 4) : n
mean(x) = sum(x) / length(x)
median(v) = (s = sort(collect(v)); n = length(s); isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2)
modename(b) = b === nothing ? "none" : b isa AdaptiveBoris ? "adaptive" : b isa RempelBoris ? "rempel" :
              isinf(b.c) ? "ideal" : "global"
fmt(x::AbstractFloat) = @sprintf("%.8g", x)
fmt(x) = string(x)

"Write a whitespace-separated table with a provenance header."
function writetable(name, header, rows; note="", digits=8)
    path = outpath(name)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "# julia examples/boris_paper.jl ", join(ARGS, " "))
        println(io, "# Honghu ", COMMIT, ", ", Dates.format(now(), "yyyy-mm-dd HH:MM"))
        isempty(note) || println(io, "# ", note)
        println(io, "# ", join(header, " "))
        f = Printf.Format("%.$(digits)g")
        for r in rows
            println(io, join((x isa AbstractFloat ? Printf.format(f, x) : fmt(x) for x in r), " "))
        end
    end
    println("  wrote ", path)
end

interior(sim) = (sim.grid.lo[1]:sim.grid.hi[1], sim.grid.lo[2]:sim.grid.hi[2], sim.grid.lo[3]:sim.grid.hi[3])
gamma_A(sim) = Honghu.has_boris(sim) ? field(sim, :gamma_A)[1] : ones(size(field(sim, :density)[1]))
cellx(sim, d=1) = [sim.grid.xlo[d] + (i - 0.5) * sim.grid.dx[d] for i in 1:sim.grid.n[d]]

"""
Run to `tmax` with `run!`, calling `after(sim)` after every step (problem hooks) and
`each(sim)` for time series; return the statistics of gamma_A over the steps, the gamma_A of
the last full step, the smallest pressure of the run, and the wall time.
"""
function runstats!(sim, tmax; after=nothing, each=nothing, stop=nothing)
    n = 0
    frac = gsum = 0.0
    gmax = 1.0
    pmin = Inf
    cur = gamma_A(sim)
    prev = copy(cur)
    dts = [0.0, 0.0]
    cb = s -> begin
        after === nothing || after(s)
        g = gamma_A(s)
        n += 1
        frac += count(>(1), g) / length(g)
        gsum += mean(g)
        gmax = max(gmax, maximum(g))
        pmin = min(pmin, minimum(field(s, :pressure)[1]))
        prev .= cur
        cur .= g
        dts .= (dts[2], s.dt)
        each === nothing || each(s)
        stop === nothing ? true : !stop(s)
    end
    wall = @elapsed run!(sim; tmax, verbose=false, callback=cb)
    b = sim.boris
    @printf("    %s%s, %s cells, t = %.4g: %d steps, %.1f s\n", modename(b),
            b === nothing || isinf(b.c) ? "" : @sprintf(" c_B0 = %g", b.c),
            join(filter(>(1), collect(sim.grid.n)), "x"), sim.t, sim.step, wall)
    flush(stdout)
    return (; steps=sim.step, frac=frac / max(n, 1), gmean=gsum / max(n, 1), gmax, pmin, wall,
            gfull=dts[2] >= dts[1] ? cur : prev)
end

mad(a, b) = mean(abs.(a .- b))
fields(sim, names) = map(f -> field(sim, f)[1], names)

# --- linear waves ---------------------------------------------------------------------------------

function wave_error(sim, exact, t, kind)
    x = cellx(sim)
    q = kind === :fast ? field(sim, :density)[1][:, 1, 1] : field(sim, :by)[1][:, 1, 1]
    qe = [kind === :fast ? exact(xi, t).rho : exact(xi, t).by for xi in x]
    q0 = kind === :fast ? 1.0 : 0.0
    return sum(abs, q .- qe) / sum(abs, qe .- q0), maximum(abs, q .- qe)
end

function section_waves()
    rows = []
    for kind in (:alfven, :fast), n in res.((32, 64, 128, 256))
        sim, tmax, exact = wave_sim(n, kind, GlobalBoris(1.0))
        st = runstats!(sim, tmax)
        e, _ = wave_error(sim, exact, tmax, kind)
        push!(rows, (kind, n, e, st.steps))
    end
    writetable("waves/convergence.txt", ("wave", "n", "L1_rel", "steps"), rows;
               note="v_A = 3, c_s = 0.5, u0 = 1.5, GlobalBoris(1) (gamma_A = 10), t = 0.5, PPM SSPRK2 HLLD CFL 0.3")
    PLOTTING && figure_waves(rows)
end
wave_sim(n, kind, b; kw...) = boris_wave(; n, kind, boris=b, BASE..., kw...)

function section_stability()
    rows = []
    for integ in (ForwardEuler(), SSPRK2()), riemann in (HLLMHD(), HLLD()), b in (GlobalBoris(1.0), IDEAL),
        c in (0.9, 0.98, 1.02, 1.1)
        sim, _, exact = boris_wave(n=64, kind=:fast, noise=1.0, boris=b, reconstruction=PCM(),
                                   integrator=integ, riemann=riemann, cfl=c)
        stop(s) = wave_error(s, exact, s.t, :fast)[2] / 1e-6 > 1e4
        runstats!(sim, QUICK ? 0.5 : 2.0; stop)
        dev = wave_error(sim, exact, sim.t, :fast)[2] / 1e-6
        push!(rows, (nameof(typeof(integ)), nameof(typeof(riemann)), modename(b), c, dev, sim.step, sim.t))
    end
    writetable("stability/boundary.txt", ("integrator", "solver", "mode", "cfl", "max_dev_over_amp", "steps", "t_end"), rows;
               note="fast wave with velocity noise, PCM, n = 64, to t = 2 or until the deviation exceeds 1e4 amplitudes; cfl = nu S")
    PLOTTING && figure_stability(rows)
end

# --- Brio-Wu ----------------------------------------------------------------------------------------

tube_sim(n, b) = brio_wu(; n, gamma=5 / 3, boris=b, BASE...)
const TUBE_FIELDS = (:density, :vx, :by, :pressure)

function section_tube()
    rows = []
    ref, tmax = tube_sim(res(256), IDEAL)
    sref = runstats!(ref, tmax)
    fref = fields(ref, TUBE_FIELDS)
    push!(rows, ("-", "ideal", sref.steps, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    prof = Dict{Any,Any}()
    for c in (3.0, 2.0, 1.0), mk in (GlobalBoris, AdaptiveBoris)
        sim, _ = tube_sim(res(256), mk(c))
        st = runstats!(sim, tmax)
        f = fields(sim, TUBE_FIELDS)
        push!(rows, (c, modename(mk(c)), st.steps, map(mad, f, fref)..., st.frac, st.gmean))
        prof[(c, modename(mk(c)))] = (f, st.gfull)       # profiles of every c_B0, for the figure and its variants
    end
    writetable("tube/table.txt", ("c_B0", "scheme", "steps", "d_rho", "d_ux", "d_by", "d_p", "corrected", "mean_gamma_A"), rows;
               note="Brio-Wu (gamma = 5/3, MMT19), 256 cells on [0, 1], t = 0.1")
    x = cellx(ref)
    for c in (3.0, 2.0, 1.0)
        g, a = prof[(c, "global")], prof[(c, "adaptive")]
        prows = [(x[i], (fref[k][i] for k in 1:4)..., (g[1][k][i] for k in 1:4)..., (a[1][k][i] for k in 1:4)..., a[2][i],
                  g[2][i]) for i in eachindex(x)]
        writetable("tube/profiles_c$(Int(c)).txt", ("x", "rho_i", "ux_i", "by_i", "p_i", "rho_g", "ux_g", "by_g", "p_g",
                                             "rho_a", "ux_a", "by_a", "p_a", "gamma_A_a", "gamma_A_g"), prows; note="c_B0 = $(Int(c))")
    end
    PLOTTING && figure_tube(x, fref, prof)
end

# the mean of blocks of m cells: a fine profile restricted to a coarser grid
restrict(f, m) = [sum(view(f, (i-1)*m+1:i*m)) / m for i in 1:length(f)÷m]

# the c_B0 of the resolution study, that of the Brio-Wu figure
const TUBE_RES_C = 3.0

function section_tube_res()
    rows = []
    ns = res.((128, 256, 512, 1024, 2048, 4096))
    prof = Dict{Tuple{Int,String},Any}()
    for n in ns
        ref, tmax = tube_sim(n, IDEAL)
        sref = runstats!(ref, tmax)
        fref = fields(ref, TUBE_FIELDS)
        prof[(n, "ideal")] = fref
        push!(rows, [n, "ideal", sref.steps, 0.0, 0.0, 0.0])
        out = [fref]
        for mk in (GlobalBoris, AdaptiveBoris)
            sim, _ = tube_sim(n, mk(TUBE_RES_C))
            st = runstats!(sim, tmax)
            f = fields(sim, TUBE_FIELDS)
            prof[(n, modename(mk(TUBE_RES_C)))] = f
            push!(rows, [n, modename(mk(TUBE_RES_C)), st.steps, mad(f[1], fref[1]), mad(f[4], fref[4]), mad(f[3], fref[3])])
            push!(out, f)
        end
        if n == maximum(ns)
            x = cellx(ref)
            writetable("tube_res/profiles_n$n.txt", ("x", "rho_i", "by_i", "rho_g", "by_g", "rho_a", "by_a"),
                       [(x[i], out[1][1][i], out[1][3][i], out[2][1][i], out[2][3][i], out[3][1][i], out[3][3][i])
                        for i in eachindex(x)]; note="c_B0 = $(TUBE_RES_C)")
        end
    end
    # each scheme against its own finest solution, restricted to the coarser grid (self-convergence)
    N = maximum(ns)
    for r in rows
        n, scheme = r[1], r[2]
        fine, f = prof[(N, scheme)], prof[(n, scheme)]
        append!(r, (mad(f[k], restrict(fine[k], N ÷ n)) for k in (1, 4, 3)))
    end
    writetable("tube_res/table.txt", ("n", "scheme", "steps", "d_rho", "d_p", "d_by", "e_rho", "e_p", "e_by"), Tuple.(rows);
               note="Brio-Wu, c_B0 = $(TUBE_RES_C); d: mean absolute difference from ideal MHD on the same grid; e: from the same scheme at $N cells, restricted to this grid")
end

# --- Orszag-Tang (MMT19) ------------------------------------------------------------------------------

function vortex_fields(sim)
    rho, vx, vy, p, bx, by = fields(sim, (:density, :vx, :vy, :pressure, :bx, :by))
    return rho, sqrt.(vx .^ 2 .+ vy .^ 2), p, sqrt.(bx .^ 2 .+ by .^ 2)
end
total_energy(sim) = sum(view(sim.U, 5, interior(sim)...)) * prod(sim.grid.dx[d] for d in 1:3 if sim.grid.active[d])

# The ideal signal speed |u| + c_f of every cell (c_f the perpendicular fast speed, the largest in
# 2D with B in the plane) after each step, the last three kept with their steps: gamma_A of a step is
# chosen from the state before it, so the speed of the last full step is that of the step before.
function speed_tracker()
    buf = Any[]
    each(s) = begin
        rho, p = field(s, :density)[1], field(s, :pressure)[1]
        u2 = field(s, :vx)[1] .^ 2 .+ field(s, :vy)[1] .^ 2
        b2 = field(s, :bx)[1] .^ 2 .+ field(s, :by)[1] .^ 2
        push!(buf, (sqrt.(u2) .+ sqrt.((5 / 3) .* p ./ rho .+ b2 ./ rho), s.dt))
        length(buf) > 3 && popfirst!(buf)
    end
    # the speed field the last full step chose its inertia from, and that step's budget C h / dt
    function at_last_full(sim)
        full = buf[3][2] >= 0.999 * buf[2][2] ? 3 : 2
        return buf[full-1][1], sim.cfl * sim.grid.dx[1] / buf[full][2]
    end
    return each, at_last_full
end

function section_vortex()
    n = res(128)
    ref, tmax = orszag_tang_mmt19(; n, boris=IDEAL, BASE...)
    E0 = total_energy(ref)
    each, last_full = speed_tracker()
    sref = runstats!(ref, tmax; each)
    fref = vortex_fields(ref)
    rows = Any[("-", "ideal", sref.steps, 0.0, 0.0, 0.0, 0.0, total_energy(ref) / E0 - 1, sref.pmin, 0.0, 1.0, nrepaired(ref))]
    planes = Dict{String,Any}("c1_ideal" => (fref[1], ones(size(fref[1])), fref[4], last_full(ref)...))
    # 0.1 and 0.01 test stability far below the flow speed: |u| starts at up to sqrt(2), 141 c_B0 at 0.01
    for c in (10.0, 2.0, 1.0, 0.5, 0.1, 0.01), mk in (GlobalBoris, AdaptiveBoris)
        sim, _ = orszag_tang_mmt19(; n, boris=mk(c), BASE...)
        each, last_full = speed_tracker()
        st = runstats!(sim, tmax; each)
        f = vortex_fields(sim)
        push!(rows, (c, modename(mk(c)), st.steps, map(mad, f, fref)..., total_energy(sim) / E0 - 1, st.pmin, st.frac, st.gmax, nrepaired(sim)))
        # planes for the figures: both modes at c_B0 = 10, 1, 0.1 and 0.01
        cname = isinteger(c) ? string(Int(c)) : replace(string(c), "." => "p")
        c in (10.0, 1.0, 0.1, 0.01) && (planes["c$(cname)_$(modename(mk(c)))"] = (f[1], st.gfull, f[4], last_full(sim)...))
    end
    writetable("vortex/table.txt", ("c_B0", "scheme", "steps", "d_rho", "d_speed", "d_p", "d_B", "E_over_E0_minus_1",
                                    "p_min", "corrected", "max_gamma_A", "repairs"), rows;
               note="Orszag-Tang (MMT19 scaled to the unit square), $(n)^2 cells, t = 0.5; E0 = $(fmt(E0))")
    x, y = cellx(ref, 1), cellx(ref, 2)
    for (k, (rho, g, B, spd, Sstar)) in planes
        writetable("vortex/plane_$k.txt", ("x", "y", "rho", "gamma_A", "B", "u_plus_cf"),
                   [(x[i], y[j], rho[i, j, 1], g[i, j, 1], B[i, j, 1], spd[i, j, 1]) for j in eachindex(y) for i in eachindex(x)];
                   note="$k (ideal: no correction); rho and B at t = 0.5; gamma_A of the last full step, and u_plus_cf = |u| + c_f of the state it was chosen from; budget of that step S* = C h / dt = $(fmt(Sstar))")
    end
    PLOTTING && figure_vortex(x, y, planes, rows)
end

# --- the pulse -----------------------------------------------------------------------------------------

function pulse_error(sim, exact, t)
    x = cellx(sim)
    by = field(sim, :by)[1][:, 1, 1]
    d = x .< 0.5
    ex = exact.(x[d], t)
    return sum(abs, by[d] .- ex) / sum(abs, ex)
end

const PULSE_T = 0.2             # the first stage of boris_pulse: the pulse in the dense gas

function pulse_case(rho_low, b)
    sim, _, exact = boris_pulse(; n=res(256), rho_low, boris=b, BASE..., reconstruct_eint=false)
    tmax = PULSE_T
    rho0 = copy(field(sim, :density)[1])
    st = runstats!(sim, tmax)
    return (; err=pulse_error(sim, exact, tmax), st, drho=maximum(abs, field(sim, :density)[1] .- rho0),
            by=field(sim, :by)[1][:, 1, 1], x=cellx(sim), exact=exact.(cellx(sim), tmax))
end

function section_pulse(modes=(GlobalBoris, AdaptiveBoris); dir="pulse", cs=(4.0, 2.0), rhos=(1e-2, 1e-4, 1e-6))
    rows = []
    prof = Dict{String,Any}()
    for rl in rhos
        r = pulse_case(rl, IDEAL)
        push!(rows, (rl, "-", "ideal", r.err, r.st.steps, r.st.gmax, r.drho, r.st.wall))
        rl == 1e-4 && (prof["ideal"] = r)
        for c in cs, mk in modes
            r = pulse_case(rl, mk(c))
            push!(rows, (rl, c, modename(mk(c)), r.err, r.st.steps, r.st.gmax, r.drho, r.st.wall))
            (rl == 1e-4 && c == 2.0) && (prof[modename(mk(c))] = r)
        end
    end
    writetable("$dir/table.txt", ("rho_low", "c_B0", "scheme", "L1_rel_by_dense", "steps", "max_gamma_A", "max_drho", "wall_s"), rows;
               note="pulse: 256 cells per unit length on [0, 3], outflow, pressure reconstructed, t = 0.2; error of b_y in the dense region against the ideal pulse moved at v_A = 1")
    ks = [k for k in ("ideal", "global", "rempel", "adaptive") if haskey(prof, k)]
    x = prof["ideal"].x
    writetable("$dir/profiles_rl1e-4_c2.txt", ("x", "exact", ("by_" * k for k in ks)...),
               [(x[i], prof["ideal"].exact[i], (prof[k].by[i] for k in ks)...) for i in eachindex(x)])
    PLOTTING && dir == "pulse" && figure_pulse(prof, rows)
end

# --- the coronal loop ------------------------------------------------------------------------------------

boris_energy(sim) = begin
    I = interior(sim)
    U = view(sim.U, :, I...)
    rho = U[1, :, :, :]
    ke = (U[2, :, :, :] .^ 2 .+ U[3, :, :, :] .^ 2 .+ U[4, :, :, :] .^ 2) ./ (2 .* rho)
    rA = Honghu.has_boris(sim) ? sim.mw.rhoA[1, I...] : zeros(size(rho))
    sum(U[5, :, :, :] .+ rA ./ rho .* ke) * prod(sim.grid.dx)
end
kinetic_energy(sim) = begin
    U = view(sim.U, :, interior(sim)...)
    sum((U[2, :, :, :] .^ 2 .+ U[3, :, :, :] .^ 2 .+ U[4, :, :, :] .^ 2) ./ (2 .* U[1, :, :, :])) * prod(sim.grid.dx)
end

# The x-z plane through the axis (y = 1/2): u_phi = (X v_y - Y v_x)/r, B_perp, u_z, rho, gamma_A.
function loop_plane(sim, g)
    j = sim.grid.n[2] ÷ 2 + 1
    x, z = cellx(sim, 1), cellx(sim, 3)
    y = cellx(sim, 2)[j]
    rho, vx, vy, vz, bx, by = fields(sim, (:density, :vx, :vy, :vz, :bx, :by))
    X = x .- 0.5
    Y = y - 0.5
    r = sqrt.(X .^ 2 .+ Y^2)
    uphi = [(X[i] * vy[i, j, k] - Y * vx[i, j, k]) / r[i] for i in eachindex(x), k in eachindex(z)]
    bperp = [sqrt(bx[i, j, k]^2 + by[i, j, k]^2) for i in eachindex(x), k in eachindex(z)]
    return (; x, z, uphi, bperp, uz=vz[:, j, :], rho=rho[:, j, :], g=g[:, j, :])
end

function loop_case(rho_c, b, tmax; n=res(64))
    sim, _ = coronal_loop(; n, rho_c, boris=b, BASE...)
    E0, K0 = total_energy(sim), kinetic_energy(sim)
    series = Any[]
    # E_B after the first step and after every step, for the change up to the last full step
    EB1, EB, dts = Ref(NaN), [NaN, NaN], [0.0, 0.0]
    each(s) = begin
        e = boris_energy(s)
        s.step == 1 && (EB1[] = e)
        EB .= (EB[2], e)
        dts .= (dts[2], s.dt)
        (s.step % (QUICK ? 1 : 5) == 0 || s.t >= tmax) &&
            push!(series, (s.t, values(loop_measures(s))..., total_energy(s), e, s.dt, mean(gamma_A(s))))
    end
    st = runstats!(sim, tmax; each)
    EBfull = dts[2] >= 0.999 * dts[1] ? EB[2] : EB[1]                   # the last step is shortened to reach tmax
    return (; sim, st, series, E0, K0, dEB=EBfull - EB1[], plane=loop_plane(sim, st.gfull))
end

# The largest |q - q_ideal| over the run, in units of the largest |q_ideal|, with the ideal series
# interpolated to the times of the run; only rows with t <= tcut.
function series_diff(s, ref, col; tcut=Inf)
    ti, qi = [r[1] for r in ref], [r[col] for r in ref]
    interp(t) = (k = clamp(searchsortedlast(ti, t), 1, length(ti) - 1);
                 w = (t - ti[k]) / (ti[k+1] - ti[k]); (1 - w) * qi[k] + w * qi[k+1])
    rows = [r for r in s if r[1] <= tcut && r[1] >= ti[1]]
    return maximum(abs(r[col] - interp(r[1])) for r in rows) / maximum(abs, qi[ti .<= tcut])
end

function region_l1(q, qi, mask)
    return sum(abs, q[mask] .- qi[mask]) / sum(abs, qi[mask])
end

function section_loop()
    tmax = QUICK ? 0.1 : 1.0
    rows = []
    for (rho_c, cs) in ((1e-2, (2.0, 4.0, 8.0, 30.0)), (1e-3, (2.0, 4.0)))
        ref = loop_case(rho_c, IDEAL, tmax)
        dist = [min(abs(z), abs(1 - z), abs(z - 0.5)) for x in ref.plane.x, z in ref.plane.z]
        layers, corona = dist .< 0.1, dist .> 0.1
        push!(rows, (rho_c, "-", "ideal", ref.st.steps, zeros(7)..., 0.0, 0.0, ref.st.wall))
        writetable("loop/series_rc$(rho_c)_ideal.txt", ("t", "L_A", "L_B", "E_perp", "E", "E_B", "dt", "mean_gamma_A"), ref.series;
                   digits=15)
        for c in cs, mk in (GlobalBoris, AdaptiveBoris)
            r = loop_case(rho_c, mk(c), tmax)
            push!(rows, (rho_c, c, modename(mk(c)), r.st.steps,
                         series_diff(r.series, ref.series, 2), series_diff(r.series, ref.series, 3),
                         series_diff(r.series, ref.series, 4), series_diff(r.series, ref.series, 2; tcut=0.25 * tmax),
                         region_l1(r.plane.uphi, ref.plane.uphi, layers), region_l1(r.plane.bperp, ref.plane.bperp, corona),
                         region_l1(r.plane.uz, ref.plane.uz, corona), r.dEB / r.K0, r.st.frac, r.st.wall))
            writetable("loop/series_rc$(rho_c)_c$(c)_$(modename(mk(c))).txt",
                       ("t", "L_A", "L_B", "E_perp", "E", "E_B", "dt", "mean_gamma_A"), r.series; digits=15)
            if rho_c == 1e-2 && c == 4.0
                p = r.plane
                writetable("loop/plane_rc0.01_c4_$(modename(mk(c))).txt", ("x", "z", "u_phi", "B_perp", "u_z", "rho", "gamma_A"),
                           [(p.x[i], p.z[k], p.uphi[i, k], p.bperp[i, k], p.uz[i, k], p.rho[i, k], p.g[i, k])
                            for k in eachindex(p.z) for i in eachindex(p.x)])
            end
        end
        p = ref.plane
        writetable("loop/plane_rc$(rho_c)_ideal.txt", ("x", "z", "u_phi", "B_perp", "u_z", "rho"),
                   [(p.x[i], p.z[k], p.uphi[i, k], p.bperp[i, k], p.uz[i, k], p.rho[i, k]) for k in eachindex(p.z) for i in eachindex(p.x)])
    end
    writetable("loop/table.txt", ("rho_c", "c_B0", "scheme", "steps", "dL_A", "dL_B", "dE_perp", "dL_A_early", "uphi_layers",
                                  "Bperp_corona", "uz_corona", "dE_B_over_Ekin0", "corrected", "wall_s"), rows;
               note="coronal loop, $(res(64))^3 cells, to t = $tmax; dL, dE_perp: largest difference over the run in units of the largest ideal value (early: t <= tmax/4); plane: relative L1 at the end on the x-z plane through the axis; dE_B from the end of the first step to the end of the last full step; series every 5 steps")
end

# --- the pulse at the contact: a jump of the inertia ---------------------------------------------------------

function jump_measure(sim, kind, u0, t, gfull)
    x = cellx(sim)
    gl = gfull[:, 1, 1]
    xc = 0.5 + u0 * t
    g1 = median(gl[(x .> 0.1) .& (x .< xc - 0.1)])
    g2 = median(gl[x .> xc + 0.1])
    ex = jump_exact(; kind, u0, g1, g2)
    q = kind === :fast ? (field(sim, :vx)[1][:, 1, 1] .- u0) ./ 1e-6 : field(sim, :by)[1][:, 1, 1] ./ 1e-6
    qinc = kind === :fast ? ex.l1p : 1.0
    area_inc = qinc * 0.03 * sqrt(2pi)
    dx = x[2] - x[1]
    left, right = x .< xc, x .> xc
    ir, it = argmax(abs.(q .* left)), argmax(abs.(q .* right))
    t1 = (0.5 - 0.15) / (ex.l1p - u0)                  # the pulse, from x0 = 0.15, meets the contact
    xr_ex, xt_ex = 0.5 + u0 * t1 + ex.l1m * (t - t1), 0.5 + u0 * t1 + ex.l2p * (t - t1)
    # the exact profile: the two pulses, with the widths changed by the speeds
    wr, wt = ex.R_area / ex.R, ex.T_area / ex.T
    qex = [xi < xc ? ex.R * exp(-0.5 * ((xi - xr_ex) / (0.03 * wr))^2) : ex.T * exp(-0.5 * ((xi - xt_ex) / (0.03 * wt))^2)
           for xi in x] .* qinc
    return (; g1, g2, R=ex.R, R_peak=q[ir] / qinc, R_area=sum(q[left .& (x .> xc - 0.6)]) * dx / area_inc,
            R_area_ex=ex.R_area, T=ex.T, T_peak=q[it] / qinc, T_area=sum(q[right]) * dx / area_inc,
            T_area_ex=ex.T_area, dxr=x[ir] - xr_ex, dxt=x[it] - xt_ex, x, q, qex)
end

function section_jump()
    rows = []
    prof = Dict{String,Any}()
    for (kind, u0) in ((:alfven, 0.0), (:fast, 0.0), (:alfven, 1.5)), n in res.((128, 256, 512, 1024)),
        b in (IDEAL, GlobalBoris(2.0), AdaptiveBoris(2.0)), solver in (HLLD(), LLFMHD())
        b === IDEAL && (n > res(256) || solver isa LLFMHD) && continue
        sim, tmax, _ = boris_pulse(; n, kind, U0=u0, rho_low=1e-2, boris=b, BASE..., riemann=solver, reconstruct_eint=false)
        st = runstats!(sim, tmax)
        m = jump_measure(sim, kind, u0, tmax, st.gfull)
        push!(rows, (kind, u0, n, modename(b), nameof(typeof(solver)), m.g1, m.g2, m.R, m.R_peak, m.R_area, m.R_area_ex,
                     m.T, m.T_peak, m.T_area, m.T_area_ex, m.dxr, m.dxt, st.steps))
        (kind, u0, n) == (:alfven, 0.0, res(256)) && solver isa HLLD && (prof[modename(b)] = m)
    end
    ks = ("ideal", "global", "adaptive")
    x = prof["ideal"].x
    writetable("jump/profiles_alfven_n256.txt", ("x", ("$(p)_$k" for k in ks for p in ("by", "exact"))...),
               [(x[i], (v for k in ks for v in (prof[k].q[i], prof[k].qex[i]))...) for i in eachindex(x)];
               note="Alfven pulse at rest, 256 cells per unit length, HLLD, c_B0 = 2, at tmax; b_y / 1e-6 and the exact solution of each scheme's linearized system")
    writetable("jump/table.txt", ("wave", "u0", "n_per_unit", "mode", "solver", "gamma_A_dense", "gamma_A_light", "R_exact", "R_peak",
                                  "R_area", "R_area_exact", "T_exact", "T_peak", "T_area", "T_area_exact", "x_r_minus_exact",
                                  "x_t_minus_exact", "steps"), rows;
               note="the pulse of pulse/ at the contact (rho 1 -> 0.01), its second stage, to tmax; c_B0 = 2; exact: linearized time-weighted system with [v] = [b] = 0 at the contact")
    PLOTTING && figure_jump(prof)
end

# --- the stratified layer -------------------------------------------------------------------------------------

# The energy budget of the layer between the faces x1 = 1 and x2 = 13 (Quokka's computeStratSums), per unit area.
function strat_sums(sim, i1, i2, kind=:alfven)
    gam = 5 / 3
    I = interior(sim)
    j, k = I[2][1], I[3][1]
    E = EB = Eint = F1 = F2 = M1 = M2 = Fup = Fdn = 0.0
    dx = sim.grid.dx[1]
    for (ic, i) in enumerate(I[1])
        rho = sim.U[1, i, j, k]
        ux, uy, uz = sim.U[2, i, j, k] / rho, sim.U[3, i, j, k] / rho, sim.U[4, i, j, k] / rho
        Et = sim.U[5, i, j, k]
        bx = Honghu.cell_centred_field(sim.B, 1, i, j, k)
        by, bz = sim.B.b[2][1, i, j, k], sim.B.b[3][1, i, j, k]
        ek = rho * (ux^2 + uy^2 + uz^2) / 2
        em = (bx^2 + by^2 + bz^2) / 2
        P = (gam - 1) * (Et - ek - em)
        g = Honghu.has_boris(sim) ? 1 + sim.mw.rhoA[1, i, j, k] / rho : 1.0
        flux = (Et + P + em) * ux - bx * (ux * bx + uy * by + uz * bz)
        if i1 <= ic < i2
            E += Et * dx
            EB += (Et + (g - 1) * ek) * dx
            Eint += (Et - ek - em) * dx
        end
        (ic == i1 - 1 || ic == i1) && (F1 += flux / 2; M1 += rho * ux / 2)
        (ic == i2 - 1 || ic == i2) && (F2 += flux / 2; M2 += rho * ux / 2)
        if ic == i1 - 1 || ic == i1                                     # the face: the two cells' fluxes, averaged
            fu, fd = strat_characteristic((rho, g * rho, ux, uy, uz, bx, by, bz, P), kind)
            Fup += fu / 2
            Fdn += fd / 2
        end
    end
    return (; E, EB, Eint, F1, F2, M1, M2, Fup, Fdn)
end

"""
The upward and downward energy fluxes at the lower face of the layer, where the gas is uniform
(rho = 1, v_A = 1): the Alfven runs split the transverse Poynting flux -B_x u.b into the Elsasser
parts w = u -/+ b/sqrt(rho'), rho' = rho + rho_A, each with flux B_x sqrt(rho') w^2/4; the slow
runs split the acoustic flux dp u into w = u +/- dp/Z, Z = sqrt(gamma p rho'), each Z w^2/4. Exact
for linear waves, with F_up - F_down the net flux.
"""
function strat_characteristic(f, kind)
    rho, rhoe, ux, uy, uz, bx, by, bz, P = f
    gam = 5 / 3
    if kind === :alfven
        s = sqrt(rhoe)
        wu = (uy - by / s)^2 + (uz - bz / s)^2
        wd = (uy + by / s)^2 + (uz + bz / s)^2
        return bx * s * wu / 4, bx * s * wd / 4
    else
        Z = sqrt(gam * P * rhoe)
        dp = P - 0.5^2 / gam                                            # the background, c_s = 0.5
        return Z * (ux + dp / Z)^2 / 4, Z * (ux - dp / Z)^2 / 4
    end
end

# the speed of every cell of the layer, and its inertia (zero without a correction)
strat_u2(sim, r) = [sum(abs2, view(sim.U, 2:4, i, 1, 1)) / sim.U[1, i, 1, 1]^2 for i in r]
strat_rhoA(sim, r) = Honghu.has_boris(sim) ? sim.mw.rhoA[1, r, 1, 1] : zeros(length(r))

function strat_case(kind, amplitude, b)
    sim, tmax, after! = stratified_layer(; kind, amplitude, n=res(480), boris=b, BASE..., reconstruct_eint=false)
    P = kind === :alfven ? 1.0 : 2.0
    QUICK && (tmax = 3P)
    nav = QUICK ? 1 : 10                                                # periods averaged over at the end
    dx = sim.grid.dx[1]
    i1, i2 = round(Int, 1.0 / dx) + 1, round(Int, 13.0 / dx) + 1      # the first cell above each face (1-based)
    layer = interior(sim)[1][i1:i2-1]
    s0 = strat_sums(sim, i1, i2, kind)
    rows = Any[(0.0, 0.0, s0.EB, s0.Eint, 0.0, 0.0, 0.0, 0.0, s0.F1, s0.F2, s0.M1, s0.M2)]
    acc = [0.0, 0.0, 0.0, 0.0]                                          # intF1, intF2, intM1, intM2
    # the time integrals of the upward and downward fluxes at the lower face, and the work of the
    # resets: rho_A changes at the start of each step, with the velocity at the end of the last
    # one, by sum(u^2 delta rho_A / 2) (paper Eq. tw_energy_source)
    ud, lastud, UD = [0.0, 0.0], [s0.Fup, s0.Fdn], [(0.0, 0.0)]
    u2, rA, wres, WR = strat_u2(sim, layer), strat_rhoA(sim, layer), 0.0, [0.0]
    # profiles over the averaging window: the rms of the driven velocity (transverse for the Alfven
    # wave, along x for the slow one) and the mean gamma_A of every cell
    cells = interior(sim)[1]
    rho0 = sim.U[1, cells, 1, 1]
    tw0 = tmax - nav * P
    vsum, gsum, tsum = zeros(length(cells)), zeros(length(cells)), Ref(0.0)
    each(s) = begin
        if s.t > tw0
            v2 = kind === :alfven ? (s.U[3, cells, 1, 1] .^ 2 .+ s.U[4, cells, 1, 1] .^ 2) : s.U[2, cells, 1, 1] .^ 2
            vsum .+= s.dt .* v2 ./ s.U[1, cells, 1, 1] .^ 2
            gsum .+= s.dt .* (Honghu.has_boris(s) ? 1 .+ s.mw.rhoA[1, cells, 1, 1] ./ s.U[1, cells, 1, 1] : ones(length(cells)))
            tsum[] += s.dt
        end
        r = strat_sums(s, i1, i2, kind)
        last = rows[end]
        h = s.t - last[1]
        acc .+= h .* ([r.F1, r.F2, r.M1, r.M2] .+ [last[9], last[10], last[11], last[12]]) ./ 2
        push!(rows, (s.t, s.dt, r.EB, r.Eint, acc..., r.F1, r.F2, r.M1, r.M2))
        ud .+= h .* ([r.Fup, r.Fdn] .+ lastud) ./ 2
        lastud .= (r.Fup, r.Fdn)
        push!(UD, (ud[1], ud[2]))
        rAn = strat_rhoA(s, layer)
        wres += sum(u2 .* (rAn .- rA)) / 2 * dx
        rA, u2 = rAn, strat_u2(s, layer)
        push!(WR, wres)
    end
    st = runstats!(sim, tmax; after=after!, each)
    # averages over the last periods, and the budget at the last full step
    t = [r[1] for r in rows]
    t0 = t[end] - nav * P
    at(v, tt) = (k = clamp(searchsortedlast(t, tt), 1, length(t) - 1); w = (tt - t[k]) / (t[k+1] - t[k]);
                 (1 - w) * v[k] + w * v[k+1])
    avg(v) = (v[end] - at(v, t0)) / (t[end] - t0)
    col(c) = [r[c] for r in rows]
    F1, F2, m1, m2 = avg(col(5)), avg(col(6)), avg(col(7)), avg(col(8))
    Fu, Fd = avg(first.(UD)), avg(last.(UD))
    gam = 5 / 3
    P0 = (kind === :alfven ? 0.1 : 0.5)^2 / gam
    rho_at(x) = 10.0^(-4 * clamp((x - 2) / 9.375, 0, 1)^3 * (clamp((x - 2) / 9.375, 0, 1) * (6 * clamp((x - 2) / 9.375, 0, 1) - 15) + 10))
    h1, h2 = gam / (gam - 1) * P0 / rho_at(1.0), gam / (gam - 1) * P0 / rho_at(13.0)
    net1, net2 = F1 - h1 * m1, F2 - h2 * m2
    # R and T against the incident flux; net1/Fu checks the split (it is 1 - R for a clean split)
    R, T, split = Fd / Fu, net2 / Fu, net1 / Fu
    Eint_gain = (rows[end][4] - rows[1][4]) + h2 * rows[end][8] - h1 * rows[end][7]
    kf = rows[end][2] >= 0.999 * rows[end-1][2] ? length(rows) : length(rows) - 1
    resid = (rows[kf][3] - rows[1][3]) - (rows[kf][5] - rows[kf][6]) - WR[kf]
    injected = rows[end][5]
    return (; R, T, split, net_ratio=net2 / net1, Eint_gain=Eint_gain / injected, reset=WR[kf] / rows[kf][5],
            resid=resid / rows[kf][5], steps=st.steps, st, rows,
            x=cellx(sim), rho0, urms=sqrt.(vsum ./ tsum[]), gmean=gsum ./ tsum[])
end

function section_strat()
    out = []
    prof = Dict{Any,Any}()
    for (kind, A) in ((:alfven, 1e-3), (:alfven, 0.1), (:slow, 1e-3), (:slow, 0.1)),
        b in (IDEAL, GlobalBoris(2.0), GlobalBoris(8.0), AdaptiveBoris(2.0), AdaptiveBoris(8.0))
        r = strat_case(kind, A, b)
        prof[(kind, A, modename(b) * (isinf(b.c) ? "" : string(Int(b.c))))] = r
        push!(out, (kind, A, modename(b), isinf(b.c) ? "-" : b.c, r.R, r.T, r.split, r.net_ratio, r.Eint_gain, r.reset,
                    r.resid, r.steps, r.st.frac, r.st.wall))
    end
    writetable("strat/table.txt", ("wave", "amplitude", "mode", "c_B0", "R", "T", "net_bottom_over_incident", "net_top_over_net_bottom",
                                   "Eint_gain_over_injected", "reset_work_over_injected", "E_B_residual_over_injected",
                                   "steps", "corrected", "wall_s"), out;
               note="layer stratified in v_A (1 -> 100), 480 cells on [0, 15], driven below x = 0.125, sponge above 13.5; budget between x = 1 and 13; fluxes averaged over the last 10 periods; R, T: downward flux at x = 1 and net flux at x = 13 over the upward flux at x = 1 (characteristic split, uniform gas); Eint_gain: internal-energy change plus the background enthalpy carried through the faces; reset_work: sum(u^2 delta rho_A / 2) in the layer; E_B residual after the fluxes and the reset work")
    # profiles of the small-amplitude runs, for the paper's figure
    modes = ("ideal", "global2", "global8", "adaptive2", "adaptive8")
    for kind in (:alfven, :slow)
        rs = [prof[(kind, 1e-3, m)] for m in modes]
        x, rho0 = rs[1].x, rs[1].rho0
        writetable("strat/profiles_$(kind)_1e-3.txt",
                   ("x", "rho0", "vA0", ("urms_" * m for m in modes)..., ("gamma_" * m for m in modes)...),
                   [(x[i], rho0[i], 1 / sqrt(rho0[i]), (r.urms[i] for r in rs)..., (r.gmean[i] for r in rs)...) for i in eachindex(x)];
                   note="$(kind) wave, A = 1e-3: background density and Alfven speed (B = 1); rms of the driven velocity and mean gamma_A over the last $(QUICK ? 1 : 10) periods")
    end
end

# --- standing waves: the energy of a re-chosen rho_A ------------------------------------------------------------

function standing_case(kind, amp, b; fixed_S=nothing, step_ratio=nothing)
    sim, _, _ = boris_wave(; n=res(128), kind, u0=0.0, vA=1.0, cs=0.5, amplitude=amp, standing=true, boris=b, BASE...)
    # step_ratio: a fixed step that fraction of the run's own initial step (dt_B of the rule; ideal MHD: its own)
    step_ratio === nothing || (fixed_S = 0.3 * sim.grid.dx[1] / (step_ratio * timestep(sim)))
    ck = kind === :fast ? sqrt(0.25 + 1.0) : 1.0
    gb = isinf(b.c) ? 1.0 : Honghu.base_gamma(b, 1.0, 1.0)          # the adaptive runs sit near the floor
    lam = last(Honghu.boris_speeds(0.0, ck, gb))
    tmax = (QUICK ? 5 : 50) / lam
    gam = 5 / 3
    Ebg = (0.25 / gam) / (gam - 1) + 0.5                                # p0/(gamma - 1) + B0^2/2, per unit length
    E0 = total_energy(sim)
    Ew = E0 - Ebg
    # the energy of the waves about the background (rho0 = 1, |B0| = 1, p0): kinetic with the extra
    # inertia, magnetic, and adiabatic compression p0 (rho^gamma - 1)/(gamma - 1); the rest of E_B
    # above the background is heat. The linear eigenmode is not isentropic at second order, so both
    # are reported as changes, in units of the initial wave energy W0 (W0 = E_w for the Alfven wave).
    p0 = 0.25 / gam
    function wave_energy(s)
        f(n) = field(s, n)[1]
        rho = f(:density)
        rA = Honghu.has_boris(s) ? s.mw.rhoA[1, interior(s)...] : zeros(size(rho))
        e = 0.5 .* (rho .+ rA) .* (f(:vx) .^ 2 .+ f(:vy) .^ 2 .+ f(:vz) .^ 2) .+
            0.5 .* (f(:bx) .^ 2 .+ f(:by) .^ 2 .+ f(:bz) .^ 2 .- 1) .+ p0 .* (rho .^ gam .- 1) ./ (gam - 1)
        return sum(e) * prod(s.grid.dx[d] for d in 1:3 if s.grid.active[d])
    end
    W0 = wave_energy(sim)
    Q0 = E0 - Ebg - W0
    # the switching of the correction: how often each cell changes between rho_A = 0 and > 0; and the
    # cycles of the wave, from the sign changes of its velocity projected on the first Fourier mode
    x = cellx(sim)
    vname = kind === :fast ? :vx : :vy
    nc = length(x)
    corr, nsw, nswp, ever = falses(nc), zeros(Int, nc), zeros(Int, nc), falses(nc)
    proj = ComplexF64[]
    EB, W = Float64[], Float64[]
    rec = s -> begin
        push!(EB, boris_energy(s))
        push!(W, wave_energy(s))
        c = Honghu.has_boris(s) ? vec(s.mw.rhoA[1, interior(s)...]) .> 0 : falses(nc)
        nswp .= nsw
        length(EB) > 1 && (nsw .+= c .!= corr)
        corr .= c
        ever .|= c
        push!(proj, sum(vec(field(s, vname)[1]) .* cis.(-2pi .* x)))
    end
    viol, ratio = 0, 0.0
    if fixed_S === nothing
        runstats!(sim, tmax; each=rec)
        EB, W, proj = EB[1:end-1], W[1:end-1], proj[1:end-1]            # the shortened last step is left out
        nsw .= nswp
    else
        # a fixed step, as when other physics sets it; the step of the rule, dt_B, is checked before each step
        dt = 0.3 * sim.grid.dx[1] / fixed_S
        for _ in 1:round(Int, tmax / dt)
            dtB = timestep(sim)
            viol += dt > dtB
            ratio = max(ratio, dt / dtB)
            step!(sim, dt)
            rec(sim)
        end
    end
    ref = proj[argmax(abs.(proj))]
    sg = sign.(real.(proj .* conj(ref)))
    cycles = count(sg[2:end] .* sg[1:end-1] .< 0) / 2
    d = (EB .- EB[1]) ./ Ew
    nominal = tmax * lam
    return (; end_=d[end], maxabs=maximum(abs, d), E_drift=(total_energy(sim) - E0) / Ew,
            heat=(EB[end] - Ebg - W[end] - Q0) / W0, wave=W[end] / W0, steps=sim.step,
            never=count(.!ever), switches=sum(nsw) / nc / nominal, cycles, viol, ratio)
end

function section_standing()
    rows = []
    for (kind, amp) in ((:fast, 0.01), (:alfven, 0.1)), b in (IDEAL, (mk(c) for c in (2.0, 1.0, 0.5) for mk in (GlobalBoris, AdaptiveBoris))...)
        r = standing_case(kind, amp, b)
        push!(rows, ("cfl_step", kind, amp, modename(b), isinf(b.c) ? "-" : b.c, r.end_, r.maxabs, r.E_drift, r.heat, r.wave,
                     r.never, r.switches, r.cycles, r.viol, r.ratio, r.steps))
    end
    for (kind, amp, S) in ((:alfven, 0.2, 1.25), (:fast, 0.05, 1.15)), b in (IDEAL, GlobalBoris(1.5), AdaptiveBoris(1.5))
        r = standing_case(kind, amp, b; fixed_S=S)
        push!(rows, ("fixed_step_S$S", kind, amp, modename(b), isinf(b.c) ? "-" : b.c, r.end_, r.maxabs, r.E_drift, r.heat, r.wave,
                     r.never, r.switches, r.cycles, r.viol, r.ratio, r.steps))
    end
    # the waves and c_B0 of the Courant-step rows, at a fixed step of half the initial dt_B, as when other physics sets it
    for (kind, amp) in ((:fast, 0.01), (:alfven, 0.1)), b in (IDEAL, (mk(c) for c in (2.0, 1.0, 0.5) for mk in (GlobalBoris, AdaptiveBoris))...)
        r = standing_case(kind, amp, b; step_ratio=0.5)
        push!(rows, ("half_step", kind, amp, modename(b), isinf(b.c) ? "-" : b.c, r.end_, r.maxabs, r.E_drift, r.heat, r.wave,
                     r.never, r.switches, r.cycles, r.viol, r.ratio, r.steps))
    end
    writetable("standing/table.txt", ("step", "wave", "amplitude", "mode", "c_B0", "dE_B_end_over_Ew", "max_abs_dE_B_over_Ew",
                                      "dE_over_Ew", "dheat_over_W0", "wave_over_W0", "cells_never_corrected",
                                      "switches_per_cell_per_period", "cycles", "steps_above_dt_B", "max_dt_over_dt_B", "steps"), rows;
               note="standing wave in a uniform medium (rho = 1, B0 = 1, c_s = 0.5), 128 cells, 50 periods; E_B relative to its value after step 1, in units of the wave energy; wave: kinetic (with rho_A), magnetic and adiabatic compression energy about the background, over its initial value W0 (W0 = E_w for the Alfven wave, 1.25 E_w for the fast wave); dheat: the change of the rest of E_B, over W0; both at the last full step; periods are those of the floor speed (nominal); switches: changes between rho_A = 0 and > 0, per cell and nominal period; cycles: measured, from the first Fourier mode of the velocity; dt_B: the step of the rule (fixed-step runs)")
end

# --- comparison with Rempel's sharpened form ---------------------------------------------------------------------

function section_rempel()
    section_pulse((GlobalBoris, RempelBoris, AdaptiveBoris); dir="rempel/pulse", cs=(4.0, 2.0), rhos=(1e-2, 1e-4))
    rows = []
    ref, tmax = tube_sim(res(256), IDEAL)
    runstats!(ref, tmax)
    fref = fields(ref, TUBE_FIELDS)
    for c in (3.0, 2.0, 1.0), mk in (GlobalBoris, RempelBoris, AdaptiveBoris)
        sim, _ = tube_sim(res(256), mk(c))
        st = runstats!(sim, tmax)
        push!(rows, (c, modename(mk(c)), st.steps, map(mad, fields(sim, TUBE_FIELDS), fref)..., st.frac, st.gmean))
    end
    writetable("rempel/tube_table.txt", ("c_B0", "scheme", "steps", "d_rho", "d_ux", "d_by", "d_p", "corrected", "mean_gamma_A"), rows;
               note="Brio-Wu as in tube/; ideal steps: $(ref.step)")
end

"""
The cost of a given accuracy in the coronal loop: at 32^3, for corona densities 1e-2, 1e-3 and 1e-4
(v_A = 10, 31.6 and 100), ideal MHD and the two corrections at c_B0 = 2, 4, 8 and 16. Once v_A >> c_B0
the error of a correction is set by c_B0, while the step of ideal MHD is set by the corona.
"""
function section_loop_sweep()
    tmax = QUICK ? 0.1 : 1.0
    n = res(32)
    rows = []
    for rho_c in (1e-2, 1e-3, 1e-4)
        ref = loop_case(rho_c, IDEAL, tmax; n)
        push!(rows, (rho_c, "-", "ideal", ref.st.steps, 0.0, 0.0, 0.0, 0.0, 0.0, ref.st.wall))
        for c in (2.0, 4.0, 8.0, 16.0), mk in (GlobalBoris, AdaptiveBoris)
            r = loop_case(rho_c, mk(c), tmax; n)
            push!(rows, (rho_c, c, modename(mk(c)), r.st.steps, series_diff(r.series, ref.series, 2),
                         series_diff(r.series, ref.series, 3), series_diff(r.series, ref.series, 4), r.dEB / r.K0,
                         r.st.frac, r.st.wall))
        end
    end
    writetable("loop_sweep/table.txt", ("rho_c", "c_B0", "scheme", "steps", "dL_A", "dL_B", "dE_perp", "dE_B_over_Ekin0",
                                        "corrected", "wall_s"), rows;
               note="coronal loop, $(n)^3 cells, to t = $tmax; dL, dE_perp: largest difference over the run in units of the largest ideal value")
    PLOTTING && figure_loop_sweep(rows)
end

# --- Figures ----------------------------------------------------------------------------------------
# Plain versions of the paper's figures, drawn with Plots from a section's data while it is in memory.
# The tables hold the same data, and the paper's styled figures are made from them. Each figure shows
# the result that the paper's figure carries; style and layout are kept simple.

const FIGSTYLE = Dict("ideal" => (color=:gray60, lw=3, ls=:solid), "global" => (color=:royalblue, lw=1.5, ls=:solid),
                      "adaptive" => (color=:orangered, lw=1.5, ls=:dash), "exact" => (color=:black, lw=1, ls=:dot))
const FIGLABEL = Dict("ideal" => "ideal MHD", "global" => "classical global", "adaptive" => "adaptive", "exact" => "exact")
margins() = (left_margin=5Plots.mm, bottom_margin=5Plots.mm)   # a function: Plots may not be loaded

"Fig. 1, Orszag-Tang vortex: the adaptive density stays close to ideal MHD at every c_B0; the classical one does not."
function figure_vortex(x, y, planes, rows)
    steps(m, c) = only(r[3] for r in rows if r[2] == m && (m == "ideal" || r[1] == c))
    z(a) = permutedims(a[:, :, 1])                                    # heatmap rows run over y
    rho_i = z(planes["c1_ideal"][1])
    clims = extrema(rho_i)
    cs = ((0.1, "0p1"), (1.0, "1"), (10.0, "10"))
    lgmax = log10(max(1e-2, maximum(maximum(planes["c$(k)_adaptive"][2]) - 1 for (_, k) in cs)))
    p = plot(layout=(4, 3), size=(1050, 1350))
    heat(i, a, title; kw...) = heatmap!(p, x, y, a; subplot=i, aspect_ratio=1, xlims=(0, 1), ylims=(0, 1), title,
                                        titlefontsize=9, kw...)
    heat(1, rho_i, "ρ, ideal MHD: $(steps("ideal", 0)) steps"; clims, c=:jet)
    for (i, col, ylab) in ((2, 4, "mean |Δρ| from ideal MHD"), (3, 8, "|E/E0 - 1|"))
        for m in ("global", "adaptive")
            rr = sort([r for r in rows if r[2] == m && r[1] >= 0.1 && r[end] == 0]; by=first)   # as the paper: no floor repairs
            plot!(p, first.(rr), [abs(r[col]) for r in rr]; subplot=i, xscale=:log10, yscale=:log10, marker=:circle,
                  label=FIGLABEL[m], xlabel="c_B0", ylabel=ylab, legend=:bottomleft, FIGSTYLE[m]...)
        end
    end
    for (j, (c, k)) in enumerate(cs)
        for (r, m) in enumerate(("global", "adaptive"))
            heat(3r + j, z(planes["c$(k)_$m"][1]), "ρ, $(m == "global" ? "classical" : m), c_B0 = $c: $(steps(m, c)) steps";
                 clims, c=:jet)
        end
        ra = z(planes["c$(k)_adaptive"][2]) .- 1
        heat(9 + j, map(v -> v > 0 ? log10(v) : NaN, ra), "log10(ρ_A/ρ), adaptive, c_B0 = $c"; clims=(-3, lgmax), c=:magma)
    end
    saveplot(p, "fig1_vortex.png")
end

"Fig. 2a, linear waves on a moving background: second-order convergence."
function figure_waves(rows)
    p = plot(; xscale=:log10, yscale=:log10, xlabel="cells", ylabel="relative L1 error", legend=:bottomleft, size=(600, 450),
             title="linear waves on a moving background, GlobalBoris(1)", margins()...)
    for (kind, mk) in ((:alfven, :circle), (:fast, :square))
        rr = filter(r -> r[1] === kind, rows)
        plot!(p, [r[2] for r in rr], [r[3] for r in rr]; marker=mk, color=:black, label="$kind wave")
    end
    n, e = rows[end][2], rows[end][3]
    plot!(p, [n / 4, n], [16e, e]; ls=:dash, color=:gray, label="second order")
    saveplot(p, "fig2a_waves.png")
end

"Fig. 2b, stability boundary: stable up to a CFL number nu S of 1 with and without the correction."
function figure_stability(rows)
    p = plot(; yscale=:log10, xlabel="CFL number ν S", ylabel="largest deviation / amplitude", legend=:topleft, size=(600, 450),
             title="fast wave with velocity noise, HLLD, PCM", margins()...)
    for integ in (:ForwardEuler, :SSPRK2), m in ("global", "ideal")
        rr = filter(r -> r[1] === integ && r[2] === :HLLD && r[3] == m, rows)
        plot!(p, [r[4] for r in rr], [max(r[5], 1e-3) for r in rr]; marker=integ === :SSPRK2 ? :square : :circle,
              color=FIGSTYLE[m].color, ls=integ === :SSPRK2 ? :solid : :dot, label="$integ, $m")
    end
    vline!(p, [1.0]; color=:black, lw=0.5, label="")
    saveplot(p, "fig2b_stability.png")
end

"Fig. 3, Brio-Wu shock tube: the adaptive profiles stay close to ideal MHD; the global ones lag."
function figure_tube(x, fref, prof; c=3.0)
    p = plot(layout=(2, 3), size=(1050, 600))
    for (i, lab) in enumerate(("ρ", "u_x", "B_y", "P"))
        for (m, f) in (("ideal", fref), ("global", prof[(c, "global")][1]), ("adaptive", prof[(c, "adaptive")][1]))
            plot!(p, x, vec(f[i]); subplot=i, label=i == 1 ? FIGLABEL[m] : "", xlabel="x", ylabel=lab, FIGSTYLE[m]...)
        end
    end
    for m in ("global", "adaptive")
        plot!(p, x, vec(prof[(c, m)][2]) .- 1; subplot=5, label="", xlabel="x", ylabel="ρ_A/ρ", FIGSTYLE[m]...)
    end
    plot!(p; subplot=6, framestyle=:none, title="Brio-Wu, c_B0 = $(Int(c)), t = 0.1")
    saveplot(p, "fig3_tube.png")
end

"Fig. 4a-c, Alfven pulse beside a low-density region: the adaptive error and steps do not depend on its v_A."
function figure_pulse(prof, rows; c=2.0)
    p = plot(layout=(1, 3), size=(1350, 430); margins()...)
    x = prof["ideal"].x
    plot!(p, x, prof["ideal"].exact ./ 1e-6; subplot=1, label=FIGLABEL["exact"], FIGSTYLE["exact"]...)
    for m in ("ideal", "global", "adaptive")
        plot!(p, x, prof[m].by ./ 1e-6; subplot=1, label=FIGLABEL[m], FIGSTYLE[m]...)
        rr = filter(r -> r[3] == m && (m == "ideal" || r[2] == c), rows)
        vA = [r[1]^-0.5 for r in rr]
        plot!(p, vA, [100r[4] for r in rr]; subplot=2, marker=:circle, label=FIGLABEL[m], FIGSTYLE[m]...)
        plot!(p, vA, [r[5] for r in rr]; subplot=3, marker=:circle, label=FIGLABEL[m], FIGSTYLE[m]...)
    end
    plot!(p; subplot=1, xlims=(0.15, 0.55), xlabel="x", ylabel="B_y / 1e-6", title="(a) ρ_low = 1e-4, c_B0 = $c, t = $PULSE_T")
    plot!(p; subplot=2, xscale=:log10, yscale=:log10, xlabel="v_A of the low-density region",
          ylabel="L1 error of B_y in the dense gas (%)", title="(b) error, c_B0 = $c")
    plot!(p; subplot=3, xscale=:log10, yscale=:log10, xlabel="v_A of the low-density region", ylabel="steps",
          title="(c) steps, c_B0 = $c", legend=:topleft)
    saveplot(p, "fig4_pulse.png")
end

"Fig. 4d, the pulse at the contact: both corrections reflect and transmit it as their linearised systems predict."
function figure_jump(prof)
    p = plot(; size=(1000, 400), xlims=(0, 3), xlabel="x", ylabel="B_y / 1e-6", legend=:bottomright,
             title="(d) the pulse at the contact (x = 0.5), ρ_low = 1e-2, c_B0 = 2", margins()...)
    for m in ("ideal", "global", "adaptive")
        plot!(p, prof[m].x, prof[m].q; label=FIGLABEL[m], FIGSTYLE[m]...)
    end
    plot!(p, prof["ideal"].x, prof["ideal"].qex; label="exact, ideal MHD", FIGSTYLE["exact"]...)
    vline!(p, [0.5]; color=:black, lw=0.5, label="")
    saveplot(p, "fig4d_jump.png")
end

"Fig. 5, coronal loop: at a given number of steps the adaptive correction is closer to ideal MHD."
function figure_loop_sweep(rows)
    p = plot(layout=(1, 3), size=(1200, 430), link=:both; margins()...)
    for (i, rc) in enumerate((1e-2, 1e-3, 1e-4))
        rr = filter(r -> r[1] == rc, rows)
        nideal = only(r[4] for r in rr if r[3] == "ideal")
        vline!(p, [nideal]; subplot=i, label="ideal MHD ($nideal steps)", FIGSTYLE["ideal"]...)
        for m in ("global", "adaptive")
            mm = filter(r -> r[3] == m, rr)
            plot!(p, [r[4] for r in mm], [max(r[5], r[6]) for r in mm]; subplot=i, marker=:circle, label=FIGLABEL[m],
                  FIGSTYLE[m]...)
        end
        plot!(p; subplot=i, xscale=:log10, yscale=:log10, xlabel="steps (c_B0 = 2, 4, 8, 16 from the left)",
              ylabel=i == 1 ? "largest difference in L_A, L_B" : "", legend=i == 1 ? :topright : false,
              title="ρ_c = $rc, v_A,c = $(round(rc^-0.5; sigdigits=3))")
    end
    saveplot(p, "fig5_loop_sweep.png")
end

const RUNNERS = Dict("waves" => section_waves, "stability" => section_stability, "tube" => section_tube,
                     "tube_res" => section_tube_res, "vortex" => section_vortex, "pulse" => section_pulse,
                     "loop" => section_loop, "loop_sweep" => section_loop_sweep, "jump" => section_jump, "strat" => section_strat,
                     "standing" => section_standing, "rempel" => section_rempel)

for s in SECTIONS
    haskey(RUNNERS, s) || error("unknown section $s; sections: $(join(keys(RUNNERS), ", "))")
end
@printf("loaded in %.0f s: Honghu %s, %d threads%s; sections: %s; output in %s\n", time() - T_START, COMMIT,
        Threads.nthreads(), QUICK ? ", --quick" : "", join(SECTIONS, " "), OUTDIR)
for s in SECTIONS
    println("== ", s)
    flush(stdout)
    t = @elapsed RUNNERS[s]()
    @printf("   %s: %.1f s\n", s, t)
end
plotting_note()
