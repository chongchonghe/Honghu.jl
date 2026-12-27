# The test problems of the adaptive Boris correction (He 2026, arXiv:2612.00378), as in Quokka's
# MHDBoris problem (src/problems/MHDBoris/testMHDBoris.cpp, branch chong/adaptive-boris).
# Every problem takes `boris` and the other keywords of `Simulation`.

# The gamma_A of a uniform background under a correction: the base value of the mode, which the
# adaptive rule also takes at the floor step on a uniform state; 1 without a correction.
_background_gamma(::Nothing, rho, b2) = 1.0
_background_gamma(b::Honghu.AbstractBorisCorrection, rho, b2) = Honghu.base_gamma(b, rho, b2)

# Deterministic cell-to-cell noise in [-1, 1], a function of the cell only (Quokka's `cellNoise`).
function _cell_noise(x, dx)
    s = sin(12.9898 * floor(x / dx) + 78.233) * 43758.5453
    return 2 * (s - floor(s)) - 1
end

"""
    boris_wave(; n = 64, kind = :alfven, u0 = 1.5, vA = 3.0, cs = 0.5, amplitude = 1e-6,
               noise = 0.0, standing = false, boris = nothing, kwargs...) -> (sim, tmax, exact)

A linear wave on a uniform background that moves along the wave vector, in the periodic unit
interval in 1D, to `tmax = 0.5`: `rho = 1`, sound speed `cs`, field strength `vA`, flow `u0`
along `x`. `kind = :alfven` puts the field along `x` and perturbs `b_y` and `v_y`; `kind =
:fast` puts it along `y` and perturbs `rho`, `b_y`, `p` and `v_x`. The wave is the right-going
eigenmode of the time-weighted system, with the speed `lambda` of
`(gamma_A lambda - u0)(lambda - u0) = c_k^2` (`c_k = vA` for the Alfven wave,
`sqrt(cs^2 + vA^2)` for the fast wave) and `gamma_A` the background's under `boris`; the
defaults are the paper's state, `v_A = 3 c_B`, `c_s = 0.5 c_B`, `u0 = 1.5 c_B`, which with
`GlobalBoris(1.0)` has `gamma_A = 10`. `noise` adds cell-to-cell noise of that amplitude,
relative to `amplitude`, in the velocity across (Alfven) or along (fast) `x`, for the
stability test; `standing = true` (with `u0 = 0`) gives the
sum of the two counter-propagating modes. `exact(x, t)` is the eigenmode at `(x, t)`, a
`NamedTuple` of `rho, vx, vy, vz, p, bx, by, bz`. Quokka's `MHDBoris` setup `wave`.
"""
function boris_wave(; n::Integer=64, kind::Symbol=:alfven, u0=1.5, vA=3.0, cs=0.5, amplitude=1e-6,
                    noise=0.0, standing::Bool=false, boris=nothing, kwargs...)
    kind in (:alfven, :fast) || throw(ArgumentError("kind must be :alfven or :fast, got $kind"))
    standing && u0 != 0 && throw(ArgumentError("a standing wave needs u0 = 0"))
    gam = 5 / 3
    gA = _background_gamma(boris, 1.0, vA^2)
    ck = kind === :fast ? sqrt(cs^2 + vA^2) : vA
    lam = last(Honghu.boris_speeds(u0, ck, gA))
    P0 = cs^2 / gam
    function exact(x, t)
        pert = amplitude * sinpi(2 * (x - lam * t))
        vpert = pert
        if standing
            pert = amplitude * sinpi(2x) * cospi(2 * lam * t)
            vpert = -amplitude * cospi(2x) * sinpi(2 * lam * t)
        end
        kind === :fast ?
        (rho=1 + pert, vx=u0 + (lam - u0) * vpert, vy=0.0, vz=0.0, p=P0 * (1 + gam * pert), bx=0.0,
         by=vA * (1 + pert), bz=0.0) :
        (rho=1.0, vx=u0, vy=-(lam - u0) * vpert, vz=0.0, p=P0, bx=vA, by=vA * pert, bz=0.0)
    end
    sim = Simulation(; n=(n, 1, 1), mhd=true, eos=IdealGas(; gamma=gam), boris,
                     boundaries=Boundaries(Periodic()), kwargs...)
    dx = 1 / n
    set_initial_conditions!(sim) do x, y, z
        s = exact(x, 0.0)
        nz = noise * amplitude * _cell_noise(x, dx)
        # the noise is a velocity, which projects on the fastest modes; a density noise alone
        # (Quokka's) is an entropy mode in 1D and moves at u0, inside the step limit
        kind === :fast ? merge(s, (vx=s.vx + (lam - u0) * nz,)) : merge(s, (vy=s.vy + (lam - u0) * nz,))
    end
    return sim, 0.5, exact
end

"""
    boris_pulse(; n = 256, kind = :alfven, U0 = 0.0, rho_low = 1e-4, cs = 0.1, B0 = 1.0,
                x0 = 0.15, width = 0.03, amplitude = 1e-6, boris = nothing, kwargs...)
        -> (sim, tmax, exact)

A magnetised low-density region, the case the adaptive correction is built for: dense gas
(`rho = 1`, `v_A = B0`, sound speed `cs`) for `x < 0.5` next to gas of density `rho_low`
(`v_A = B0 rho_low^(-1/2)`), with a uniform pressure and field and a uniform flow `U0` along `x`,
on `[0, 3]` (`U0 = 0`) or `[0, 5]` with `n` cells per unit length and outflow at both ends. A
pulse of relative amplitude `amplitude` and width `width` at `x0` is the right-going eigenmode of
the dense gas under `boris` (with its `gamma_A` there: the base value of the mode, 1 for the
adaptive one, which leaves the dense gas ideal). `kind = :alfven` has the field along `x` and the
pulse in `b_y`, `v_y`; `kind = :fast` (`U0 = 0` only) has it along `y` and the pulse in `rho`,
`p`, `b_y`, `v_x`.

The test has two stages. Until `t = 0.2` the pulse crosses the dense gas, while the light gas
sets the step of ideal MHD: `exact(x, t)` is the perturbation of `b_y` in ideal MHD then, the
pulse moved at the ideal speed. The pulse then meets the contact, a jump of `rho_A`, and at
`tmax` (0.55 at rest, 0.62 with a flow, for the default `x0`) the reflected and transmitted
pulses are clear of it; [`jump_exact`](@ref) gives their amplitudes. Quokka's `MHDBoris` setups
`pulse` and `jump` are the two stages, on a periodic unit interval and with `x0 = 0.25`.
"""
function boris_pulse(; n::Integer=256, kind::Symbol=:alfven, U0=0.0, rho_low=1e-4, cs=0.1, B0=1.0,
                     x0=0.15, width=0.03, amplitude=1e-6, boris=nothing, kwargs...)
    kind in (:alfven, :fast) || throw(ArgumentError("kind must be :alfven or :fast, got $kind"))
    kind === :fast && U0 != 0 && throw(ArgumentError("the fast pulse needs U0 = 0"))
    gam = 5 / 3
    P0 = cs^2 / gam
    ck = kind === :fast ? sqrt(B0^2 + gam * P0) : B0           # the ideal speed in the dense gas
    # the end: the contact moves with U0, and with the flow the global correction's pulse meets it at
    # about 0.76 ck and needs 0.15 past it to clear it; the ideal transmitted pulse stays inside
    L, tmax = U0 == 0 ? (3.0, (0.5 - x0) / ck + 0.2) : (5.0, (0.5 - x0) / ck + 0.27)
    shape(x) = amplitude * exp(-0.5 * ((x - x0) / width)^2)
    exact(x, t) = x < 0.5 + U0 * t ? B0 * shape(x - (U0 + ck) * t) : 0.0
    g1 = boris isa Honghu.AdaptiveBoris ? 1.0 : _background_gamma(boris, 1.0, B0^2)
    lam = last(Honghu.boris_speeds(U0, ck, g1))
    sim = Simulation(; n=(round(Int, L * n), 1, 1), xhi=(L, 1.0, 1.0), mhd=true,
                     eos=IdealGas(; gamma=gam), boris, boundaries=Boundaries(Outflow()), kwargs...)
    set_initial_conditions!(sim) do x, y, z
        rho, pert = x < 0.5 ? (1.0, shape(x)) : (rho_low, 0.0)
        kind === :fast ?
        (rho=rho * (1 + pert), vx=U0 + (lam - U0) * pert, p=P0 * (1 + gam * pert), by=B0 * (1 + pert)) :
        (rho=rho, vx=U0, vy=(U0 - lam) * pert, p=P0, bx=B0, by=B0 * pert)
    end
    return sim, tmax, exact
end

"""
    orszag_tang_mmt19(; n = 128, kwargs...) -> (sim, tmax)

The Orszag-Tang vortex in the setup of Matsumoto, Miyoshi & Takasao (2019, their Sect. 3.5),
scaled to the periodic unit square: `rho = gamma^2`, `p = gamma`,
`v = (-sin 2 pi y, sin 2 pi x)`, `b = (-sin 2 pi y, sin 4 pi x)`, `gamma = 5/3`, to
`tmax = 0.5` (their `t = pi`). Unlike [`orszag_tang`](@ref), the field is not divided by
`sqrt(4 pi)`, so `max v_A = 2.24` at the end and a correction with `c_B0 = 1` leaves the flow
faster than `c_B0` in part of the box. Quokka's `MHDBoris` setup `vortex`.
"""
function orszag_tang_mmt19(; n::Integer=128, kwargs...)
    gam = 5 / 3
    sim = Simulation(; n=(n, n, 1), mhd=true, eos=IdealGas(; gamma=gam),
                     boundaries=Boundaries(Periodic()), kwargs...)
    set_initial_conditions!(sim) do x, y, z
        (rho=gam^2, p=gam, vx=-sinpi(2y), vy=sinpi(2x), bx=-sinpi(2y), by=sinpi(4x))
    end
    return sim, 0.5
end

# The roots of (m lam - rho u0)(lam - u0) = rho c2: the characteristic speeds of a medium of
# density rho and inertia m = rho gamma_A (c2 = Bx^2/rho, or (B^2 + gamma P)/rho for the fast wave).
function _medium_speeds(m, rho, u0, c2)
    a, b, c = m, -(rho * u0 + m * u0), rho * u0 * u0 - rho * c2
    d = sqrt(b * b - 4 * a * c)
    return (-b - d) / (2a), (-b + d) / (2a)
end

"""
    jump_exact(; kind = :alfven, u0 = 0.0, g1, g2, rho1 = 1.0, rho2 = 0.01, B0 = 1.0, cs = 0.1)
        -> (; R, T, R_area, T_area, l1m, l1p, l2p)

The reflection and transmission of a linear pulse at the contact of [`boris_pulse`](@ref), for the
linearized time-weighted system with `gamma_A = g1` in the dense gas and `g2` in the light gas:
`R` and `T` the amplitudes of `b_y` (Alfven) or of the velocity (fast) relative to the incoming
pulse, `R_area` and `T_area` the areas of the two pulses relative to the incoming one (which
include the change of width), and the speeds of the incoming (`l1p`), reflected (`l1m`) and
transmitted (`l2p`) waves. For the Alfven pulse the contact moves with the flow `u0` and the
jump conditions are `[v] = [b] = 0`, which the scheme solves because it keeps the velocity
when it re-chooses `rho_A` (conserving `(rho + rho_A) v` across the moving contact would give
a reflection three times as large at `u0 = 1.5`); the fast pulse (`u0 = 0`) has the impedances
`Z = sqrt(rho gamma_A (B^2 + gamma P))`. From the analysis scripts `jump_report.py` and
`jump_report_both.py` of the paper.
"""
function jump_exact(; kind::Symbol=:alfven, u0=0.0, g1, g2, rho1=1.0, rho2=0.01, B0=1.0, cs=0.1)
    gam = 5 / 3
    m1, m2 = rho1 * g1, rho2 * g2
    if kind === :fast
        u0 == 0 || throw(ArgumentError("the fast pulse needs u0 = 0"))
        stiff = B0^2 + cs^2                            # B^2 + gamma P, with P = cs^2/gamma
        c1, c2 = sqrt(stiff / m1), sqrt(stiff / m2)
        Z1, Z2 = sqrt(m1 * stiff), sqrt(m2 * stiff)
        R, T = (Z1 - Z2) / (Z1 + Z2), 2Z1 / (Z1 + Z2)
        l1m, l1p, l2p = -c1, c1, c2
    else
        l1m, l1p = _medium_speeds(m1, rho1, u0, B0^2 / rho1)
        _, l2p = _medium_speeds(m2, rho2, u0, B0^2 / rho2)
        # unknowns R, T for an incoming b of 1: [v] = 0 with v = (u0 - lam) b / Bx, and [b] = 0
        a11, a12, a21, a22 = u0 - l1m, -(u0 - l2p), -1.0, 1.0
        r1, r2 = -(u0 - l1p), 1.0
        det = a11 * a22 - a12 * a21
        R, T = (r1 * a22 - a12 * r2) / det, (a11 * r2 - a21 * r1) / det
    end
    wr, wt = (u0 - l1m) / (l1p - u0), (l2p - u0) / (l1p - u0)   # width ratios
    return (; R, T, R_area=R * wr, T_area=T * wt, l1m, l1p, l2p)
end

# The weights of the two dense layers of the loop at height z, each in [0, 1] (Quokka's `layerWeights`).
function _layer_weights(z, Lz, h, w)
    dA = min(abs(z), abs(Lz - z))
    dB = abs(z - Lz / 2)
    return (1 - tanh((dA - h) / w)) / 2, (1 - tanh((dB - h) / w)) / 2
end

"""
    coronal_loop(; n = 64, rho_c = 1e-2, cs = 0.25, B0 = 1.0, u0 = 0.1, r0 = 0.1,
                 layer_h = 0.1, layer_w = 0.015, boris = nothing, kwargs...) -> (sim, tmax)

Dynamics through the corrected region: in the periodic unit cube of `n^3` cells, two dense
layers (`rho = 1`, `v_A = B0 = 1`, half thickness `layer_h`, centred at `z = 0` and `z = 1/2`)
joined by a corona of density `rho_c` along a uniform field `B_z = B0`; `ln rho` changes
between the two over a tanh of width `layer_w`, and the pressure is uniform, with sound speed
`cs` in the layers. Layer A starts with a vortex about the axis `x = y = 1/2`,
`u_phi = u0 (r/r0) exp[(1 - r^2/r0^2)/2]`, which twists the corona, and the corona carries the
angular momentum to layer B, to `tmax = 1`. The corona (`v_A = rho_c^(-1/2)`) sets the step of
ideal MHD. [`loop_measures`](@ref) gives the angular momenta of the layers and the energy of the
twist field. Quokka's `MHDBoris` setup `loop`.
"""
function coronal_loop(; n::Integer=64, rho_c=1e-2, cs=0.25, B0=1.0, u0=0.1, r0=0.1, layer_h=0.1,
                      layer_w=0.015, boris=nothing, kwargs...)
    gam = 5 / 3
    sim = Simulation(; n=(n, n, n), mhd=true, eos=IdealGas(; gamma=gam), boris,
                     boundaries=Boundaries(Periodic()), kwargs...)
    set_initial_conditions!(sim) do x, y, z
        fA, fB = _layer_weights(z, 1.0, layer_h, layer_w)
        X, Y = x - 0.5, y - 0.5
        omega = fA * (u0 / r0) * exp((1 - (X^2 + Y^2) / r0^2) / 2)      # u_phi / r
        (rho=rho_c^(1 - fA - fB), vx=-omega * Y, vy=omega * X, p=cs^2 / gam, bz=B0)
    end
    return sim, 1.0
end

"""
    loop_measures(sim; layer_h = 0.1) -> (; L_A, L_B, E_perp)

The measures of the [`coronal_loop`](@ref): the angular momentum `sum rho (X v_y - Y v_x) dV`
about the axis `x = y = 1/2` of the cells within `layer_h` of the centre of layer A (`z = 0`)
and of layer B (`z = 1/2`), and the energy of the twist field, `sum (b_x^2 + b_y^2)/2 dV`.
"""
function loop_measures(sim; layer_h=0.1)
    g = sim.grid
    rho = field(sim, :density)[1]
    vx, vy = field(sim, :vx)[1], field(sim, :vy)[1]
    bx, by = field(sim, :bx)[1], field(sim, :by)[1]
    dV = prod(g.dx)
    L_A = L_B = E_perp = 0.0
    for k in 1:g.n[3], j in 1:g.n[2], i in 1:g.n[1]
        x, y, z = (g.xlo[d] + ((i, j, k)[d] - 0.5) * g.dx[d] for d in 1:3)
        l = rho[i, j, k] * ((x - 0.5) * vy[i, j, k] - (y - 0.5) * vx[i, j, k]) * dV
        min(abs(z), abs(1 - z)) < layer_h && (L_A += l)
        abs(z - 0.5) < layer_h && (L_B += l)
        E_perp += (bx[i, j, k]^2 + by[i, j, k]^2) / 2 * dV
    end
    return (; L_A, L_B, E_perp)
end

"""
    strat_driver(t; amplitude, period)

The velocity the [`stratified_layer`](@ref) driver imposes at time `t`, `amplitude sin(2 pi t/period)`,
ramped up by `sin^2(pi t/(2 period))` over the first period.
"""
function strat_driver(t; amplitude, period)
    ramp = t < period ? sinpi(t / (2period))^2 : 1.0
    return amplitude * ramp * sinpi(2t / period)
end

# The density of the stratified layer at x: log rho falls by `decades` between xa and xb along
# a smootherstep, C2 and exactly flat outside (Quokka's `stratDensity`).
function _strat_density(x, xa, xb, decades)
    s = clamp((x - xa) / (xb - xa), 0.0, 1.0)
    return 10.0^(-decades * s^3 * (s * (6s - 15) + 10))
end

"""
    stratified_layer(; kind = :alfven, amplitude = 1e-3, n = 480, L = 15.0, decades = 4.0,
                     xa = 2.0, xb = 11.375, B0 = 1.0, cs = kind === :alfven ? 0.1 : 0.5,
                     period = kind === :alfven ? 1.0 : 2.0, drive_xmax = 0.125,
                     sponge_xmin = 13.5, sponge_strength = 20.0, boris = nothing, kwargs...)
        -> (sim, tmax, after_step!)

A layer stratified in Alfven speed, without gravity, in 1D: `n` cells over `[0, L]`, a uniform
field `B_x = B0` and a uniform pressure, and `log10 rho` falling from 0 to `-decades` between
`xa` and `xb`, so that `v_A` rises from 1 to `10^(decades/2)` in pressure balance. The cells
below `drive_xmax` are driven by an imposed velocity, [`strat_driver`](@ref), across the field
(`kind = :alfven`, `v_z`) or along it (`kind = :slow`, `v_x`); above `sponge_xmin` a sponge damps
the downward-moving part of each wave pair (the Alfven pairs and the sound pair, with the
impedance of the Boris system of the cell), so that the top absorbs at any wavelength. Outflow
at both ends; `tmax` is 30 periods (Alfven) or 20 (slow). Call `after_step!(sim)` after every
`step!`: it applies the driver and the sponge, as Quokka's `computeAfterLevelAdvance` does.
Quokka's `MHDBoris` setup `strat` (branch `chong/adaptive-boris-b2`).
"""
function stratified_layer(; kind::Symbol=:alfven, amplitude=1e-3, n::Integer=480, L=15.0, decades=4.0,
                          xa=2.0, xb=11.375, B0=1.0, cs=kind === :alfven ? 0.1 : 0.5,
                          period=kind === :alfven ? 1.0 : 2.0, drive_xmax=0.125, sponge_xmin=13.5,
                          sponge_strength=20.0, boris=nothing, kwargs...)
    kind in (:alfven, :slow) || throw(ArgumentError("kind must be :alfven or :slow, got $kind"))
    gam = 5 / 3
    P0 = cs^2 / gam
    sim = Simulation(; n=(n, 1, 1), xhi=(L, 1.0, 1.0), mhd=true, eos=IdealGas(; gamma=gam), boris,
                     boundaries=Boundaries(Outflow()), kwargs...)
    set_initial_conditions!(sim) do x, y, z
        (rho=_strat_density(x, xa, xb, decades), p=P0, bx=B0)
    end
    ell = L - sponge_xmin
    function after_step!(s)
        g = s.grid
        # a few cells of a 1D problem: on the host, copied back for a simulation on a device
        U, B = Honghu._host_array(s.U), Honghu._host_field(s.B)
        rhoA = Honghu.has_boris(s) ? Honghu._host_array(s.mw.rhoA) : nothing
        v_drive = strat_driver(s.t; amplitude, period)
        j, k = g.lo[2], g.lo[3]
        for (ic, i) in enumerate(g.lo[1]:g.hi[1])
            x = g.xlo[1] + (ic - 0.5) * g.dx[1]
            bx = Honghu.cell_centred_field(B, 1, i, j, k)
            by, bz = B.b[2][1, i, j, k], B.b[3][1, i, j, k]      # one face per cell along y, z
            if x < drive_xmax
                # the background density and internal energy, the imposed velocity; the field evolves freely
                rho = _strat_density(x, xa, xb, decades)
                ux, uz = kind === :slow ? (v_drive, 0.0) : (0.0, v_drive)
                U[1, i, j, k], U[2, i, j, k], U[3, i, j, k], U[4, i, j, k] = rho, rho * ux, 0.0, rho * uz
                U[5, i, j, k] = P0 / (gam - 1) + rho * (ux^2 + uz^2) / 2 + (bx^2 + by^2 + bz^2) / 2
            elseif x > sponge_xmin
                rho = U[1, i, j, k]
                ux, uy, uz = U[2, i, j, k] / rho, U[3, i, j, k] / rho, U[4, i, j, k] / rho
                P = (gam - 1) * (U[5, i, j, k] - rho * (ux^2 + uy^2 + uz^2) / 2 - (bx^2 + by^2 + bz^2) / 2)
                gA = rhoA === nothing ? 1.0 : 1 + rhoA[1, i, j, k] / rho
                sq = sqrt(rho * gA)                                 # sqrt of the inertia rho + rho_A
                rate = sponge_strength * ((x - sponge_xmin) / ell)^2 / ell * s.dt
                # Alfven pairs: an upward wave has u_t = -sign(Bx) B_t / sq; d is the downward part
                sB = bx >= 0 ? 1.0 : -1.0
                wA = 1 - exp(-rate * abs(bx) / sq)
                dy, dz = (uy + sB * by / sq) / 2, (uz + sB * bz / sq) / 2
                uy -= wA * dy
                uz -= wA * dz
                by -= wA * dy * sq * sB
                bz -= wA * dz * sq * sB
                # the sound pair along B: an upward wave has u_x = dP / Z, Z = sqrt(gamma P0 (rho + rho_A))
                Z = sqrt(gam * P0) * sq
                wS = 1 - exp(-rate * Z / sq^2)
                ds = (ux - (P - P0) / Z) / 2
                ux -= wS * ds
                Pn = P + wS * ds * Z
                U[2, i, j, k], U[3, i, j, k], U[4, i, j, k] = rho * ux, rho * uy, rho * uz
                U[5, i, j, k] = Pn / (gam - 1) + rho * (ux^2 + uy^2 + uz^2) / 2 + (bx^2 + by^2 + bz^2) / 2
                B.b[2][1, i, j, k], B.b[3][1, i, j, k] = by, bz
            end
        end
        if U !== s.U
            copyto!(s.U, U)
            foreach(copyto!, s.B.b, B.b)
        end
        return nothing
    end
    return sim, (kind === :alfven ? 30 : 20) * period, after_step!
end

"""
    boris_radiation_drag(; n = 4, v0 = 0.1, E = 37.5, c = 10.0, kappa = 1.0, bx = 1.0,
                         groups = Honghu.GREY, dust = Honghu.NoDust(), boris = nothing, kwargs...)
        -> (sim, tmax, exact)

The radiation drag on a gas with extra inertia: a uniform gas (`rho = 1`, `T = 1`, `c_v = 1`,
`gamma = 5/3`) moving at `v0` along a uniform field `b_x` through radiation at rest (`E`,
`F = 0`) in equilibrium with it (`a_r = E`, so `a_r T^4 = E`), on the periodic unit interval in
`n` cells, to `tmax = 0.4`. `chat = c`, opacity `kappa` for every mean, `beta_order = 1`, the
M1 closure; `groups` splits the radiation into groups and `dust` couples it through a dust
model (the drag solution below is then approximate). Nothing varies in space, so the
hydrodynamics changes nothing and only the matter-radiation coupling acts. With the inertia
`M = rho + rho_A` of the background under `boris` (`rho_A = b_x^2/c_B0^2` for the global
correction) and `r = 4E/(3 c chat)`, the flux relaxes to `(4/3) E u` at the rate
`lambda = chat rho kappa (1 + r/M)` while `M u + F/(c chat)` is conserved, so

    u(t) = (M + r exp(-lambda t)) v0 / (M + r),

which `exact(t)` returns. The reference needs `M` before the run, so `boris` is `nothing`,
`GlobalBoris` or `RempelBoris`; `AdaptiveBoris` is refused, its `rho_A` depending on the step
(at the steps this problem runs with it is zero, and the run would follow `M = rho`). The drag on a gas with extra inertia is the test (`docs/boris.md`
§2.5): a correction that gave the radiation's impulse to `rho u` would follow the curve of
`M = rho`.
"""
function boris_radiation_drag(; n::Integer=4, v0=0.1, E=37.5, c=10.0, kappa=1.0, bx=1.0,
                              groups=Honghu.GREY, dust=Honghu.NoDust(), boris=nothing, kwargs...)
    # `exact` needs the background inertia before the run, which only a correction set by the
    # field gives: the adaptive one takes min(base, needed(S*)), which depends on the step
    # (rho_A = 0 at the steps this problem runs with, against M = 2 from the base).
    boris isa Honghu.AdaptiveBoris &&
        throw(ArgumentError("boris_radiation_drag: the reference holds for GlobalBoris and RempelBoris, not AdaptiveBoris, whose rho_A depends on the step"))
    M = _background_gamma(boris, 1.0, bx^2)            # rho = 1
    r = 4E / (3c * c)
    lam = c * kappa * (1 + r / M)
    exact(t) = (M + r * exp(-lam * t)) * v0 / (M + r)
    rad = RadiationPhysics(; c, chat=c, a_rad=E, opacity=ConstantOpacity(kappa), beta_order=1, groups,
                           dust)
    sim = Simulation(; n=(n, 1, 1), mhd=true, boris, radiation=rad, eos=IdealGas(gamma=5 / 3, cv=1.0),
                     boundaries=Boundaries(Periodic()), kwargs...)
    set_initial_conditions!(sim) do x, y, z
        (rho=1.0, p=2 / 3, vx=v0, bx=bx, Erad=E, Fx=0.0)
    end
    return sim, 0.4, exact
end
