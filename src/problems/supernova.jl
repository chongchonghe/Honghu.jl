# Supernova remnants in a uniform medium (`MassiveStar`, `SNThermalOrThermalMomentum`).
#
# CGS throughout, as the cooling table is.

# Quokka's `testSN.cpp`: the ambient temperature at each density, the equilibrium of
# its cooling table, interpolated linearly in `n_H` and held at the ends.
const _SN_N_AMB = (0.1, 0.12589254, 0.15848932, 0.19952623, 0.25118864, 0.31622777, 0.39810717,
                   0.50118723, 0.63095734, 0.79432823, 1.0, 1.25892541, 1.58489319, 1.99526231,
                   2.51188643, 3.16227766, 3.98107171, 5.01187234, 6.30957344, 7.94328235, 10.0,
                   12.58925412, 15.84893192, 19.95262315, 25.11886432, 31.6227766, 39.81071706,
                   50.11872336, 63.09573445, 79.43282347, 100.0)
const _SN_T_AMB = (5802.24013246, 5654.93628944, 5453.30579455, 5213.67068722, 4869.63642975,
                   4149.54099069, 3907.79953306, 3583.30375005, 3075.83243575, 1040.16133059,
                   718.24569694, 664.12747722, 609.83449913, 549.88018839, 476.83284222,
                   377.69995731, 359.34890804, 340.22591449, 318.36683039, 289.56818245,
                   245.82521174, 236.69671661, 227.20779715, 215.57381444, 200.14862878,
                   174.5847715, 168.91080447, 162.96050543, 155.58880555, 144.9653022, 128.3144137)

"""
    sn_ambient_temperature(n_H) -> T

The ambient temperature (K) of Quokka's supernova tests at a density of `n_H` H nuclei
per cm^3: the table of `testSN.cpp`, interpolated linearly and held at its ends,
0.1 and 100 cm^-3.
"""
function sn_ambient_temperature(n_H)
    n_H <= _SN_N_AMB[1] && return _SN_T_AMB[1]
    n_H >= _SN_N_AMB[end] && return _SN_T_AMB[end]
    i = searchsortedlast(collect(_SN_N_AMB), n_H)
    w = (n_H - _SN_N_AMB[i]) / (_SN_N_AMB[i+1] - _SN_N_AMB[i])
    return (1 - w) * _SN_T_AMB[i] + w * _SN_T_AMB[i+1]
end

"""
    shell_formation(n_H) -> (; t_sf, r_sf)

The time (s) and radius (cm) at which a supernova remnant in gas of `n_H` H nuclei per
cm^3 forms its cold shell, Kim & Ostriker (2015): `t_sf = 4.4e4 yr n_H^-0.55` and
`r_sf = 22.6 pc n_H^-0.42`. Its momentum saturates a few `t_sf` later.
"""
shell_formation(n_H) = (t_sf=4.4e4 * Honghu.CGS.year * n_H^(-0.55),
                        r_sf=22.6 * Honghu.CGS.parsec * n_H^(-0.42))

"""
    sn_terminal_momentum(n_H) -> p

The empirical terminal momentum of a supernova remnant, `2.8e5 M_sun km/s n_H^-0.17` in g cm/s
(the fit of Kim & Ostriker 2015 to their simulations, which He et al. 2026 adopt).
"""
sn_terminal_momentum(n_H) = 2.8e5 * Honghu.CGS.M_sun * 1e5 * n_H^(-0.17)

"""
    sn_remnant(; n_H = 1.0, scheme = SNThermalOrThermalMomentum(), n = 64,
               L = 256 pc, table = read_cooling_table(), tmax = nothing,
               gravitating = false, kwargs...) -> (sim, tmax)

A single supernova in a uniform medium with radiative cooling, He et al. (2026),
Sec. 4.4, after Kim & Ostriker (2017): a periodic box of side `L` (256 pc, so `n = 64`
gives their 4 pc), gas of `n_H` H nuclei per cm^3 (density `n_H m_u / X_H`, with
Quokka's `X_H = 1/(1 + 0.1 × 3.971)`) at rest, at the temperature
[`sn_ambient_temperature`](@ref)`(n_H)` with Quokka's `mu = m_u`, and one
[`MassiveStar`](@ref) of 20 M_sun at rest at the centre of the cell just above the
box's centre, with `death_time = 0`. It explodes by `scheme` in the setup, at
`t = 0`, as a step ending just after `t = 0` would make it. Cooling and heating are
those of the resampled table ([`ResampledCooling`](@ref), integrated by
[`ExactCooling`](@ref)), the temperature the table's ([`TabulatedEOS`](@ref)).
PPM with shock flattening, HLLC, SSP-RK2, the default Courant number, 0.9. With
`gravitating = true` the star gravitates (`MassiveStar(; gravitating = true)`), which
needs a `gravity = SelfGravity(; G = Honghu.CGS.G_grav)` among the keywords.

`n` is the number of cells along every side, or one number for each, `n = (64, 64, 128)`.
The cells stay cubic, as [`MassiveStar`](@ref) needs, so `L` is then the longest side of
the box and the others are shorter.

`tmax` defaults to five shell-formation times ([`shell_formation`](@ref)), after which
the radial momentum ([`radial_momentum`](@ref) about the star) has saturated.
[`sn_terminal_momentum`](@ref) is the empirical value it is compared with.
"""
function sn_remnant(; n_H=1.0, scheme::Honghu.AbstractSNScheme=SNThermalOrThermalMomentum(), n=64,
                    L=256 * Honghu.CGS.parsec, table=read_cooling_table(), tmax=nothing,
                    gravitating::Bool=false, kwargs...)
    CGS = Honghu.CGS
    nn = n isa Integer ? (n, n, n) : Tuple(n)
    h = L / 2 .* (nn ./ maximum(nn))   # cubic cells, the longest side L
    sim = Simulation(; n=nn, xlo=.-h, xhi=h, eos=TabulatedEOS(table),
                     cooling=Cooling(ResampledCooling(table)), boundaries=Boundaries(Periodic()),
                     reconstruction=PPM(), riemann=HLLC(), integrator=SSPRK2(), flattening=true,
                     floors=Floors(rho=1e-30, pressure=1e-20),
                     particles=(MassiveStar(; scheme, gravitating),), kwargs...)
    rho = n_H * CGS.m_u / Honghu._SN_X_H
    p = rho * CGS.k_B * sn_ambient_temperature(n_H) / CGS.m_u
    set_initial_conditions!((x, y, z) -> (rho=rho, p=p), sim)
    c = ntuple(d -> sim.grid.xlo[d] + (sim.grid.n[d] ÷ 2 + 0.5) * sim.grid.dx[d], 3)
    add_particles!(sim, :star; x=c[1], y=c[2], z=c[3], mass=20 * CGS.M_sun, death_time=0.0)
    # Explode it now, as a step ending just after t = 0 would: the first step, sized by
    # the cold gas, would otherwise delay the explosion by much of the run.
    Honghu.particle_feedback!(sim, sim.t, floatmin(Float64))
    Honghu.enforce_state!(sim)
    tmax === nothing && (tmax = 5 * shell_formation(n_H).t_sf)
    return sim, tmax
end

"""
    sn_center(sim) -> NTuple{3}

Where the star of [`sn_remnant`](@ref) exploded: the centre of its remnant. The star's
position is copied to the host, so that it also reads a simulation on a device.
"""
function sn_center(sim)
    st = sim.particles.star
    return (first(Honghu._host_array(st.x)), first(Honghu._host_array(st.y)),
            first(Honghu._host_array(st.z)))
end
