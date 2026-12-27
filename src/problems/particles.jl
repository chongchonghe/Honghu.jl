# Particle problems: gravitating CIC particles with analytic orbits.


_dims_n(n, dims) = dims == 3 ? (n, n, n) : dims == 2 ? (n, n, 1) : (n, 1, 1)

"""
    binary_orbit(; n = 32, dims = 3, separation = 8, orbits = 1, kwargs...) -> (sim, tmax)

Two particles of mass 1 on a circular orbit about the centre of the box
`[-1, 1]^dims`, `separation` cells apart along `x` and moving along `y`, with no
gas (`hydro = false`, zero density), `G = 1` and isolated boundaries ([`Outflow`](@ref)),
the pure N-body form of Quokka's `BinaryOrbitCICGravityOnly`. In 3D each moves at
`v = sqrt(G m / 2d)` and the period is `2 pi sqrt(d^3 / 2 G m)`; in 2D the
particles are infinite lines of mass `m / L_z` per length (`L_z = 2`, the box
along `z`), `v = sqrt(G m / L_z)` and the period is `pi d / v`. `tmax` is
`orbits` periods. The binary's centre is a cell corner, so the two particles sit
on cell faces. [`binary_state`](@ref) gives the separation, energy and angular
momentum.
"""
function binary_orbit(; n::Integer=32, dims::Integer=3, separation::Real=8, orbits::Real=1,
                      kwargs...)
    dims in (2, 3) || throw(ArgumentError("binary_orbit is 2D or 3D, got dims = $dims"))
    sim = Simulation(; n=_dims_n(n, dims), xlo=(-1.0, -1.0, -1.0), xhi=(1.0, 1.0, 1.0),
                     hydro=false, gravity=SelfGravity(G=1.0), boundaries=Boundaries(Outflow()),
                     particles=(Gravitating(),), kwargs...)
    set_initial_conditions!((x, y, z) -> (rho=0.0, p=1.0), sim)
    d = separation * 2 / n
    v, P = _binary_speed_period(d, dims)
    add_particles!(sim, :gravitating; x=[-d / 2, d / 2], y=0.0, z=0.0, mass=1.0, vy=[-v, v])
    return sim, orbits * P
end

# Speed of each particle and period of the circular binary of unit masses, G = 1.
function _binary_speed_period(d, dims)
    dims == 3 && return sqrt(1 / (2d)), 2pi * sqrt(d^3 / 2)
    v = sqrt(1 / 2.0)                       # sqrt(G m / L_z), L_z = 2
    return v, pi * d / v
end

"""
    binary_state(sim) -> (; separation, angle, energy, angular_momentum)

The separation and the polar angle of the [`binary_orbit`](@ref)'s second
particle relative to the first, its energy, kinetic plus the exact (not the
mesh's) potential energy of the pair, `-G m^2 / r` in 3D and `2 G (m / L_z) m ln r`
in 2D, and its angular momentum about the centre of mass, along `z`.
"""
function binary_state(sim)
    s = Honghu._host_set(sim.particles.gravitating)       # its vectors may be on a device
    dx, dy = s.x[2] - s.x[1], s.y[2] - s.y[1]
    r = hypot(dx, dy)
    xc, yc = (s.x[1] + s.x[2]) / 2, (s.y[1] + s.y[2]) / 2
    ke = sum(s.mass .* (s.vx .^ 2 .+ s.vy .^ 2 .+ s.vz .^ 2)) / 2
    m1, m2 = s.mass[1], s.mass[2]
    w = sim.grid.active[3] ? -m1 * m2 / r : 2 * m1 * m2 / sim.grid.dx[3] * log(r)
    L = sum(s.mass .* ((s.x .- xc) .* s.vy .- (s.y .- yc) .* s.vx))
    return (separation=r, angle=atan(dy, dx), energy=ke + w, angular_momentum=L)
end

"""
    oscillation_in_sphere(; n = 32, dims = 3, radius = 0.5, amplitude = 0.25, kwargs...) -> (sim, period)

A massless particle oscillating through a uniform body of density 1 at the
centre of the box `[-1, 1]^dims`: a sphere in 3D, an infinite cylinder in 2D, a
slab in 1D, of `radius` (the half-width in 1D), with `G = 1`, isolated boundaries
and frozen gas (`hydro = false`, density zero outside). Inside the body `g = -omega^2 r`,
`omega^2` = `4 pi G rho / 3`, `2 pi G rho` and `4 pi G rho` in 3D, 2D and 1D
([`oscillation_omega2`](@ref)), so the particle, which starts at
the centre moving along `x` at `omega * amplitude`, moves harmonically with
`period = 2 pi / omega`. A cell belongs to the body if its centre does. The
particle has no mass, so the potential is solved once for the whole run.
"""
function oscillation_in_sphere(; n::Integer=32, dims::Integer=3, radius::Real=0.5,
                               amplitude::Real=0.25, kwargs...)
    sim = Simulation(; n=_dims_n(n, dims), xlo=(-1.0, -1.0, -1.0), xhi=(1.0, 1.0, 1.0),
                     hydro=false, gravity=SelfGravity(G=1.0), boundaries=Boundaries(Outflow()),
                     particles=(Gravitating(),), kwargs...)
    act = sim.grid.active
    set_initial_conditions!(sim) do x, y, z
        r2 = x^2 + (act[2] ? y^2 : 0.0) + (act[3] ? z^2 : 0.0)
        (rho=r2 < radius^2 ? 1.0 : 0.0, p=1.0)
    end
    omega = sqrt(oscillation_omega2(dims))
    add_particles!(sim, :gravitating; x=0.0, y=0.0, z=0.0, mass=0.0, vx=omega * amplitude)
    return sim, 2pi / omega
end

"""
    oscillation_omega2(dims; G = 1, rho = 1) -> omega^2

The square of the angular frequency of [`oscillation_in_sphere`](@ref) inside a
uniform sphere (3D), cylinder (2D) or slab (1D): `4 pi G rho / 3`, `2 pi G rho`,
`4 pi G rho`.
"""
oscillation_omega2(dims::Integer; G::Real=1, rho::Real=1) =
    (dims == 3 ? 4pi / 3 : dims == 2 ? 2pi : 4pi) * G * rho

# --- sinks ---------------------------------------------------------------------------
# Quokka's sink tests, with Quokka's constants (`fundamental_constants.hpp`), so that the
# numbers are its own.

const _Q_G = 6.67428e-8
const _Q_KB = 1.3806490000000002e-16
const _Q_MP = 1.67262192595e-24
const _Q_YEAR = 3.15576e7

"""
    bondi_hoyle_rate(; M, rho, v = 0, cs, beta = Inf, G = 6.67428e-8) -> Mdot

The Bondi-Hoyle-Lyttleton rate that a [`Sink`](@ref) of mass `M` takes from
uniform gas of density `rho` moving at `v` relative to it, with isothermal sound
speed `cs` and plasma beta `beta` (`P / E_B`): `4 pi rho r_BH^2 sqrt(v^2 + lambda^2 c_f^2)`
with `r_BH = G M / (v^2 + c_f^2)`, `c_f^2 = cs^2 (1 + 2/beta)` and `lambda = e^{3/2}/4`
(Krumholz, McKee & Klein 2004, with the fast speed for the sound speed, as Quokka).
The reference of [`sink_overlap`](@ref) and [`sink_bondi_hoyle`](@ref).
"""
function bondi_hoyle_rate(; M::Real, rho::Real, v::Real=0.0, cs::Real, beta::Real=Inf,
                          G::Real=_Q_G)
    cf2 = cs^2 * (1 + 2 / beta)
    # cold gas at rest, no field: an infinite Bondi radius, and rate, as the sinks take it
    v^2 + cf2 > 0 || return M > 0 ? Inf : 0.0
    r_BH = G * M / (v^2 + cf2)
    return 4pi * rho * r_BH^2 * sqrt(v^2 + (exp(1.5) / 4)^2 * cf2)
end

# A periodic MHD box of uniform gas at T = 10 K moving at `boost` along x, with a field
# B0 along x and sinks: Quokka's `SinkProblem` and `AccretionProblem`.
function _sink_box(; n, L, rho0, mu, B0, boost=0.0, floor, sink, kwargs...)
    sim = Simulation(; n, xlo=-L, xhi=L, boundaries=Boundaries(Periodic()), mhd=true,
                     riemann=HLLD(), reconstruction=PPM(), eos=IdealGas(gamma=5 / 3),
                     gravity=SelfGravity(G=_Q_G), floors=Floors(rho=floor), particles=(sink,),
                     kwargs...)
    set_initial_conditions!(sim) do x, y, z
        (rho=rho0, vx=boost, vy=0.0, vz=0.0, p=rho0 / mu * _Q_KB * 10.0, bx=B0, by=0.0, bz=0.0)
    end
    return sim
end

"""
    sink_overlap(; boost = 0, n = 32, kwargs...) -> (sim, dt)

Four sinks whose accretion zones overlap, against the exact density profile (the
setup of Quokka's `ParticleSink`): four sinks of 10 solar masses (`1.988409871e34` g), two at
`x = +1.5 dx` and two at `x = -1.5 dx` (`y = z = 1` cm), in a periodic box
`[-L, L]^3`, `L = 2.393565931e17` cm, of `n^3` cells, filled with gas of density
`m_p`, mean molecular weight `m_p` and temperature 10 K at rest (or moving with the
sinks at `boost` along `x`), with a field `3.715708546e-8` along `x`; MHD (HLLD, PPM),
self-gravity, `gamma = 5/3`, the uniform kernel and no formation. Over the one step
`dt` (two years), each sink takes the same mass from each cell of its cube of `7^3`,
`dt Mdot / (7 dx)^3` in density with `Mdot` the [`bondi_hoyle_rate`](@ref), so the
density drops by four times that where the two cubes overlap (`|x| <= 1.5 dx`) and
twice elsewhere in them (`|x| <= 4.5 dx`).
"""
function sink_overlap(; boost::Real=0.0, n::Integer=32, kwargs...)
    sim = _sink_box(; n, L=2.393565931e17, rho0=_Q_MP, mu=_Q_MP, B0=3.715708546e-8, boost,
                    floor=1e-34, sink=Sink(kernel=:uniform, creation_start_time=Inf), kwargs...)
    xs = 1.5 * (2 * 2.393565931e17 / n)      # 1.5 dx, at the centre of a cell
    add_particles!(sim, :sink; x=[xs, xs, -xs, -xs], y=1.0, z=1.0, mass=1.988409871e34,
                   vx=boost)
    return sim, 2 * _Q_YEAR
end

"""
    sink_bondi_hoyle(; n = 32, kwargs...) -> (sim, Mdot)

A sink moving through uniform gas, against the Bondi-Hoyle-Lyttleton rate (the setup
of Quokka's `ParticleAccretionBH`): a sink of `0.005` solar masses (`9.942049355e30` g)
at the centre of a periodic box `[-L, L]^3`, `L = 4.795037710e16` cm, of `n^3`
cells, moving at `(48900.88002, 28232.93624, 0)` cm/s through gas at rest of density
`1e-25`, mean molecular weight `2.33 m_p` and temperature 10 K, with a field `1e-7`
along `x`; MHD (HLLD, PPM), self-gravity, `gamma = 5/3`, the Gaussian kernel and no
formation. `Mdot` is the [`bondi_hoyle_rate`](@ref) of the sink's speed, which its
`mdot` should give while the gas around it stays undisturbed (`r_BH` is below the
cell size).
"""
function sink_bondi_hoyle(; n::Integer=32, kwargs...)
    mu, rho0, B0, M = 2.33 * _Q_MP, 1e-25, 1e-7, 9.942049355e30
    vx, vy = 48900.88002, 28232.93624
    sim = _sink_box(; n, L=4.795037710e16, rho0, mu, B0, floor=1e-31,
                    sink=Sink(creation_start_time=Inf), kwargs...)
    add_particles!(sim, :sink; x=0.0, y=0.0, z=0.0, mass=M, vx, vy)
    cs = sqrt(_Q_KB * 10.0 / mu)
    beta = rho0 / mu * _Q_KB * 10.0 / (B0^2 / 2)
    return sim, bondi_hoyle_rate(; M, rho=rho0, v=hypot(vx, vy), cs, beta)
end

"""
    sink_formation(; n = 32, kwargs...) -> (sim, dt)

A sink formed at a Jeans-unstable peak, against the mass above the Jeans density (the
setup of Quokka's `ParticleSinkFormation`): in a periodic box `[-L, L]^3`, `L = 3.949667304e19`
cm, of `n^3` cells, of gas at rest of density `m_p`, mean molecular weight `m_p`
and temperature 10 K with a field `1e-7` along `x`, the cell `[0, dx)^3` holds
`1.2 rho_J` and the cell two further along `x`, `[2dx, 3dx) x [0, dx)^2`, `1.1 rho_J`,
with `rho_J = J^2 pi c^2 / (G dx^2)`, `J = 1/4`, of the adiabatic sound speed `c`
(the sinks' own threshold uses the isothermal one with the field, which puts the
denser cell at `1.99` of it). MHD (HLLD, PPM), self-gravity, `gamma = 5/3`, [`Sink`](@ref) with
formation from the start. `dt` is 0.1 Myr. The first step forms one sink at the
centre of the denser cell, with the mass `(rho - rho_J) dx^3` of its own `rho_J`, and
leaves the cell at `rho_J`; the sink then accretes.
"""
function sink_formation(; n::Integer=32, kwargs...)
    L, T0, B0 = 3.949667304e19, 10.0, 1e-7
    dx = 2L / n
    c = sqrt(5 / 3 * _Q_KB * T0 / _Q_MP)
    rhoJ = 0.25^2 * pi * c^2 / (_Q_G * dx^2)
    sim = Simulation(; n, xlo=-L, xhi=L, boundaries=Boundaries(Periodic()), mhd=true,
                     riemann=HLLD(), reconstruction=PPM(), eos=IdealGas(gamma=5 / 3),
                     gravity=SelfGravity(G=_Q_G), floors=Floors(rho=1e-34), particles=(Sink(),),
                     kwargs...)
    loc = dx / 10
    set_initial_conditions!(sim) do x, y, z
        # Quokka's test places the two cells by their low corners
        xl, yl, zl = x - dx / 2, y - dx / 2, z - dx / 2
        inyz = yl <= loc < yl + dx && zl <= loc < zl + dx
        rho = inyz && xl <= loc < xl + dx ? 1.2rhoJ :
              inyz && xl - 2dx <= loc < xl - dx ? 1.1rhoJ : _Q_MP
        (rho=rho, p=rho / _Q_MP * _Q_KB * T0, bx=B0, by=0.0, bz=0.0)
    end
    return sim, 0.1e6 * _Q_YEAR
end
