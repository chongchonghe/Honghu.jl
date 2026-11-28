# Particle problems: gravitating CIC particles with analytic orbits.

# A function, not a constant: the package exports these names after it includes Problems.
_cic_type() = ParticleType(:stars; components=(:mass, :vx, :vy, :vz), physics=(CICGravity(),))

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
                     particles=(_cic_type(),), kwargs...)
    set_initial_conditions!((x, y, z) -> (rho=0.0, p=1.0), sim)
    d = separation * 2 / n
    v, P = _binary_speed_period(d, dims)
    add_particles!(sim, :stars; x=[-d / 2, d / 2], y=0.0, z=0.0, mass=1.0, vy=[-v, v])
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
    s = sim.particles.stars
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
                     particles=(_cic_type(),), kwargs...)
    act = sim.grid.active
    set_initial_conditions!(sim) do x, y, z
        r2 = x^2 + (act[2] ? y^2 : 0.0) + (act[3] ? z^2 : 0.0)
        (rho=r2 < radius^2 ? 1.0 : 0.0, p=1.0)
    end
    omega = sqrt(oscillation_omega2(dims))
    add_particles!(sim, :stars; x=0.0, y=0.0, z=0.0, mass=0.0, vx=omega * amplitude)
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
