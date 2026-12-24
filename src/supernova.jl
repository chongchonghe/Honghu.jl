# Supernova feedback from star particles: the composite thermal and momentum scheme of
# He et al. (2026, arXiv:2509.18261, Sec. 3.2), a variant of the TIGRESS prescription
# (Kim & Ostriker 2017), which Quokka runs (`particle_deposition.hpp`, namespace
# `SNFeedbackUtils`), and heat alone beside it.
#
# Why this scheme: at 4 pc it keeps the remnant's final momentum within 25% of the
# terminal momentum from n_H = 0.1 to 100 cm^-3, where heat alone falls to 2-3% of it
# from 25 cm^-3 up (docs/tests-particles.md, the density scan); it needs no parameter
# beyond the fits of Kim & Ostriker (2015), and one explosion whose kernel lies inside the
# box (or wraps across periodic faces) adds exactly its ejecta's mass and momentum and
# E_sn plus their kinetic energy (with `smooth_velocity`, the default). Kernels that
# overlap in one step, the limiter's third branch, and a kernel cut by a non-periodic
# face do not conserve energy and momentum exactly (docs/particles.md §4.2, §4.5).
#
# A massive star particle explodes at the end of the step in which its `death_time`
# falls. Its ejecta, energy and (for the composite scheme) momentum go into a buffer
# over a sphere of radius 3 cells, the buffers of all the stars that explode in one
# step are summed, and a limiter adds the sum to the state cell by cell. Every
# explosion reads the state from before any of them, so the result does not depend on
# the order of the particles.
#
# On a device, in three passes, on the rare steps with an explosion: a kernel gathers
# the 7^3 block of each exploding star from the state into a small array (heat alone
# reads no state, so not for `SNThermalOnly`), the host computes the deposits from
# that array into the sparse buffer, and a kernel over the buffer's cells applies the
# limiter, each cell once. Why: the deposit is a few hundred cells of serial,
# order-free arithmetic per explosion, so staging the blocks on the host costs two
# copies of a few hundred cells (not of the grid), keeps the deposit's arithmetic, and
# so its exact conservation, the CPU's on every device, and needs no atomics. On the
# host's backends the same deposit reads the state in place (`_SNBlock`) and the
# buffer is applied by a loop, with no copies. A step without an explosion costs a
# loop over the stars on the host, a reduction over them on a device (`_sn_due`).
#
# Where Honghu differs from Quokka, on purpose:
# - The ejecta take the mass fractions of the gas they join (every mass scalar scales
#   with the density); Quokka adds nothing to its scalars unless a yield is set.
# - Ejecta that would land outside a non-periodic box are counted in
#   `sim.diag.sn_mass_lost`, and their energy in `sim.diag.sn_energy_lost`; Quokka
#   drops them uncounted. Their momentum is dropped uncounted.
# - A simulation holds one particle type with supernova feedback, and its cells must be
#   cubic: each type's set applies its own buffer, and the weights are a sphere's.
# - The state is floored before a deposit, which divides by the density; Quokka's
#   `FixupState` runs before its particle-mesh step.

"""
    SN_PROGENITOR, SN_REMNANT

Values of the particle component `stage` ([`PARTICLE_COMPONENTS`](@ref)): a star that
will explode as a supernova, and what is left after it has. They are Quokka's
`StellarEvolutionStage::SNProgenitor` and `SNRemnant` (1 and 2), so that particle
tables can be exchanged with Quokka. [`MassiveStar`](@ref) particles start as
`SN_PROGENITOR`.
"""
const SN_PROGENITOR = Int32(1)

"""
    SN_REMNANT

The `stage` of a star particle after its supernova (Quokka's `SNRemnant`, 2); see
[`SN_PROGENITOR`](@ref).
"""
const SN_REMNANT = Int32(2)

# The deposition kernel: the fraction of each cell of the 7^3 block around the star's
# cell that lies inside a sphere of radius 3 cells about the centre of that cell,
# divided by the sphere's volume (so the weights sum to 1). Indexed by the absolute
# offsets (|a|, |b|, |c|). Quokka's `stencil_weights_gpu`, digit for digit.
const SN_STENCIL = 3
const SN_STENCIL_VOLUME = 4 / 3 * pi * SN_STENCIL^3   # in cells
const _SN_WEIGHTS = (
    # |a| = 0
    0.00884198143074, 0.00884198143074, 0.00884198143074, 0.00416240696843,
    0.00884198143074, 0.00884198143074, 0.00884198143074, 0.00262865918549,
    0.00884198143074, 0.00884198143074, 0.00596795726055, 0.00005052308190,
    0.00416240696843, 0.00262865918549, 0.00005052308190, 0.00000000000000,
    # |a| = 1
    0.00884198143074, 0.00884198143074, 0.00884198143074, 0.00262865918549,
    0.00884198143074, 0.00884198143074, 0.00861063982859, 0.00119306623841,
    0.00884198143074, 0.00861063982859, 0.00400459528385, 0.00000136166514,
    0.00262865918549, 0.00119306623841, 0.00000136166514, 0.00000000000000,
    # |a| = 2
    0.00884198143074, 0.00884198143074, 0.00596795726055, 0.00005052308190,
    0.00884198143074, 0.00861063982859, 0.00400459528385, 0.00000136166514,
    0.00596795726055, 0.00400459528385, 0.00045652034325, 0.00000000000000,
    0.00005052308190, 0.00000136166514, 0.00000000000000, 0.00000000000000,
    # |a| = 3
    0.00416240696843, 0.00262865918549, 0.00005052308190, 0.00000000000000,
    0.00262865918549, 0.00119306623841, 0.00000136166514, 0.00000000000000,
    0.00005052308190, 0.00000136166514, 0.00000000000000, 0.00000000000000,
    0.00000000000000, 0.00000000000000, 0.00000000000000, 0.00000000000000)
@inline _sn_weight(a::Int, b::Int, c::Int) = @inbounds _SN_WEIGHTS[16abs(a)+4abs(b)+abs(c)+1]

# Quokka's `cloudy_H_mass_fraction`, the H mass fraction of its SN prescription.
const _SN_X_H = 1 / (1 + 0.1 * 3.971)
# The terminal momentum the shell-formation mass is calibrated to (Kim & Ostriker 2015).
const _SN_P_CANONICAL = 2.8e5 * CGS.M_sun * 1e5

"""
    AbstractSNScheme

How a supernova is put on the grid: [`SNThermalOnly`](@ref) or
[`SNThermalOrThermalMomentum`](@ref), Quokka's `particles.SN_scheme`. A
[`MassiveStar`](@ref) carries one.
"""
abstract type AbstractSNScheme end

"""
    SNThermalOnly(; E_sn = 1e51, M_ej = 10 M_sun, M_remnant_min = 1.4 M_sun)

The supernova scheme that deposits the ejecta mass `M_ej` (g), with the star's
velocity, and the energy `E_sn` (erg) plus the ejecta's kinetic energy, all as heat,
over a sphere of radius 3 cells. Quokka's `SN_thermal_only`. Right where the
Sedov-Taylor phase is resolved (the shell-formation radius is several kernel radii);
where it is not, the heat is radiated before it does work, and the remnant's momentum
is too small (overcooling). It is kept as the comparison for
[`SNThermalOrThermalMomentum`](@ref). The star keeps `max(M_remnant_min, m - M_ej)`.
"""
struct SNThermalOnly <: AbstractSNScheme
    E_sn::Float64
    M_ej::Float64
    M_remnant_min::Float64
end
SNThermalOnly(; E_sn=1e51, M_ej=10CGS.M_sun, M_remnant_min=1.4CGS.M_sun) =
    _check_sn(SNThermalOnly(E_sn, M_ej, M_remnant_min))

"""
    SNThermalOrThermalMomentum(; E_sn = 1e51, M_ej = 10 M_sun, M_remnant_min = 1.4 M_sun,
                               p_term = 2.8e5 M_sun km/s, p_exponent = -0.17,
                               X_H = 1/(1 + 0.1 × 3.971), smooth_velocity = true)

Quokka's default supernova scheme, `SN_thermal_or_thermal_momentum`, a variant of the
TIGRESS prescription (Kim & Ostriker 2017). From the gas mass in the kernel (a sphere
of radius 3 cells), `M_snr`, and the shell-formation mass
`M_sf = 1679 M_sun n_H^-0.26 (p_term / 2.8e5 M_sun km/s)^2`, it deposits, besides the
ejecta and the energy, a radial momentum `f p_term n_H^p_exponent`, with `f = 1` where
`M_snr ≥ M_sf` (the terminal momentum of an unresolved remnant), `f = 0.529 sqrt(M_snr/M_sf)`
down to `M_snr/M_sf = 0.027`, and `f = 0` (heat only) below. `n_H` is the kernel's
mean density times `X_H / m_u`. With `smooth_velocity`, the gas in the kernel is first
given its centre-of-mass velocity, which makes the deposit Galilean invariant. A
limiter then keeps the specific internal energy of every cell from falling. The
star keeps `max(M_remnant_min, m - M_ej)`.
"""
struct SNThermalOrThermalMomentum <: AbstractSNScheme
    E_sn::Float64
    M_ej::Float64
    M_remnant_min::Float64
    p_term::Float64
    p_exponent::Float64
    X_H::Float64
    smooth_velocity::Bool
end
function SNThermalOrThermalMomentum(; E_sn=1e51, M_ej=10CGS.M_sun, M_remnant_min=1.4CGS.M_sun,
                                    p_term=2.8e5 * CGS.M_sun * 1e5, p_exponent=-0.17,
                                    X_H=_SN_X_H, smooth_velocity::Bool=true)
    p_term > 0 || throw(ArgumentError("p_term must be positive, got $p_term"))
    0 < X_H <= 1 || throw(ArgumentError("X_H must be in (0, 1], got $X_H"))
    return _check_sn(SNThermalOrThermalMomentum(E_sn, M_ej, M_remnant_min, p_term, p_exponent, X_H,
                                                smooth_velocity))
end

function _check_sn(s::AbstractSNScheme)
    s.E_sn >= 0 || throw(ArgumentError("E_sn must be non-negative, got $(s.E_sn)"))
    s.M_ej > 0 || throw(ArgumentError("M_ej must be positive, got $(s.M_ej)"))
    s.M_remnant_min >= 0 || throw(ArgumentError("M_remnant_min must be non-negative, got $(s.M_remnant_min)"))
    return s
end

"""
    Ballistic()

The physics of particles that move at constant velocity: drifted, not kicked.
Internal: a [`MassiveStar`](@ref) that does not gravitate has it.
"""
struct Ballistic <: AbstractParticlePhysics end
required_components(::Ballistic) = (:vx, :vy, :vz)
_runs_on_device(::Ballistic) = true
moves_particles(::Ballistic) = true
function drift_particles!(ps, ::Ballistic, sim, dt)
    launch!(_particle_backend(sim), 1:length(ps), _drift_particle!, ps.x, ps.y, ps.z, ps.vx, ps.vy,
            ps.vz, dt, Val(sim.grid.active))
    return nothing
end

"""
    SNFeedback(scheme)

The physics of a star that explodes as a supernova: at the end of the step in which
its `death_time` falls, a particle at stage [`SN_PROGENITOR`](@ref) deposits its
supernova by `scheme` ([`AbstractSNScheme`](@ref)), loses its ejecta and becomes an
[`SN_REMNANT`](@ref). Internal: users pick [`MassiveStar`](@ref).
"""
struct SNFeedback{S<:AbstractSNScheme} <: AbstractParticlePhysics
    scheme::S
end
required_components(::SNFeedback) = (:mass, :vx, :vy, :vz, :death_time, :stage)
_runs_on_device(::SNFeedback) = true
_device_name(::SNFeedback) = "supernova feedback"

"""
    MassiveStar(; name = :star, scheme = SNThermalOrThermalMomentum(), gravitating = false)

A massive star that ends its life as a supernova: Quokka's SN progenitor particle (a
`Test` particle at stage `SNProgenitor`, or the high-mass member of a
`StochasticStellarPop`). Components `mass`, `vx`, `vy`, `vz`, `birth_time`,
`death_time` and `stage`; new particles start at stage [`SN_PROGENITOR`](@ref). At
the end of the step in which `death_time` falls, the star explodes by `scheme`
([`SNThermalOnly`](@ref) or [`SNThermalOrThermalMomentum`](@ref)). With
`gravitating = true` it also gravitates as a [`Gravitating`](@ref) particle does
(and needs a [`SelfGravity`](@ref)); otherwise it moves at constant velocity. Needs a
3D simulation with gas, in CGS units with `T = Float64`, and no Boris correction.
"""
struct MassiveStar{S<:AbstractSNScheme,G} <: AbstractParticleType
    name::Symbol
    scheme::S
end
MassiveStar(; name::Symbol=:star, scheme::AbstractSNScheme=SNThermalOrThermalMomentum(),
            gravitating::Bool=false) = MassiveStar{typeof(scheme),gravitating}(name, scheme)
particle_components(::Type{<:MassiveStar}) = (:mass, :vx, :vy, :vz, :birth_time, :death_time, :stage)
particle_physics(t::MassiveStar{S,true}) where {S} = (CICGravity(), SNFeedback(t.scheme))
particle_physics(t::MassiveStar{S,false}) where {S} = (Ballistic(), SNFeedback(t.scheme))
particle_defaults(::Type{<:MassiveStar}) = (stage=SN_PROGENITOR,)
function Base.show(io::IO, t::MassiveStar{S,G}) where {S,G}
    print(io, "MassiveStar(:", t.name, ", ", nameof(S), G ? ", gravitating)" : ")")
end

_is_sn_module(m) = m isa SNFeedback
_has_supernovae(pt::AbstractParticleType) = any(_is_sn_module, particle_physics(pt))

# What supernova feedback needs of a simulation; `particles` are the types, before their
# sets exist.
function _check_supernovae(particles, grid::CartesianGrid, hydro::Bool, boris, ::Type{T}) where {T}
    sn = filter(_has_supernovae, collect(particles))
    # each set applies its own buffer, so a second type would read the state after the
    # first type's deposit, and the result would depend on the order of the types
    length(sn) <= 1 ||
        throw(ArgumentError("a simulation holds at most one particle type with supernova " *
                            "feedback, got " * join((":$(pt.name)" for pt in sn), ", ")))
    for pt in sn
        what = "supernova feedback (:$(pt.name))"
        hydro || throw(ArgumentError("$what deposits into the gas: it needs hydro = true"))
        all(grid.active) || throw(ArgumentError("$what is three-dimensional: it needs n[d] > 1 in " *
                                                "every direction, got n = $(grid.n)"))
        # the kernel's weights are those of a sphere on cubic cells
        dx = grid.dx
        (isapprox(dx[1], dx[2]; rtol=1e-12) && isapprox(dx[1], dx[3]; rtol=1e-12)) ||
            throw(ArgumentError("$what needs cubic cells, the kernel's weights being those of " *
                                "a sphere on a cubic grid: got dx = $dx"))
        T === Float64 || throw(ArgumentError("$what is in CGS units, whose momenta overflow " *
                                             "Float32: it needs T = Float64, got $T"))
        boris === nothing || throw(ArgumentError("$what does not run with the Boris correction: its " *
                                                 "momentum deposit kicks rho u, not (rho + rho_A) u"))
    end
    return nothing
end

# --- the hook in the step -------------------------------------------------------------

particle_feedback!(ps, ::AbstractParticlePhysics, sim, t, dt) = nothing

"""
    particle_feedback!(sim, t, dt) -> sim

Let every particle that gives feedback to the gas do so for the step from `t` to
`t + dt`: a [`MassiveStar`](@ref) whose `death_time` is before `t + dt` explodes.
[`step!`](@ref) calls it after the closing gravity kick, at the end of the step, so
that the next step's time step is sized by the remnant and the cooling acts on it
only over that step.
"""
function particle_feedback!(sim, t, dt)
    _foreach(values(sim.particles)) do ps
        _foreach(m -> particle_feedback!(ps, m, sim, t, dt), _physics(ps))
    end
    return sim
end

# Whether star `p` explodes in a step that ends at `tend`.
@inline _sn_explodes(stage, death_time, tend) = stage == SN_PROGENITOR && tend > death_time
@inline _sn_due(p, stage, death_time, tend) = @inbounds Int(_sn_explodes(stage[p], death_time[p], tend))

function particle_feedback!(ps::ParticleSet{T}, m::SNFeedback, sim, t, dt) where {T}
    tend = t + dt
    np = length(ps)
    np == 0 && return nothing
    # On the host a loop over the stars; on a device a reduction where they live, one
    # number to the host. The host's branch makes no call on the abstractly typed
    # backend, so that a step without an explosion allocates nothing.
    nexp = _on_host(ps) ? count(p -> _sn_due(p, ps.stage, ps.death_time, T(tend)) == 1, 1:np) :
           launch_reduce(+, 0, _particle_backend(sim), 1:np, _sn_due, ps.stage, ps.death_time, T(tend))
    nexp == 0 && return nothing
    # floored first: the closing kick may follow an unrepaired last stage, and the
    # deposit reads the specific energy and velocity of every cell in its kernel
    enforce_state!(sim)
    s = m.scheme
    # The exploding stars, from a host copy of the particles (on a device, the particles
    # come to the host and back, not the grid): the ejecta are M_ej, or what the star
    # holds above M_remnant_min if that is less, so that the gas gains exactly the mass
    # the star loses.
    stars = _edit_on_host!(ps) do hps
        out = Vector{NTuple{7,Float64}}(undef, 0)
        sizehint!(out, nexp)
        for p in 1:length(hps)
            _sn_explodes(hps.stage[p], hps.death_time[p], tend) || continue
            m_ej = clamp(Float64(hps.mass[p]) - s.M_remnant_min, 0.0, s.M_ej)
            hps.stage[p] = SN_REMNANT
            hps.mass[p] -= T(m_ej)
            push!(out, (m_ej, Float64(hps.x[p]), Float64(hps.y[p]), Float64(hps.z[p]),
                        Float64(hps.vx[p]), Float64(hps.vy[p]), Float64(hps.vz[p])))
        end
        out
    end
    # On a device each composite star's block of the state is gathered; on the host the
    # deposit reads `sim.U` itself (`_SNBlock`), and heat alone reads no state at all.
    G = s isa SNThermalOnly || _host_backend(sim.hw.backend) ? nothing : _sn_gather(sim, stars)
    # The buffer holds only the cells the kernels touch, keyed by their linear interior
    # index, so a step with a supernova allocates by the number of explosions, not by
    # the grid.
    buf = Dict{Int,NTuple{NHYDRO,Float64}}()
    sizehint!(buf, length(stars) * (2SN_STENCIL + 1)^3)
    lost, elost = _sn_deposit_all!(buf, s, sim, stars, G)
    _sn_apply!(sim, buf, s)
    sim.diag.supernovae += length(stars)
    sim.diag.sn_mass_lost += lost
    sim.diag.sn_energy_lost += elost
    return nothing
end

# A function barrier: `G` is `nothing` or the gathered blocks, known here by its type.
function _sn_deposit_all!(buf, s, sim, stars, G)
    lost = 0.0
    elost = 0.0
    for (q, st) in enumerate(stars)
        xp = (st[2], st[3], st[4])
        B = G === nothing ? _SNBlock(sim, xp) : view(G, :, :, :, :, q)
        dm, de = _sn_deposit!(buf, s, sim, B, st[1], xp, (st[5], st[6], st[7]))
        lost += dm
        elost += de
    end
    return lost, elost
end

# Whether a backend runs on the host's memory, where the deposit reads and writes
# `sim.U` in place, with no gather and no copies.
_host_backend(be) = be isa Union{CPUThreads,CPUSerial}

# The 7^3 block about a star's cell read in place from a host state, indexed as a
# gathered block `G[v, a, b, c]` is (`_sn_gather`), the same cells read the same way.
struct _SNBlock{A}
    U::A
    c::NTuple{3,Int}
    per::NTuple{3,Bool}
    n::NTuple{3,Int}
    lo::NTuple{3,Int}
end
function _SNBlock(sim, xp)
    c, per = _sn_frame(sim, xp)
    return _SNBlock(sim.U, c, per, sim.grid.n, sim.grid.lo)
end
@inline function Base.getindex(B::_SNBlock, v::Int, a::Int, b::Int, c::Int)
    o = SN_STENCIL + 1
    i = B.lo[1] + _sn_read(B.c[1] + a - o, B.n[1], B.per[1])
    j = B.lo[2] + _sn_read(B.c[2] + b - o, B.n[2], B.per[2])
    k = B.lo[3] + _sn_read(B.c[3] + c - o, B.n[3], B.per[3])
    return @inbounds B.U[v, i, j, k]
end

# --- the gather: each exploding star's block of the state, from a device --------------

# The 7^3 block about the cell of each star in `stars`, `G[v, a, b, c, q]` the variable
# `v` of the cell at offset `(a, b, c) .- (SN_STENCIL + 1)` from star `q`'s cell, read
# where the deposit reads it (`_sn_read`): gathered by a kernel where the state lives and
# copied to the host, a few hundred cells per star.
function _sn_gather(sim, stars)
    g = sim.grid
    W = 2SN_STENCIL + 1
    nq = length(stars)
    C = Matrix{Int}(undef, 3, nq)
    per = (false, false, false)
    for (q, st) in enumerate(stars)
        c, per = _sn_frame(sim, (st[2], st[3], st[4]))
        C[1, q], C[2, q], C[3, q] = c
    end
    be = sim.hw.backend
    Gd = similar(sim.U, NHYDRO, W, W, W, nq)
    launch!(be, 1:W^3*nq, _sn_gather_cell!, Gd, sim.U, to_backend(be, C), per, g.n, g.lo)
    return _host_array(Gd)
end

@inline function _sn_gather_cell!(e, G, U, C, per::NTuple{3,Bool}, n::NTuple{3,Int}, lo::NTuple{3,Int})
    W = 2SN_STENCIL + 1
    r = e - 1
    a = r % W
    r ÷= W
    b = r % W
    r ÷= W
    c = r % W
    q = r ÷ W + 1
    @inbounds begin
        i = lo[1] + _sn_read(C[1, q] + a - SN_STENCIL, n[1], per[1])
        j = lo[2] + _sn_read(C[2, q] + b - SN_STENCIL, n[2], per[2])
        k = lo[3] + _sn_read(C[3, q] + c - SN_STENCIL, n[3], per[3])
        for v in 1:NHYDRO
            G[v, a+1, b+1, c+1, q] = U[v, i, j, k]
        end
    end
    return nothing
end

# --- the deposit into the buffer --------------------------------------------------

# The interior cell (0-based) that holds `x`; a star on the high face is in the last cell.
@inline _sn_cell(x, xlo, dx, n) = clamp(floor(Int, (x - xlo) / dx), 0, n - 1)

# Where cell `m` (0-based, possibly outside the box) is read and written along a
# direction: across a periodic face it wraps; otherwise a read takes the nearest
# interior cell and a deposit is dropped (`-1`).
@inline _sn_read(m, n, periodic) = periodic ? mod(m, n) : clamp(m, 0, n - 1)
@inline _sn_write(m, n, periodic) = periodic ? mod(m, n) : (0 <= m < n ? m : -1)

# The key of interior cell (i, j, k), 0-based, in the buffer.
@inline _sn_key(i, j, k, n) = 1 + i + n[1] * (j + n[2] * k)

@inline function _sn_add!(buf, key, d::NTuple{NHYDRO,Float64})
    buf[key] = get(buf, key, ntuple(_ -> 0.0, Val(NHYDRO))) .+ d
    return nothing
end

function _sn_frame(sim, xp)
    g = sim.grid
    c = ntuple(d -> _sn_cell(xp[d], g.xlo[d], g.dx[d], g.n[d]), 3)
    # a direction wraps only when both its faces are periodic, as a sink's zone does
    b = sim.boundaries
    per = (b.x[1] isa Periodic && b.x[2] isa Periodic, b.y[1] isa Periodic && b.y[2] isa Periodic,
           b.z[1] isa Periodic && b.z[2] isa Periodic)
    return c, per
end

# Thermal only: mass, the ejecta's momentum and E_sn plus their kinetic energy, by the
# kernel's weights. Returns the mass and the energy deposited outside the box.
function _sn_deposit!(buf, s::SNThermalOnly, sim, G, m_ej, xp, vp)
    g = sim.grid
    c, per = _sn_frame(sim, xp)
    vol = Float64(cellvolume(g))
    ek = m_ej * (vp[1]^2 + vp[2]^2 + vp[3]^2) / 2
    lost = 0.0
    elost = 0.0
    for kc in -SN_STENCIL:SN_STENCIL, jc in -SN_STENCIL:SN_STENCIL, ic in -SN_STENCIL:SN_STENCIL
        w = _sn_weight(ic, jc, kc)
        w > 0 || continue
        fw = w / vol
        i = _sn_write(c[1] + ic, g.n[1], per[1])
        j = _sn_write(c[2] + jc, g.n[2], per[2])
        k = _sn_write(c[3] + kc, g.n[3], per[3])
        if i < 0 || j < 0 || k < 0
            lost += m_ej * w
            elost += (s.E_sn + ek) * w
            continue
        end
        _sn_add!(buf, _sn_key(i, j, k, g.n),
                 (m_ej * fw, m_ej * vp[1] * fw, m_ej * vp[2] * fw, m_ej * vp[3] * fw, (s.E_sn + ek) * fw))
    end
    return lost, elost
end

"""
    sn_momentum_fraction(scheme, M_snr, n_H) -> (f, R_M)

The fraction `f` of the terminal momentum that [`SNThermalOrThermalMomentum`](@ref)
deposits for a remnant of mass `M_snr` (g, the gas in the kernel plus the ejecta) in
gas of `n_H` H nuclei per cm^3, and the ratio `R_M = M_snr / M_sf` to the
shell-formation mass that selects it: `f = 1` for `R_M ≥ 1`, `0.529 sqrt(R_M)` for
`0.027 < R_M < 1`, and 0 below.
"""
function sn_momentum_fraction(s::SNThermalOrThermalMomentum, M_snr, n_H)
    pr = s.p_term / _SN_P_CANONICAL
    M_sf = 1679 * CGS.M_sun * n_H^(-0.26) * pr^2
    RM = M_snr / M_sf
    f = RM >= 1 ? 1.0 : RM > 0.027 ? 0.529 * sqrt(RM) : 0.0
    return f, RM
end

# The composite scheme. Three departures from Quokka's `depositThermalKineticMomentumSNR`,
# all for exact conservation (the third is explained at `K_rel` below): the radial direction is taken from the kernel's centre
# (the centre of the star's cell), about which the weights are symmetric, so the radial
# momenta cancel for a star anywhere in its cell; and the centre-of-mass velocity is
# that of the gas in the cells it is given to (every cell of nonzero weight), so the
# reset adds exactly the ejecta's momentum. Quokka takes the direction from the star
# and the velocity from the weighted sums times V_K = 113 cells, where 251 are reset;
# a star half a cell off its centre then gives the gas a net momentum of 0.16 P_snr, and
# a runaway star at 100 km/s adds 2.2 times its ejecta's momentum.
function _sn_deposit!(buf, s::SNThermalOrThermalMomentum, sim, G, m_ej, xp, vp)
    g = sim.grid
    o = SN_STENCIL + 1   # the offset (0, 0, 0) in the gathered block `G` (`_sn_gather`)
    c, per = _sn_frame(sim, xp)
    vol = Float64(cellvolume(g))
    # The kernel-weighted mean density, which sets n_H and the remnant's mass, and the
    # mass and momentum of the gas in the cells the velocity reset acts on.
    rho_avg = 0.0
    M_set = 0.0
    K_set = 0.0
    P = (0.0, 0.0, 0.0)
    for kc in -SN_STENCIL:SN_STENCIL, jc in -SN_STENCIL:SN_STENCIL, ic in -SN_STENCIL:SN_STENCIL
        w = _sn_weight(ic, jc, kc)
        w > 0 || continue
        a, b, cc = o + ic, o + jc, o + kc
        @inbounds rho_avg += w * G[1, a, b, cc]
        # a cell outside a non-periodic box is read (clamped) but not reset
        (_sn_write(c[1] + ic, g.n[1], per[1]) < 0 || _sn_write(c[2] + jc, g.n[2], per[2]) < 0 ||
         _sn_write(c[3] + kc, g.n[3], per[3]) < 0) && continue
        @inbounds begin
            M_set += G[1, a, b, cc]
            K_set += (G[2, a, b, cc]^2 + G[3, a, b, cc]^2 + G[4, a, b, cc]^2) / (2G[1, a, b, cc])
            P = (P[1] + G[2, a, b, cc], P[2] + G[3, a, b, cc], P[3] + G[4, a, b, cc])
        end
    end
    n_H = rho_avg * s.X_H / CGS.m_u
    M_snr = rho_avg * SN_STENCIL_VOLUME * vol + m_ej
    f, _ = sn_momentum_fraction(s, M_snr, n_H)
    p_snr = s.p_term * n_H^s.p_exponent
    # written out: a closure here would capture `P`, which the loop above reassigns, and box it
    Mtot = M_set * vol + m_ej
    vcom = ((P[1] * vol + m_ej * vp[1]) / Mtot, (P[2] * vol + m_ej * vp[2]) / Mtot,
            (P[3] * vol + m_ej * vp[3]) / Mtot)
    ek = m_ej * (vp[1]^2 + vp[2]^2 + vp[3]^2) / 2
    # With the smoothing, each cell is given the kinetic energy of its own reset, and
    # the kinetic energy of gas and ejecta in their centre-of-mass frame, which the
    # reset releases, joins E_sn as heat spread by the weights: the total added is still
    # E_sn plus the ejecta's kinetic energy, and no cell's reset is starved of energy,
    # which would let the limiter scale its momentum and lose momentum.
    K_rel = s.smooth_velocity ? max(ek + K_set * vol - Mtot * (vcom[1]^2 + vcom[2]^2 + vcom[3]^2) / 2, 0.0) :
            ek
    lost = 0.0
    elost = 0.0
    for kc in -SN_STENCIL:SN_STENCIL, jc in -SN_STENCIL:SN_STENCIL, ic in -SN_STENCIL:SN_STENCIL
        w = _sn_weight(ic, jc, kc)
        w > 0 || continue
        fw = w / vol
        # from the kernel's centre to the centre of the cell
        dx, dy, dz = ic * g.dx[1], jc * g.dx[2], kc * g.dx[3]
        r = sqrt(dx^2 + dy^2 + dz^2)
        invr = r > 0 ? 1 / r : 0.0
        pm = f * p_snr * fw * invr
        prad = (pm * dx, pm * dy, pm * dz)
        drho = m_ej * fw
        a, b, cc = o + ic, o + jc, o + kc
        rho = Float64(G[1, a, b, cc])
        p = (Float64(G[2, a, b, cc]), Float64(G[3, a, b, cc]), Float64(G[4, a, b, cc]))
        if s.smooth_velocity
            rnew = rho + drho
            # the work of the radial momentum against the bulk motion, and the kinetic
            # energy of the reset to v_COM
            cross = vcom[1] * prad[1] + vcom[2] * prad[2] + vcom[3] * prad[3] +
                    rnew * (vcom[1]^2 + vcom[2]^2 + vcom[3]^2) / 2 - (p[1]^2 + p[2]^2 + p[3]^2) / (2rho)
            dp = (rnew * vcom[1] - p[1] + prad[1], rnew * vcom[2] - p[2] + prad[2],
                  rnew * vcom[3] - p[3] + prad[3])
        else
            cross = (p[1] * prad[1] + p[2] * prad[2] + p[3] * prad[3]) / rho
            dp = (prad[1] + m_ej * vp[1] * fw, prad[2] + m_ej * vp[2] * fw, prad[3] + m_ej * vp[3] * fw)
        end
        de = (s.E_sn + K_rel) * fw + cross
        i = _sn_write(c[1] + ic, g.n[1], per[1])
        j = _sn_write(c[2] + jc, g.n[2], per[2])
        k = _sn_write(c[3] + kc, g.n[3], per[3])
        if i < 0 || j < 0 || k < 0
            lost += drho * vol
            elost += de * vol
            continue
        end
        _sn_add!(buf, _sn_key(i, j, k, g.n), (drho, dp[1], dp[2], dp[3], de))
    end
    return lost, elost
end

# --- the buffer onto the state: the limiters ------------------------------------------

# Every buffered cell once, as a kernel over the buffer where the state lives: each
# work-item owns one cell, so the order is free and no add is atomic. The buffer is
# copied there, a few hundred cells per explosion.
function _sn_apply!(sim, buf, s::AbstractSNScheme)
    th = Val(s isa SNThermalOnly)
    g = sim.grid
    if _host_backend(sim.hw.backend)
        # on the host, the buffer is applied in place, with no copies
        for (key, d) in buf
            _sn_apply_entry!(key, sim.U, d, sim.B, sim.nscalars, g.lo, g.n, th)
        end
        return nothing
    end
    nk = length(buf)
    K = Vector{Int}(undef, nk)
    D = Matrix{Float64}(undef, NHYDRO, nk)
    for (q, (key, d)) in enumerate(buf)
        K[q] = key
        for v in 1:NHYDRO
            D[v, q] = d[v]
        end
    end
    be = sim.hw.backend
    launch!(be, 1:nk, _sn_apply_kernel!, sim.U, to_backend(be, K), to_backend(be, D), sim.B,
            sim.nscalars, g.lo, g.n, th)
    return nothing
end

@inline function _sn_apply_kernel!(q, U, K, D, bfield, ns, lo::NTuple{3,Int}, n::NTuple{3,Int}, th::Val)
    @inbounds _sn_apply_entry!(K[q], U, (D[1, q], D[2, q], D[3, q], D[4, q], D[5, q]), bfield, ns, lo, n, th)
    return nothing
end

# Applies the buffer's entry for the cell of key `key` (`_sn_key`).
@inline function _sn_apply_entry!(key1, U, d, bfield, ns, lo::NTuple{3,Int}, n::NTuple{3,Int}, th::Val)
    key = key1 - 1
    i, j, k = lo[1] + key % n[1], lo[2] + (key ÷ n[1]) % n[2], lo[3] + key ÷ (n[1] * n[2])
    _sn_apply_cell!(i, j, k, U, d, bfield, ns, th)
    return nothing
end

# The ejecta take the mass fractions of the gas they join, so every mass scalar grows
# with the density (Quokka adds nothing to its scalars unless a yield is set).
@inline function _sn_scalars!(U, i, j, k, ns, ratio)
    for n in 1:ns
        @inbounds U[NHYDRO+n, i, j, k] *= ratio
    end
end

@inline function _sn_apply_cell!(i, j, k, U::AbstractArray{T,4}, d, bfield, ns,
                                 ::Val{thermal}) where {T,thermal}
    drho, d1, d2, d3, dE = T(d[1]), T(d[2]), T(d[3]), T(d[4]), T(d[5])
    @inbounds begin
        rho = U[1, i, j, k]
        p1, p2, p3 = U[2, i, j, k], U[3, i, j, k], U[4, i, j, k]
        E = U[5, i, j, k]
    end
    rnew = rho + drho
    if thermal
        # Quokka's `addThermalOnlyBufferToState`: mass, energy and the ejecta's momentum added as they are
        n1, n2, n3, Enew = p1 + d1, p2 + d2, p3 + d3, E + dE
    else
        # Quokka's `addCompositeBufferToState`: the specific internal energy must not fall
        emag = magnetic_energy(bfield, i, j, k)
        eint_tmp = (E - (p1^2 + p2^2 + p3^2) / (2rho) - emag) / rho * rnew
        n1, n2, n3, Enew = p1 + d1, p2 + d2, p3 + d3, E + dE
        implied = eint_tmp + (n1^2 + n2^2 + n3^2) / (2rnew) + emag
        tol = 5 * eps(T)
        if implied <= Enew * (1 + tol)
            Enew = max(implied, Enew)
        else
            ekmax = Enew - eint_tmp - emag
            if ekmax < (p1^2 + p2^2 + p3^2) / (2rnew) * (1 + tol)
                # not even the old momentum fits: keep the temperature and the old velocity
                n1, n2, n3 = rnew * (p1 / rho), rnew * (p2 / rho), rnew * (p3 / rho)
                Enew = eint_tmp + (n1^2 + n2^2 + n3^2) / (2rnew) + emag
            else
                # the largest lambda in [0, 1] with |p + lambda dp|^2 / 2 rnew = ekmax
                a = d1^2 + d2^2 + d3^2
                lam = zero(T)
                if a > floatmin(T)
                    b = 2 * (p1 * d1 + p2 * d2 + p3 * d3)
                    c = p1^2 + p2^2 + p3^2 - 2rnew * ekmax
                    lam = (-b + sqrt(max(b^2 - 4a * c, zero(T)))) / (2a)
                end
                n1, n2, n3 = p1 + lam * d1, p2 + lam * d2, p3 + lam * d3
            end
        end
    end
    @inbounds begin
        U[1, i, j, k] = rnew
        U[2, i, j, k] = n1
        U[3, i, j, k] = n2
        U[4, i, j, k] = n3
        U[5, i, j, k] = Enew
    end
    _sn_scalars!(U, i, j, k, ns, rnew / rho)
    return nothing
end

"""
    radial_momentum(sim, center) -> Float64

The total radial momentum of the gas about `center`, `∫ ρ v · r̂ dV`, with `r̂` the unit
vector from `center` to each cell centre (zero in the cell at the centre). It measures
a supernova remnant's momentum, as in He et al. (2026), Sec. 4.4; on a periodic box
`r̂` points to the cell, not to its nearest periodic image. On a device it is a device
reduction, whose order of addition is the device's.
"""
function radial_momentum(sim, center)
    return sim.U isa Array ? _radial_momentum_host(sim, center) : _radial_momentum_device(sim, center)
end

function _radial_momentum_device(sim, center)
    g = sim.grid
    c = (Float64(center[1]), Float64(center[2]), Float64(center[3]))
    pr = launch_reduce(+, 0.0, sim.hw.backend, interior_box(g), _radial_momentum_cell, sim.U, g.xlo, g.dx,
                       g.lo, c)
    return pr * cellvolume(g)
end

@inline function _radial_momentum_cell(i, j, k, U, xlo, dx, lo, center)
    x = xlo[1] + (i - lo[1] + 0.5) * dx[1] - center[1]
    y = xlo[2] + (j - lo[2] + 0.5) * dx[2] - center[2]
    z = xlo[3] + (k - lo[3] + 0.5) * dx[3] - center[3]
    r = sqrt(x^2 + y^2 + z^2)
    r > 0 || return 0.0
    return @inbounds Float64((U[2, i, j, k] * x + U[3, i, j, k] * y + U[4, i, j, k] * z) / r)
end

function _radial_momentum_host(sim, center)
    g = sim.grid
    U = sim.U
    pr = 0.0
    @inbounds for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]
        x = cellcenter(g, i, j, k)
        dx, dy, dz = x[1] - center[1], x[2] - center[2], x[3] - center[3]
        r = sqrt(dx^2 + dy^2 + dz^2)
        r > 0 || continue
        pr += (U[2, i, j, k] * dx + U[3, i, j, k] * dy + U[4, i, j, k] * dz) / r
    end
    return pr * cellvolume(g)
end
