# Particles: what a particle type is made of, and what moves them.
#
# The user picks particle types (`Gravitating()`, `Sink()`, `MassiveStar()`); each type
# defines in the source its components, taken from one fixed vocabulary, and its
# physics, composed of internal modules that declare the components they need. Its
# storage is a `NamedTuple` of `Vector`s keyed by the component names,
# so `ps.mass[i]` is resolved when the code compiles: the compiler assigns each
# type's "index" of a component, and nothing keeps index tables by hand. This is
# where Honghu departs from Quokka on purpose (`particle_types.hpp` keeps an
# `AMREX_ENUM` of indices per type); the algorithms (CIC, kick-drift-kick) are
# Quokka's, in `particle_mesh.jl` and `gravity.jl`.

"""
    PARTICLE_COMPONENTS

The vocabulary of particle components: every name a particle type
([`AbstractParticleType`](@ref)) may store, with its kind and meaning. The kind says what one particle stores: `:real`
one number of the simulation's float type, `:int` one `Int32`, `:group` one
number per radiation group (an `SVec` of them). A component that a new physics
module needs is added here, one line, before any type can use it.
"""
const PARTICLE_COMPONENTS = (
    x=(:real, "position along x"),
    y=(:real, "position along y"),
    z=(:real, "position along z"),
    mass=(:real, "mass"),
    vx=(:real, "velocity along x"),
    vy=(:real, "velocity along y"),
    vz=(:real, "velocity along z"),
    mdot=(:real, "mass accreted in the last step, over its length"),
    Lx=(:real, "angular momentum of the gas accreted, about the particle, along x"),
    Ly=(:real, "angular momentum of the gas accreted, about the particle, along y"),
    Lz=(:real, "angular momentum of the gas accreted, about the particle, along z"),
    birth_time=(:real, "time the particle was created"),
    death_time=(:real, "time the star ends its life (explodes, for a supernova progenitor)"),
    stage=(:int, "stellar evolution stage (`SN_PROGENITOR`, `SN_REMNANT`)"),
    # Later phases add a line each, for example
    #   luminosity = (:group, "luminosity in each radiation group"),
)

const _POSITIONS = (:x, :y, :z)

"""
    AbstractParticlePhysics

A physics module, the internal building block of a particle type's physics
([`particle_physics`](@ref)): what acts on its particles and what they do to the
grid. A module declares the components it reads and writes with
[`required_components`](@ref), and implements the hooks it takes part in
(`deposits_mass`, `moves_particles`, the kick and the drift); every hook has a
no-op fallback, so a new module touches no existing one, and one module (gravity)
serves every type that gravitates.
"""
abstract type AbstractParticlePhysics end

"""
    required_components(module) -> Tuple{Vararg{Symbol}}

The components a particle type must have for `module` to act on it, positions
aside (every type has them). A [`Simulation`](@ref) with a type whose
[`particle_components`](@ref) lack them is an `ArgumentError`.
"""
required_components(::AbstractParticlePhysics) = ()

"""
    CICGravity()

The physics of gravitating particles: their mass is deposited into the
right-hand side of the Poisson equation by cloud-in-cell weights, the
acceleration `-grad phi` is interpolated back to them by the same weights, and
they move by kick-drift-kick. Needs `:mass`, `:vx`, `:vy`, `:vz`, and a
[`SelfGravity`](@ref) in the simulation. Internal: users pick a type such as
[`Gravitating`](@ref).
"""
struct CICGravity <: AbstractParticlePhysics end
required_components(::CICGravity) = (:mass, :vx, :vy, :vz)

# The hooks. A module overrides the ones it takes part in.
deposits_mass(::AbstractParticlePhysics) = false
deposits_mass(::CICGravity) = true
moves_particles(::AbstractParticlePhysics) = false
moves_particles(::CICGravity) = true

# Whether a module's kernels run on a device (`on_backend` refuses a simulation with one
# that does not), and its name in the refusal.
_runs_on_device(::AbstractParticlePhysics) = false
_runs_on_device(::CICGravity) = true
_device_name(m::AbstractParticlePhysics) = string(nameof(typeof(m)))

"""
    AbstractParticleType

A kind of particle, the thing a user picks: `Simulation(particles = (Gravitating(),))`.
A type is a struct with a `name::Symbol` field (the key of `sim.particles`, the
lower-case type name by default) and its physical parameters, and two methods:
[`particle_components`](@ref) on the type, the components each particle stores
beyond its position, and [`particle_physics`](@ref) on the instance, the modules
that act on it. The list is open: a type defined this way outside the package
works as a built-in one, but its components must come from
[`PARTICLE_COMPONENTS`](@ref).

```julia
struct Tracer <: Honghu.AbstractParticleType
    name::Symbol
end
Tracer(; name = :tracer) = Tracer(name)
Honghu.particle_components(::Type{Tracer}) = (:mass,)
```
"""
abstract type AbstractParticleType end

"""
    particle_components(T::Type{<:AbstractParticleType}) -> Tuple{Vararg{Symbol}}

The components a particle of type `T` stores beyond its position (`:x`, `:y`,
`:z`, which every type has), names from [`PARTICLE_COMPONENTS`](@ref). Every type
defines it; `particle_components(Gravitating)` is `(:mass, :vx, :vy, :vz)`.
"""
function particle_components end

"""
    particle_physics(t::AbstractParticleType) -> Tuple

The physics modules ([`AbstractParticlePhysics`](@ref)) that act on particles of
type `t`, which may depend on its parameters. None by default: such particles
only sit where they are put.
"""
particle_physics(::AbstractParticleType) = ()

"""
    particle_defaults(T::Type{<:AbstractParticleType}) -> NamedTuple

The values [`add_particles!`](@ref) gives the components of a new particle of type `T`
that the call leaves out, where zero is not right: `(stage = SN_PROGENITOR,)` for a
[`MassiveStar`](@ref). Empty by default.
"""
particle_defaults(::Type{<:AbstractParticleType}) = NamedTuple()

"""
    Gravitating(; name = :gravitating)

Particles that gravitate with the gas, Quokka's CIC particles: point masses whose
mass enters the Poisson equation and which move in its potential (cloud-in-cell
deposit and interpolation, kick-drift-kick). Components `mass`, `vx`, `vy`, `vz`.
Needs a [`SelfGravity`](@ref) in the simulation. `name` keys `sim.particles`;
give two sets different names to have two populations.
"""
struct Gravitating <: AbstractParticleType
    name::Symbol
end
Gravitating(; name::Symbol=:gravitating) = Gravitating(name)
particle_components(::Type{Gravitating}) = (:mass, :vx, :vy, :vz)
particle_physics(::Gravitating) = (CICGravity(),)

# The components of a type, checked: in the vocabulary, none twice, and covering
# every module's needs. Positions first, for every type.
function _checked_components(pt::AbstractParticleType)
    name = pt.name
    comps = Tuple(particle_components(typeof(pt)))
    for c in comps
        c in _POSITIONS && throw(ArgumentError("particle type $(nameof(typeof(pt))): positions " *
                                               "are not listed in particle_components"))
        haskey(PARTICLE_COMPONENTS, c) ||
            throw(ArgumentError("particle type $(nameof(typeof(pt))): :$c is not in " *
                                "PARTICLE_COMPONENTS (known: $(join(keys(PARTICLE_COMPONENTS), ", ")))"))
    end
    allunique(comps) ||
        throw(ArgumentError("particle type $(nameof(typeof(pt))) lists a component twice: $comps"))
    phys = particle_physics(pt)
    allunique(map(typeof, phys)) ||
        throw(ArgumentError("particle type $(nameof(typeof(pt))) has a physics module twice"))
    for m in phys, c in required_components(m)
        c in comps || throw(ArgumentError("particle type $(nameof(typeof(pt))): " *
                                          "$(nameof(typeof(m))) needs the component :$c"))
    end
    return (_POSITIONS..., comps...)
end

"""
    ParticleSet

The particles of one type in a simulation: `sim.particles.<name>`. Each component
is a vector, read as a property: `ps.x` the vector of `x` positions, and on the CPU
`ps.mass[i]` the mass of particle `i`. After [`on_backend`](@ref) to a device the
vectors are the device's, which a kernel indexes and the host does not: copy one with
`Array(ps.mass)`, or move the simulation back. `length(ps)` is the number of particles.
`ps.type` is the type it was built from, with its parameters, and `ps.name` its
name. Built by [`Simulation`](@ref) from a particle type
([`AbstractParticleType`](@ref)); particles are added with [`add_particles!`](@ref)
and removed with [`remove_particles!`](@ref).
"""
struct ParticleSet{T<:AbstractFloat,PT<:AbstractParticleType,D<:NamedTuple}
    name::Symbol
    type::PT
    data::D
end

function _component_eltype(c::Symbol, ::Type{T}, ng::Int) where {T}
    kind = PARTICLE_COMPONENTS[c][1]
    kind === :real && return T
    kind === :int && return Int32
    return SVec{ng,T}
end

function ParticleSet(pt::AbstractParticleType, ::Type{T}, ngroups::Integer) where {T}
    comps = _checked_components(pt)
    for c in comps
        PARTICLE_COMPONENTS[c][1] === :group && ngroups < 1 &&
            throw(ArgumentError("particle type $(nameof(typeof(pt))): the component :$c has one " *
                                "value per radiation group, and the simulation has no radiation"))
    end
    vecs = map(c -> Vector{_component_eltype(c, T, Int(ngroups))}(), comps)
    data = NamedTuple{comps}(vecs)
    return ParticleSet{T,typeof(pt),typeof(data)}(pt.name, pt, data)
end

@inline function Base.getproperty(ps::ParticleSet, s::Symbol)
    (s === :name || s === :type || s === :data) && return getfield(ps, s)
    return getfield(getfield(ps, :data), s)
end
Base.propertynames(ps::ParticleSet) = (:name, :type, :data, keys(getfield(ps, :data))...)
Base.length(ps::ParticleSet) = length(getfield(ps, :data).x)
components(ps::ParticleSet) = keys(getfield(ps, :data))

function Base.show(io::IO, ps::ParticleSet)
    print(io, "ParticleSet(:", ps.name, ", ", ps.type, ", ", length(ps), " particles, components = ",
          components(ps), ")")
end

# `f` for each element of a tuple, unrolled, so that each call dispatches statically
# on its own element's type.
@inline _foreach(f::F, ::Tuple{}) where {F} = nothing
@inline _foreach(f::F, t::Tuple) where {F} = (f(first(t)); _foreach(f, Base.tail(t)))

has_particles(sim) = !isempty(sim.particles)

# Where the particle kernels run: where the gas's do.
_particle_backend(sim) = sim.hw.backend

# The set with its components where `backend` runs (`on_backend`): host `Vector`s, or
# a device's vectors, which the particle kernels take as they take the grid's arrays.
function _particle_set_to(backend::AbstractBackend, ps::ParticleSet{T}) where {T}
    data = map(v -> to_backend(backend, v), getfield(ps, :data))
    return ParticleSet{T,typeof(ps.type),typeof(data)}(ps.name, ps.type, data)
end

# Whether every component is a host `Vector`.
_on_host(ps::ParticleSet) = all(v -> v isa Array, values(getfield(ps, :data)))

# The set to read on the host: itself there, a copy from a device.
_host_set(ps::ParticleSet) = _on_host(ps) ? ps : _particle_set_to(CPUThreads(), ps)

# `f(hps)` on a host copy `hps` of a set whose components live on a device, every
# component then written back, resized: what an edit that adds, removes or reorders
# particles does there (`add_particles!`, `remove_particles!`), at the cost
# of a copy of the particles, not of the grid. On the host, `f(ps)` itself.
function _edit_on_host!(f::F, ps::ParticleSet) where {F}
    _on_host(ps) && return f(ps)
    hps = _particle_set_to(CPUThreads(), ps)
    r = f(hps)
    _foreach(keys(getfield(ps, :data))) do c
        dv, hv = getproperty(ps, c), getproperty(hps, c)
        length(dv) == length(hv) || resize!(dv, length(hv))
        copyto!(dv, hv)
    end
    return r
end
_physics(ps::ParticleSet) = particle_physics(ps.type)
_moves(ps::ParticleSet) = any(moves_particles, _physics(ps))
_deposits(ps::ParticleSet) = any(deposits_mass, _physics(ps))

"""
    add_particles!(sim, name; x, y, z, kwargs...) -> ParticleSet

Append particles to the type `name` of `sim`. Every keyword is a component of the
type, given as one value for all the new particles or a vector with one per
particle (all vectors of one length). The positions along the active directions
are required and must lie in the box, faces included; along an inactive direction
the default is the middle of the box. Any other component left out takes the type's
[`particle_defaults`](@ref), or zero. A keyword that is not a component of the type is an `ArgumentError`.
"""
function add_particles!(sim, name::Symbol; kwargs...)
    haskey(sim.particles, name) ||
        throw(ArgumentError("the simulation has no particle type :$name " *
                            "(it has $(join(keys(sim.particles), ", ")))"))
    ps = sim.particles[name]
    g = sim.grid
    comps = components(ps)
    for k in keys(kwargs)
        k in comps || throw(ArgumentError("particle type :$name has no component :$k"))
    end
    for d in 1:3
        g.active[d] && !haskey(kwargs, _POSITIONS[d]) &&
            throw(ArgumentError("add_particles! needs the position :$(_POSITIONS[d])"))
    end
    lens = [length(v) for v in values(kwargs) if v isa AbstractVector]
    np = isempty(lens) ? 1 : lens[1]
    all(==(np), lens) || throw(ArgumentError("add_particles!: vectors of different lengths $lens"))
    _value(v, i) = v isa AbstractVector ? v[i] : v
    for d in 1:3
        haskey(kwargs, _POSITIONS[d]) || continue
        v = kwargs[_POSITIONS[d]]
        for i in 1:np
            xi = _value(v, i)
            g.xlo[d] <= xi <= g.xhi[d] ||
                throw(ArgumentError("particle $i: $(_POSITIONS[d]) = $xi is outside the box " *
                                    "[$(g.xlo[d]), $(g.xhi[d])]"))
        end
    end
    _edit_on_host!(ps) do hps
        _append_particles!(hps, np, g, kwargs, _value)
    end
    return ps
end

function _append_particles!(ps, np, g, kwargs, value::F) where {F}
    n0 = length(ps)
    defaults = particle_defaults(typeof(ps.type))
    for c in components(ps)
        vec = getproperty(ps, c)
        resize!(vec, n0 + np)
        d = findfirst(==(c), _POSITIONS)
        default = d !== nothing ? (g.xlo[d] + g.xhi[d]) / 2 :
                  haskey(defaults, c) ? defaults[c] : zero(eltype(vec))
        for i in 1:np
            vec[n0+i] = haskey(kwargs, c) ? convert(eltype(vec), value(kwargs[c], i)) : default
        end
    end
    return nothing
end

"""
    remove_particles!(ps, keep) -> ps

Keep the particles of `ps` for which `keep[i]` is true, in their order, and drop
the rest.
"""
function remove_particles!(ps::ParticleSet, keep::AbstractVector{Bool})
    length(keep) == length(ps) ||
        throw(ArgumentError("keep has $(length(keep)) entries for $(length(ps)) particles"))
    k = Array(keep)             # in case `keep` aliases a component; on the host
    _edit_on_host!(hps -> _foreach(v -> keepat!(v, k), values(hps.data)), ps)
    return ps
end

# Copy particle `p` onto slot `w`, every component.
@inline _move_particle!(data::NamedTuple, w::Int, p::Int) =
    _foreach(v -> (@inbounds v[w] = v[p]; nothing), values(data))

# --- the drift and the boundaries ---------------------------------------------------

# Quokka's `driftParticles`: x += dt v, along the active directions only.
@inline function _drift_particle!(p, x, y, z, vx, vy, vz, dt, ::Val{A}) where {A}
    @inbounds begin
        A[1] && (x[p] += dt * vx[p])
        A[2] && (y[p] += dt * vy[p])
        A[3] && (z[p] += dt * vz[p])
    end
    return nothing
end

drift_particles!(ps, ::AbstractParticlePhysics, sim, dt) = nothing
function drift_particles!(ps, ::CICGravity, sim, dt)
    launch!(_particle_backend(sim), 1:length(ps), _drift_particle!, ps.x, ps.y, ps.z, ps.vx, ps.vy,
            ps.vz, dt, Val(sim.grid.active))
    return nothing
end

"""
    drift_particles!(sim, dt) -> sim

Move every particle that a physics module moves over `dt`, then apply the
particle boundaries. [`step!`](@ref) calls it after the hydrodynamic and
radiation advance.
"""
function drift_particles!(sim, dt)
    T = eltype(sim.U)
    _foreach(values(sim.particles)) do ps
        _foreach(m -> drift_particles!(ps, m, sim, T(dt)), _physics(ps))
        _moves(ps) && apply_particle_boundaries!(ps, sim)
    end
    return sim
end

const _PARTICLE_BCS = Union{Periodic,Outflow,Reflecting}

# The boundaries a simulation with moving particles may have.
function _check_particle_boundaries(b::Boundaries, g::CartesianGrid)
    bcs = (b.x, b.y, b.z)
    for d in 1:3, s in 1:2
        g.active[d] || continue
        bcs[d][s] isa _PARTICLE_BCS ||
            throw(ArgumentError("particles need Periodic, Outflow or Reflecting boundaries, " *
                                "got $(nameof(typeof(bcs[d][s]))) on face $s of direction $d"))
    end
end

"""
    apply_particle_boundaries!(ps, sim) -> ps

Apply the hydrodynamic boundaries to the particles of `ps` that have left the box:
across a [`Periodic`](@ref) face the position wraps, across a
[`Reflecting`](@ref) one it is mirrored and the normal velocity flips, and across
an [`Outflow`](@ref) one the particle is removed, its count, mass and momentum
added to `sim.diag`. A particle on a face is inside. Particles keep their order.
"""
function apply_particle_boundaries!(ps::ParticleSet{T}, sim) where {T}
    _particle_backend(sim) isa _HostBackend || return _device_particle_bcs!(ps, sim)
    np = length(ps)
    w, lost, mlost, plost = _particle_bcs!(ps, sim.grid, sim.boundaries)
    if w != np
        _foreach(v -> resize!(v, w), values(ps.data))
        _count_lost!(sim, lost, mlost, plost)
    end
    return ps
end

function _count_lost!(sim, lost, mlost, plost)
    sim.diag.particles_lost += lost
    sim.diag.particle_mass_lost += mlost
    sim.diag.particle_momentum_lost = sim.diag.particle_momentum_lost .+ plost
    return nothing
end

# On a device: the boundaries of every particle as a kernel over the particles, which
# flags those that have left through an outflow face; then, only if one has, the
# survivors gathered in order (`findall`, `v[keep]`), and the lost mass and momentum
# summed, all with the device's generic array operations. The flags cost one `any` per
# step. The sums add in the device's order, so the diagnostics agree with the CPU's to
# round-off.
function _device_particle_bcs!(ps::ParticleSet, sim)
    g, b = sim.grid, sim.boundaries
    np = length(ps)
    np == 0 && return ps
    out = similar(ps.x, Bool, np)
    launch!(_particle_backend(sim), 1:np, _particle_bc_flag!, out, ps.x, ps.y, ps.z, ps.vx,
            ps.vy, ps.vz, g.xlo, g.xhi, _active_bc(b.x, g.active[1]), _active_bc(b.y, g.active[2]),
            _active_bc(b.z, g.active[3]))
    any(out) || return ps
    keep = findall(!, out)
    w = length(keep)
    mlost = mapreduce(_lost_value, +, ps.mass, out; init=0.0)
    plost = (mapreduce(_lost_value, +, ps.mass, ps.vx, out; init=0.0),
             mapreduce(_lost_value, +, ps.mass, ps.vy, out; init=0.0),
             mapreduce(_lost_value, +, ps.mass, ps.vz, out; init=0.0))
    # a gather into a new vector, then into the set's own (whose identity the set keeps)
    _foreach(values(getfield(ps, :data))) do v
        kept = v[keep]
        resize!(v, w)
        copyto!(v, kept)
        return nothing
    end
    _count_lost!(sim, np - w, mlost, plost)
    return ps
end

@inline _lost_value(m, out::Bool) = out ? Float64(m) : 0.0
@inline _lost_value(m, v, out::Bool) = out ? Float64(m) * Float64(v) : 0.0

# A direction's boundaries as the kernel takes them, `nothing` along an inactive one.
_active_bc(bc, active::Bool) = active ? bc : nothing

@inline function _particle_bc_flag!(p, out, x, y, z, vx, vy, vz, xlo, xhi, bx, by, bz)
    o = false
    @inbounds begin
        bx === nothing || (o |= _particle_bc!(x, vx, p, xlo[1], xhi[1], bx))
        by === nothing || (o |= _particle_bc!(y, vy, p, xlo[2], xhi[2], by))
        bz === nothing || (o |= _particle_bc!(z, vz, p, xlo[3], xhi[3], bz))
        out[p] = o
    end
    return nothing
end

# The boundaries of every particle, compacting the survivors in place. The three
# directions are written out so that each face's condition is a constant type.
function _particle_bcs!(ps::ParticleSet{T}, g::CartesianGrid{T}, b::Boundaries) where {T}
    w = 0
    lost = 0
    mlost = 0.0
    plost = (0.0, 0.0, 0.0)
    @inbounds for p in 1:length(ps)
        out = false
        g.active[1] && (out |= _particle_bc!(ps.x, ps.vx, p, g.xlo[1], g.xhi[1], b.x))
        g.active[2] && (out |= _particle_bc!(ps.y, ps.vy, p, g.xlo[2], g.xhi[2], b.y))
        g.active[3] && (out |= _particle_bc!(ps.z, ps.vz, p, g.xlo[3], g.xhi[3], b.z))
        if out
            lost += 1
            m = Float64(ps.mass[p])
            mlost += m
            plost = plost .+ (m * ps.vx[p], m * ps.vy[p], m * ps.vz[p])
            continue
        end
        w += 1
        w != p && _move_particle!(ps.data, w, p)
    end
    return w, lost, mlost, plost
end

# One direction of one particle; returns whether the particle has left the box.
@inline function _particle_bc!(x::AbstractVector{T}, v::AbstractVector{T}, p::Int, xlo::T, xhi::T,
                               bc) where {T}
    xp = x[p]
    if xp < xlo
        return _particle_bc_face!(x, v, p, xlo, xhi, xlo, bc[1])
    elseif xp > xhi || (xp == xhi && bc[2] isa Periodic)
        return _particle_bc_face!(x, v, p, xlo, xhi, xhi, bc[2])
    end
    return false
end

@inline _particle_bc_face!(x, v, p, xlo, xhi, face, ::Outflow) = true
@inline function _particle_bc_face!(x, v, p, xlo, xhi, face, ::Reflecting)
    x[p] = 2face - x[p]
    v[p] = -v[p]
    return false
end
@inline function _particle_bc_face!(x::AbstractVector{T}, v, p, xlo, xhi, face, ::Periodic) where {T}
    L = xhi - xlo
    xp = xlo + mod(x[p] - xlo, L)
    x[p] = xp < xhi ? xp : xlo           # mod can round up to L
    return false
end

# --- the time step and the totals --------------------------------------------------------

# Quokka's particle time step (`computeTimestepAtLevel`): `cfl` times the smallest
# active cell size over the largest particle speed, over the particles that move.
# Taken only if that speed exceeds 1e-5 dx_min / dt_other, which is zero when nothing
# else limits the step. The speed is over the active components: a velocity along an
# inactive direction moves nothing.
function particle_timestep(sim, dt_other)
    g = sim.grid
    T = eltype(sim.U)
    dxmin = minimum(g.dx[d] for d in 1:3 if g.active[d])
    be = _particle_backend(sim)
    vmax = _foldtypes((a, ps) -> max(a, _vmax(be, ps, g.active)), values(sim.particles), zero(T))
    vmax > T(1e-5) * dxmin / dt_other || return T(Inf)
    return sim.cfl_particles * dxmin / vmax
end

# The largest speed of a set, a `max` (exact in any order) over its particles.
function _vmax(be, ps::ParticleSet{T}, act::NTuple{3,Bool}) where {T}
    _moves(ps) || return zero(T)
    return launch_reduce(max, zero(T), be, 1:length(ps), _particle_speed, ps.vx,
                         ps.vy, ps.vz, Val(act))
end

@inline function _particle_speed(p, vx::AbstractVector{T}, vy, vz, ::Val{A}) where {T,A}
    @inbounds v2 = (A[1] ? vx[p]^2 : zero(T)) + (A[2] ? vy[p]^2 : zero(T)) +
                   (A[3] ? vz[p]^2 : zero(T))
    return sqrt(v2)
end

# `op(op(init, t[1]), t[2])...`, unrolled over a tuple of particle sets.
@inline _foldtypes(op::F, ::Tuple{}, init) where {F} = init
@inline _foldtypes(op::F, t::Tuple, init) where {F} = _foldtypes(op, Base.tail(t), op(init, first(t)))

"""
    particle_totals(sim) -> (; mass, momentum, kinetic_energy)

The mass, momentum and kinetic energy of all particles with mass and velocity
together (the types with [`CICGravity`](@ref)). With [`conserved_totals`](@ref)
it gives the totals of gas plus particles.
"""
function particle_totals(sim)
    T = eltype(sim.U)
    z = (zero(T), zero(T), zero(T), zero(T), zero(T))
    m, px, py, pz, ek = _foldtypes((a, ps) -> a .+ _totals(ps), values(sim.particles), z)
    return (mass=m, momentum=(px, py, pz), kinetic_energy=ek)
end

# A diagnostic: on a device the set's mass and velocities are copied to the host first.
function _totals(ps::ParticleSet{T}) where {T}
    m = px = py = pz = ek = zero(T)
    _deposits(ps) || return (m, px, py, pz, ek)
    mass, vx, vy, vz = map(_host_array, (ps.mass, ps.vx, ps.vy, ps.vz))
    @inbounds for p in 1:length(ps)
        mp = mass[p]
        m += mp
        px += mp * vx[p]
        py += mp * vy[p]
        pz += mp * vz[p]
        ek += mp * (vx[p]^2 + vy[p]^2 + vz[p]^2) / 2
    end
    return (m, px, py, pz, ek)
end
