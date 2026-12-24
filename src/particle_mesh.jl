# The particles' side of self-gravity: their mass deposited into the Poisson source
# by cloud-in-cell (CIC) weights, and the acceleration interpolated back to them by
# the same weights. Quokka's `MassDeposition` and `kickParticles`, both on AMReX's
# `ParticleInterpolator::Linear`.
#
# Interpolation is the transpose of deposition, at the boundaries too: the ghost layer
# of the deposit is folded back onto the interior cell that the ghost layer of the
# acceleration copies (the opposite one across a periodic direction, the adjacent one
# across any other). So the total momentum the kick gives the gas and the particles
# is the sum of rho_tot g over the cells, which vanishes on a periodic box, and a lone
# particle feels no force from itself. Quokka instead drops the mass that lands in a
# non-periodic ghost cell and gives the particles a field from phi = 0 there.
#
# Arrays here are in the index space of the potential: interior `1+g : n+g` with
# `g = _ghosts(n)`, one ghost layer per active direction.

# One direction of a CIC stencil: the potential index of the left cell and the two
# weights. AMReX's arithmetic, `l = (x - xlo) / dx + 1/2`, left cell `floor(l) - 1`
# counted from zero, so a particle at a cell centre puts all its weight on that cell.
# An inactive direction has one cell and weight one.
@inline function _cic_axis(x::T, xlo::T, dxinv::T, g::Int, active::Bool) where {T}
    active || return (1, one(T), zero(T))
    l = (x - xlo) * dxinv + T(0.5)
    f = floor(l)
    w1 = l - f
    return (unsafe_trunc(Int, f) + g, one(T) - w1, w1)
end

# --- the deposit -------------------------------------------------------------------

# How a deposit adds into a cell: a plain `+=` where one task deposits every particle in
# order (the host), an atomic add where the particles run concurrently (a device; the
# method is `HonghuKernelAbstractionsExt`'s, by Atomix, which CUDA and ROCm both
# support). Any kernel that scatters from particles into the grid takes one, so that
# it runs on both.
struct _PlainAdd end
_scatter_adder(::AbstractBackend) = _PlainAdd()
@inline _scatter_add!(::_PlainAdd, A, i, j, k, v) = (@inbounds A[i, j, k] += v; nothing)

# The backend a scatter runs on: one task on the host, in particle order, so that the
# bits are those of any thread count with no atomics; the device's own threads, with
# atomic adds, on a device.
_scatter_backend(::_HostBackend) = CPUSerial()
_scatter_backend(b::AbstractBackend) = b

deposit_mass!(rhop, ps, ::AbstractParticlePhysics, geom, be, dep, off) = nothing
function deposit_mass!(rhop, ps, ::CICGravity, geom, be, dep, off)
    launch!(_scatter_backend(be), 1:length(ps), _deposit_particle!, rhop, ps.x, ps.y, ps.z,
            ps.mass, dep, off, _scatter_adder(be), geom...)
    return nothing
end

# The cloud-in-cell deposit of particle `p`, and its position and mass recorded in `dep`
# from `off + 1` (`ParticleMesh.deposited`).
@inline function _deposit_particle!(p, rhop::AbstractArray{T,3}, x, y, z, mass, dep, off::Int,
                                    add, xlo::NTuple{3,T}, dxinv::NTuple{3,T}, g::NTuple{3,Int},
                                    invdV::T, ::Val{A}) where {T,A}
    @inbounds begin
        xp, yp, zp, mp = x[p], y[p], z[p], mass[p]
        i0, wx0, wx1 = _cic_axis(xp, xlo[1], dxinv[1], g[1], A[1])
        j0, wy0, wy1 = _cic_axis(yp, xlo[2], dxinv[2], g[2], A[2])
        k0, wz0, wz1 = _cic_axis(zp, xlo[3], dxinv[3], g[3], A[3])
        m = mp * invdV
        for c in 0:Int(A[3]), b in 0:Int(A[2]), a in 0:Int(A[1])
            w = (a == 0 ? wx0 : wx1) * (b == 0 ? wy0 : wy1) * (c == 0 ? wz0 : wz1)
            _scatter_add!(add, rhop, i0 + a, j0 + b, k0 + c, w * m)
        end
        q = off + 4(p - 1)
        dep[q+1] = xp
        dep[q+2] = yp
        dep[q+3] = zp
        dep[q+4] = mp
    end
    return nothing
end

# Whether particle `p` has moved or changed its mass since the deposit `dep` records.
@inline function _particle_changed(p, x, y, z, mass, dep, off::Int)
    q = off + 4(p - 1)
    @inbounds return !(isequal(x[p], dep[q+1]) & isequal(y[p], dep[q+2]) &
                       isequal(z[p], dep[q+3]) & isequal(mass[p], dep[q+4]))
end

# What the CIC kernels need of the grid, in the potential's index space.
function _cic_geometry(grid::CartesianGrid{T}) where {T}
    dxinv = ntuple(d -> grid.active[d] ? 1 / grid.dx[d] : zero(T), 3)
    return (grid.xlo, dxinv, _ghosts(grid.n), 1 / cellvolume(grid), Val(grid.active))
end

"""
    deposit_particles!(pm, sim) -> pm

The cloud-in-cell density of every particle whose physics deposits mass, into
`pm.rhop` (the potential's index space), its ghost layer folded back onto the
interior so that the deposit holds the particles' mass exactly. Called by
[`update_potential!`](@ref) before it decides whether to solve, when a particle has
moved, changed its mass, or come or gone since the last deposit.
"""
function deposit_particles!(pm::ParticleMesh{T}, sim) where {T}
    rhop, dep = pm.rhop, pm.deposited
    be = _particle_backend(sim)
    ntot = _foldtypes((a, ps) -> a + (_deposits(ps) ? length(ps) : 0), values(sim.particles), 0)
    length(dep) == 4ntot || resize!(dep, 4ntot)
    fill!(rhop, zero(T))
    geom = _cic_geometry(sim.grid)
    _foldtypes(values(sim.particles), 0) do off, ps
        _deposits(ps) || return off
        _foreach(m -> deposit_mass!(rhop, ps, m, geom, be, dep, off), _physics(ps))
        return off + 4length(ps)
    end
    n, g = sim.grid.n, _ghosts(sim.grid.n)
    # periodic: onto the opposite interior cell; otherwise onto the adjacent one
    g[1] > 0 && _fold_planes!(be, rhop, Val(1), n[1], pm.periodic[1])
    g[2] > 0 && _fold_planes!(be, rhop, Val(2), n[2], pm.periodic[2])
    g[3] > 0 && _fold_planes!(be, rhop, Val(3), n[3], pm.periodic[3])
    return pm
end

# The deposit, unless every particle in it is where it was, with the mass it had: the
# density is then the one `pm.rhop` holds, and the solve it was made for is kept.
function _deposit_if_moved!(pm::ParticleMesh, sim)
    _particles_changed(pm, sim) || return pm
    return deposit_particles!(pm, sim)
end

function _particles_changed(pm::ParticleMesh, sim)
    dep = pm.deposited
    be = _particle_backend(sim)
    ntot = _foldtypes((a, ps) -> a + (_deposits(ps) ? length(ps) : 0), values(sim.particles), 0)
    length(dep) == 4ntot || return true
    changed, _ = _foldtypes(values(sim.particles), (false, 0)) do (c, off), ps
        (c || !_deposits(ps)) && return (c, off)
        np = length(ps)
        c = launch_reduce(|, false, be, 1:np, _particle_changed, ps.x, ps.y, ps.z,
                          ps.mass, dep, off)
        return (c, off + 4np)
    end
    return changed
end

# The ghost planes of `A` along `D` folded onto the interior: the low one (index 1) onto
# `n + 1` across a periodic direction, `2` otherwise, and the high one (`n + 2`) onto
# `2` or `n + 1`.
function _fold_planes!(be, A::AbstractArray{T,3}, ::Val{D}, n::Int, periodic::Bool) where {T,D}
    _fold_plane!(be, A, Val(D), 1, periodic ? n + 1 : 2)
    _fold_plane!(be, A, Val(D), n + 2, periodic ? 2 : n + 1)
    return nothing
end

# A[dst] += A[src], A[src] = 0 over the plane of index `src` along `D`, the whole extent
# of the other two directions (ghosts included, so that corners follow).
function _fold_plane!(be, A::AbstractArray{T,3}, ::Val{D}, src::Int, dst::Int) where {T,D}
    launch!(_mesh_plane_backend(be), _plane_box(size(A), D, src), _fold_cell!, A, Val(D), dst - src)
    return nothing
end

# A plane is one task on the host (a threaded launch over a plane costs more in tasks
# than its work) and the device's own workgroup there (`_plane_backend`), where a 3D
# workgroup box would leave most of it idle.
_mesh_plane_backend(::_HostBackend) = CPUSerial()
_mesh_plane_backend(b::AbstractBackend) = _plane_backend(b)

_plane_box(s, D, src) = ntuple(d -> d == D ? (src:src) : (1:s[d]), 3)
@inline _shift(::Val{1}, s) = (s, 0, 0)
@inline _shift(::Val{2}, s) = (0, s, 0)
@inline _shift(::Val{3}, s) = (0, 0, s)

@inline function _fold_cell!(i, j, k, A::AbstractArray{T,3}, ::Val{D}, s::Int) where {T,D}
    di, dj, dk = _shift(Val(D), s)
    @inbounds begin
        v = A[i, j, k]
        w = A[i+di, j+dj, k+dk]
        A[i+di, j+dj, k+dk] = w + v
        A[i, j, k] = zero(T)
    end
    return nothing
end

# --- the acceleration and the kick -----------------------------------------------------

# g = -grad phi at a cell centre plus the uniform external field, the gas kick's
# arithmetic to the bit, so the gas and the particles feel the same field.
@inline function _accel_cell!(i, j, k, acc, phi, inv2dx::NTuple{3,T}, gext::NTuple{3,T},
                              ::Val{A}) where {T,A}
    @inbounds begin
        acc[1, i, j, k] = (A[1] ? -(phi[i+1, j, k] - phi[i-1, j, k]) * inv2dx[1] : zero(T)) + gext[1]
        acc[2, i, j, k] = (A[2] ? -(phi[i, j+1, k] - phi[i, j-1, k]) * inv2dx[2] : zero(T)) + gext[2]
        acc[3, i, j, k] = (A[3] ? -(phi[i, j, k+1] - phi[i, j, k-1]) * inv2dx[3] : zero(T)) + gext[3]
    end
    return nothing
end

# The ghost layer of `acc` along `d`: a copy of the interior cell its deposit folds onto,
# plane `src` copied onto plane `dst`.
function _copy_plane!(be, A::AbstractArray{T,4}, d::Int, src::Int, dst::Int) where {T}
    be = _mesh_plane_backend(be)
    box = _plane_box(size(A)[2:4], d, dst)
    if d == 1
        launch!(be, box, _copy_acc_cell!, A, Val(1), src - dst)
    elseif d == 2
        launch!(be, box, _copy_acc_cell!, A, Val(2), src - dst)
    else
        launch!(be, box, _copy_acc_cell!, A, Val(3), src - dst)
    end
    return nothing
end

@inline function _copy_acc_cell!(i, j, k, A, ::Val{D}, s::Int) where {D}
    di, dj, dk = _shift(Val(D), s)
    @inbounds begin
        a1, a2, a3 = A[1, i+di, j+dj, k+dk], A[2, i+di, j+dj, k+dk], A[3, i+di, j+dj, k+dk]
        A[1, i, j, k] = a1
        A[2, i, j, k] = a2
        A[3, i, j, k] = a3
    end
    return nothing
end

"""
    particle_acceleration!(pm, sim) -> acc

The cell-centred gravitational acceleration `pm.acc`, `(3, i, j, k)` in the
potential's index space, over the interior and its ghost layer, from the current
potential, plus the uniform `external_gravity` of the simulation. The particles' kick
interpolates it.
"""
function particle_acceleration!(pm::ParticleMesh{T}, sim) where {T}
    g, gw = sim.grid, sim.gw
    inv2dx = ntuple(d -> g.active[d] ? 1 / (2g.dx[d]) : zero(T), 3)
    be = _backend(gw.solver)
    launch!(be, interior_ranges(gw.solver), _accel_cell!, pm.acc, _potential(gw),
            inv2dx, _external_acceleration(sim), Val(g.active))
    n, gh = g.n, _ghosts(g.n)
    for d in 1:3
        gh[d] == 0 && continue
        _copy_plane!(be, pm.acc, d, pm.periodic[d] ? n[d] + 1 : 2, 1)
        _copy_plane!(be, pm.acc, d, pm.periodic[d] ? 2 : n[d] + 1, n[d] + 2)
    end
    return pm.acc
end

# Quokka's `kickParticles`: the CIC average of g at the particle, v += dt g.
@inline function _cic_kick_particle!(p, vx, vy, vz, x, y, z, acc, dt::T, xlo::NTuple{3,T},
                                     dxinv::NTuple{3,T}, g::NTuple{3,Int}, invdV,
                                     ::Val{A}) where {T,A}
    @inbounds begin
        i0, wx0, wx1 = _cic_axis(x[p], xlo[1], dxinv[1], g[1], A[1])
        j0, wy0, wy1 = _cic_axis(y[p], xlo[2], dxinv[2], g[2], A[2])
        k0, wz0, wz1 = _cic_axis(z[p], xlo[3], dxinv[3], g[3], A[3])
        ax = ay = az = zero(T)
        for c in 0:Int(A[3]), b in 0:Int(A[2]), a in 0:Int(A[1])
            w = (a == 0 ? wx0 : wx1) * (b == 0 ? wy0 : wy1) * (c == 0 ? wz0 : wz1)
            ax += w * acc[1, i0+a, j0+b, k0+c]
            ay += w * acc[2, i0+a, j0+b, k0+c]
            az += w * acc[3, i0+a, j0+b, k0+c]
        end
        vx[p] += dt * ax
        vy[p] += dt * ay
        vz[p] += dt * az
    end
    return nothing
end

kick_particles!(ps, ::AbstractParticlePhysics, acc, geom, dt, be=CPUThreads()) = nothing
function kick_particles!(ps, ::CICGravity, acc, geom, dt, be=CPUThreads())
    launch!(be, 1:length(ps), _cic_kick_particle!, ps.vx, ps.vy, ps.vz, ps.x, ps.y,
            ps.z, acc, dt, geom...)
    return nothing
end

"""
    kick_particles!(pm, sim, dt) -> sim

Kick every gravitating particle by the acceleration of the current potential
over `dt`. [`apply_gravity!`](@ref) calls it after the gas kick, with the same
potential.
"""
function kick_particles!(pm::ParticleMesh{T}, sim, dt::T) where {T}
    acc = particle_acceleration!(pm, sim)
    geom = _cic_geometry(sim.grid)
    be = _particle_backend(sim)
    _foreach(values(sim.particles)) do ps
        _foreach(m -> kick_particles!(ps, m, acc, geom, dt, be), _physics(ps))
    end
    return sim
end
