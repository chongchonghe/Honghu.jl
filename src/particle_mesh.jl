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

deposit_mass!(rhop, ps, ::AbstractParticlePhysics, geom) = nothing
function deposit_mass!(rhop, ps, ::CICGravity, geom)
    _deposit_cic!(rhop, ps.x, ps.y, ps.z, ps.mass, geom...)
    return nothing
end

# Serial, in particle order: a scatter that gives the same bits on any number of
# threads, with no atomics and none of Quokka's round-off stripping.
function _deposit_cic!(rhop::Array{T,3}, x, y, z, mass, xlo::NTuple{3,T}, dxinv::NTuple{3,T},
                       g::NTuple{3,Int}, invdV::T, ::Val{A}) where {T,A}
    @inbounds for p in eachindex(mass)
        i0, wx0, wx1 = _cic_axis(x[p], xlo[1], dxinv[1], g[1], A[1])
        j0, wy0, wy1 = _cic_axis(y[p], xlo[2], dxinv[2], g[2], A[2])
        k0, wz0, wz1 = _cic_axis(z[p], xlo[3], dxinv[3], g[3], A[3])
        m = mass[p] * invdV
        for c in 0:Int(A[3]), b in 0:Int(A[2]), a in 0:Int(A[1])
            w = (a == 0 ? wx0 : wx1) * (b == 0 ? wy0 : wy1) * (c == 0 ? wz0 : wz1)
            rhop[i0+a, j0+b, k0+c] += w * m
        end
    end
    return nothing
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
[`update_potential!`](@ref) before it decides whether to solve.
"""
function deposit_particles!(pm::ParticleMesh{T}, sim) where {T}
    rhop = pm.rhop
    fill!(rhop, zero(T))
    geom = _cic_geometry(sim.grid)
    _foreach(values(sim.particles)) do ps
        _foreach(m -> deposit_mass!(rhop, ps, m, geom), _physics(ps))
    end
    n, g = sim.grid.n, _ghosts(sim.grid.n)
    for d in 1:3
        g[d] == 0 && continue
        lo, hi = 1, n[d] + 2
        # periodic: onto the opposite interior cell; otherwise onto the adjacent one
        _fold_plane!(rhop, d, lo, pm.periodic[d] ? n[d] + 1 : 2)
        _fold_plane!(rhop, d, hi, pm.periodic[d] ? 2 : n[d] + 1)
    end
    return pm
end

# A[dst] += A[src], A[src] = 0 over the plane of index `src` along `d`, the whole
# extent of the other two directions (ghosts included, so that corners follow).
function _fold_plane!(A::Array{T,3}, d::Int, src::Int, dst::Int) where {T}
    s = size(A)
    @inbounds if d == 1
        for k in 1:s[3], j in 1:s[2]
            A[dst, j, k] += A[src, j, k]
            A[src, j, k] = zero(T)
        end
    elseif d == 2
        for k in 1:s[3], i in 1:s[1]
            A[i, dst, k] += A[i, src, k]
            A[i, src, k] = zero(T)
        end
    else
        for j in 1:s[2], i in 1:s[1]
            A[i, j, dst] += A[i, j, src]
            A[i, j, src] = zero(T)
        end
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

# The ghost layer of `acc`: a copy of the interior cell its deposit folds onto.
function _copy_plane!(A::Array{T,4}, d::Int, src::Int, dst::Int) where {T}
    s = size(A)
    @inbounds if d == 1
        for k in 1:s[4], j in 1:s[3], c in 1:3
            A[c, dst, j, k] = A[c, src, j, k]
        end
    elseif d == 2
        for k in 1:s[4], i in 1:s[2], c in 1:3
            A[c, i, dst, k] = A[c, i, src, k]
        end
    else
        for j in 1:s[3], i in 1:s[2], c in 1:3
            A[c, i, j, dst] = A[c, i, j, src]
        end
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
    launch!(CPUThreads(), interior_ranges(gw.solver), _accel_cell!, pm.acc, _potential(gw),
            inv2dx, _external_acceleration(sim), Val(g.active))
    n, gh = g.n, _ghosts(g.n)
    for d in 1:3
        gh[d] == 0 && continue
        _copy_plane!(pm.acc, d, pm.periodic[d] ? n[d] + 1 : 2, 1)
        _copy_plane!(pm.acc, d, pm.periodic[d] ? 2 : n[d] + 1, n[d] + 2)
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

kick_particles!(ps, ::AbstractParticlePhysics, acc, geom, dt) = nothing
function kick_particles!(ps, ::CICGravity, acc, geom, dt)
    launch!(CPUThreads(), 1:length(ps), _cic_kick_particle!, ps.vx, ps.vy, ps.vz, ps.x, ps.y,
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
    _foreach(values(sim.particles)) do ps
        _foreach(m -> kick_particles!(ps, m, acc, geom, dt), _physics(ps))
    end
    return sim
end
