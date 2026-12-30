# Self-gravity: the Poisson equation `lap phi = 4 pi G rho` solved on the
# simulation's grid, and the momentum and energy kicks `-rho grad phi`.
#
# The potential's boundaries follow the hydro ones as in Quokka
# (`calculateGpotAllLevels`): with a periodic direction, periodic there and phi = 0
# elsewhere; with none, isolated. One FFT solver (`fft_poisson.jl`) covers them all;
# with `solver = :multigrid` the isolated ones are James's method (`openbc.jl`). The
# kick is Quokka's `applyPoissonGravityAtLevel`. Where it is applied is not: Quokka
# solves once after the step and kicks a full dt, Honghu kicks dt/2 before the
# advance and dt/2 after it (Strang), around the user's `strang_sources`. A kick
# leaves rho, and so phi, unchanged, so the density at the closing solve of one step
# is the density at the opening kick of the next, and a step costs one solve at most:
# the workspace keeps the density its phi was solved for and solves again only when the
# density differs, whatever changed it: bit for bit with `:fft` and `:multigrid`, by more
# than the tolerance with `:auto`.
#
# A uniform external field, `Simulation(external_gravity = (gx, gy, gz))`, is kicked in
# the same slots by the same update, added to -grad phi when there is self-gravity and
# alone when there is not (Quokka has no built-in one: its problems kick theirs in
# `addStrangSplitSources`, in the same form).
#
# With particles (`particle_mesh.jl`) the density is the total one, gas plus the
# particles' cloud-in-cell deposit: a drift, an added or removed particle, a change of
# mass are detected the same way. With `hydro = false` the gas is frozen: it is in the
# source, but it is not kicked.

"""
    SelfGravity(; G, solver = :auto, reltol = 1e-5, abstol = 1e-5, maxorder,
                warm_start = :auto)

Self-gravity for [`Simulation`](@ref)`(gravity = SelfGravity(G = ...))`: the
potential of `lap phi = 4 pi G rho` and the source `-rho grad phi` in the
momentum, `-rho v . grad phi` in the energy, as two half-step kicks around the
rest of the step.

`G` is required, in the simulation's units (`Honghu.CGS.G_grav` in CGS). The
boundaries follow the hydro ones, as in Quokka: with any periodic direction the
potential is periodic there and zero on the other faces (on a fully periodic box
the source is `4 pi G (rho - mean rho)` and `phi` has zero mean); with none it is
the isolated potential.

`solver` chooses how the Poisson equation is solved:

  - `:auto` (the default): the previous potential for as long as it meets the tolerance for
    the current density, and the FFT when it does not;
  - `:fft`: a direct solve by fast Fourier transform whenever the density has changed
    ([`FFTPoisson`](@ref)), exact to round-off, for any grid size;
  - `:multigrid`: V-cycles down to the tolerance ([`MultigridPoisson`](@ref),
    [`OpenBoundaryPoisson`](@ref)), which needs no other package.

The FFT solves the multigrid's difference equations, so on a periodic box the three agree
to the tolerance. With isolated boundaries in 2D and 3D they differ by what James's method
approximates in its boundary values as well, about 1e-5 of the potential for a smooth
clump on 32 or 64 cells a side, however tight the tolerance (in 1D it is exact);
and on the faces with `phi = 0` of a box periodic along some directions only, the FFT has
the ghost cells of `maxorder = 2`, so the two differ by the truncation error there. The FFT, and so the default,
needs a package that supplies the transforms: on a GPU the device's own, which is loaded already;
for a run on the CPU `using FFTW`, and `FFTW.set_num_threads(Threads.nthreads())` before the
run, since FFTW uses one thread unless told otherwise.

The multigrid stops when the max-norm residual is below
`max(abstol * |min f|, reltol * |f|)`, `f = 4 pi G rho` (minus its mean on a
periodic box), with Quokka's defaults. Quokka scales `abstol` by the minimum of
`4 pi G rho` on a periodic box too, which there lets a small density
perturbation go unresolved; Honghu scales it by the right-hand side it solves.
AMReX's rule, which Quokka uses, takes `reltol` times the larger of `|f|` and the
initial residual, which with isolated boundaries grows as the grid is refined, and
the solver's error with it; relative to `|f|`, `reltol = 1e-5` keeps the solver's
share of the error at or below 10% of the truncation error on an isolated sphere
(at most 0.2% up to `128^3`) and a Jeans wave (9% at 128 cells), the loosest tolerance that
does (`docs/tests-gravity.md`, "Cost of a solve"); the potentials that `:auto` keeps at it
add at most 0.15% on a collapsing sphere up to `128^3`. `maxorder` is the polynomial order of the ghost cells on faces with
`phi = 0`: 2, 3 or 4 with the multigrid (3 unless given, AMReX's default), and 2 with the
FFT, which refuses another. With `warm_start = true` a solve starts from the
previous potential; `false` starts from zero every time, as Quokka does, which
makes a run restarted from a checkpoint repeat an uninterrupted one to the bit
(the warm start repeats it to the solver tolerance; the potential is not saved).
The default, `:auto`, is cold in a simulation with gravitating particles and warm
otherwise: a warm-started solve stops at the tolerance still holding part of the
previous potential, an error of the same sign step after step, which made a
particle binary drift by 1 to 7% in energy over three orbits, while particles
that change cells every step leave a warm start almost nothing to save
(`docs/particles.md`). The workspace's `params.warm_start` is the resolved
choice. The FFT starts from nothing, and with `warm_start = false` `:auto` solves for
every change of the density, as `:fft` does.
"""
struct SelfGravity{T<:AbstractFloat}
    G::T
    reltol::T
    abstol::T
    maxorder::Int
    warm_start::Union{Bool,Symbol}      # true, false, or :auto (resolved by the workspace)
    solver::Symbol                      # :auto, :fft or :multigrid
end

function SelfGravity(; G::Real, solver::Symbol=:auto, reltol::Real=1e-5, abstol::Real=1e-5,
                     maxorder::Integer=solver === :multigrid ? 3 : 2,
                     warm_start::Union{Bool,Symbol}=:auto)
    solver in (:multigrid, :fft, :auto) ||
        throw(ArgumentError("solver must be :auto, :fft or :multigrid, got :$solver"))
    solver === :multigrid || maxorder == 2 ||
        throw(ArgumentError("the FFT solves the equations of maxorder = 2 only, got maxorder = $maxorder: " *
                            "choose SelfGravity(solver = :multigrid) for another order"))
    warm_start isa Bool || warm_start === :auto ||
        throw(ArgumentError("warm_start must be true, false or :auto, got :$warm_start"))
    (isfinite(G) && G > 0) || throw(ArgumentError("SelfGravity needs a positive, finite G, got $G"))
    (reltol > 0 && abstol >= 0) ||
        throw(ArgumentError("SelfGravity needs reltol > 0 and abstol >= 0"))
    T = float(promote_type(typeof(G), typeof(reltol), typeof(abstol)))
    SelfGravity{T}(T(G), T(reltol), T(abstol), Int(maxorder), warm_start, solver)
end

"""
    ParticleMesh{T}

The grid arrays of the particles' gravity, in the index space of the potential
(interior and one ghost layer per active direction): `rhop`, the particles'
cloud-in-cell density, and `acc`, the cell-centred acceleration `(3, i, j, k)`
interpolated back to them. `periodic` says, per direction, whether the ghost layer
wraps (periodic) or folds onto the adjacent interior cell. `deposited` holds the `x`, `y`,
`z` and `mass` of every particle in `rhop`, four per particle, so that a deposit is
redone only when one of them has changed (a device's atomic deposit is not the same to
the bit twice). The arrays are host `Array`s, or a device's after
[`on_backend`](@ref).
"""
struct ParticleMesh{T<:AbstractFloat,R<:AbstractArray{T,3},A<:AbstractArray{T,4},V<:AbstractVector{T}}
    rhop::R
    acc::A
    periodic::NTuple{3,Bool}
    deposited::V
end

# The mesh's arrays where `backend` runs (`on_backend`).
_mesh_to(::AbstractBackend, ::Nothing) = nothing
_mesh_to(backend::AbstractBackend, pm::ParticleMesh) =
    ParticleMesh(to_backend(backend, pm.rhop), to_backend(backend, pm.acc), pm.periodic,
                 to_backend(backend, pm.deposited))

"""
    GravityWorkspace

What a simulation with [`SelfGravity`](@ref) keeps between steps: the Poisson
solver (whose `phi` is the potential, interior and one ghost layer), the interior
density that potential was solved for (gas plus particles), and whether there is
one yet. `kind` is `:periodic`, `:mixed` or `:isolated`; `kick_gas` is false with
`hydro = false`, where the gas gravitates but does not move; `pm` is the
[`ParticleMesh`](@ref), or `nothing` without gravitating particles.
"""
mutable struct GravityWorkspace{T<:AbstractFloat,S,PM,A<:AbstractArray{T,3}}
    const params::SelfGravity{T}
    const solver::S
    const kind::Symbol
    const rho_solved::A
    const offset::NTuple{3,Int}     # hydro index minus potential index, per direction
    const rowbuf::Vector{T}
    const kick_gas::Bool
    const pm::PM
    solved::Bool
    last::PoissonStats{T}
end

"""
    gravity_boundaries(boundaries, grid) -> NTuple{3,Bool}

Which active directions the potential is periodic in: those whose two hydro
boundaries are both [`Periodic`](@ref). Quokka's rule: if any is, the solve is
multigrid with `phi = 0` on the other faces; if none is, the boundaries are
isolated.
"""
function gravity_boundaries(b::Boundaries, g::CartesianGrid)
    bcs = (b.x, b.y, b.z)
    return ntuple(d -> g.active[d] && bcs[d][1] isa Periodic && bcs[d][2] isa Periodic, 3)
end

function GravityWorkspace(p::SelfGravity, grid::CartesianGrid{T}, boundaries::Boundaries;
                          gas::Bool=true, particles::Bool=false) where {T}
    per = gravity_boundaries(boundaries, grid)
    # `:auto`: cold with gravitating particles, whose warm-started solves drift an
    # orbit (docs/particles.md), warm otherwise.
    warm = p.warm_start === :auto ? !particles : p.warm_start
    params = SelfGravity{T}(T(p.G), T(p.reltol), T(p.abstol), p.maxorder, warm, p.solver)
    kind = !any(per) ? :isolated : all(d -> !grid.active[d] || per[d], 1:3) ? :periodic : :mixed
    if p.solver !== :multigrid
        solver = FFTPoisson(grid.n, grid.dx; periodic=per)
    elseif any(per)
        solver = MultigridPoisson(grid.n, grid.dx; periodic=per, maxorder=p.maxorder)
    else
        solver = OpenBoundaryPoisson(grid.n, grid.dx)
    end
    g = _ghosts(grid.n)
    np = grid.n .+ 2 .* g
    pm = particles ? ParticleMesh(zeros(T, np), zeros(T, 3, np...), per, T[]) : nothing
    GravityWorkspace(params, solver, kind, zeros(T, grid.n), grid.ng .- g,
                     zeros(T, grid.n[2] * grid.n[3]), gas, pm, false,
                     PoissonStats{T}(0, zero(T), zero(T), zero(T), 0))
end

# The workspace with its solver and arrays where `backend` runs (`on_backend`): the
# potential, the density it was solved for and whether there is one carry over, so the
# copy solves again exactly when the original would. The particle mesh moves with them.
_gravity_to(backend::AbstractBackend, gw::GravityWorkspace) =
    GravityWorkspace(gw.params, _poisson_to(backend, gw.solver), gw.kind,
                     to_backend(backend, gw.rho_solved), gw.offset, copy(gw.rowbuf), gw.kick_gas,
                     _mesh_to(backend, gw.pm), gw.solved, gw.last)

has_gravity(sim) = sim.gw !== nothing

# --- kernels -------------------------------------------------------------------

# The kick of an acceleration (gx, gy, gz) over dt: rho v += dt rho g, E += the change
# of the kinetic energy. The internal energy and, with MHD, the field and its energy are
# untouched. Quokka's `applyPoissonGravityAtLevel`, and the form its problems with an
# external field (TallBoxSf) use in `addStrangSplitSources`.
@inline function _kick_cell!(U::AbstractArray{T,4}, i, j, k, dt::T, gx::T, gy::T, gz::T) where {T}
    @inbounds begin
        rho = U[IRHO, i, j, k]
        px, py, pz = U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k]
        ke_old = (px * px + py * py + pz * pz) / (2rho)
        px += dt * rho * gx
        py += dt * rho * gy
        pz += dt * rho * gz
        ke_new = (px * px + py * py + pz * pz) / (2rho)
        U[IMX, i, j, k] = px
        U[IMY, i, j, k] = py
        U[IMZ, i, j, k] = pz
        U[IEGAS, i, j, k] += ke_new - ke_old
    end
    return nothing
end

# The kick with a Boris correction, `rhoA` the frozen extra inertia of the step (`nothing`
# without one). The fluxes update m_B = (rho + rho_A) u and E_B = E + rho_A u^2/2, so a force
# f = rho g enters the time-weighted system as
#   d m_B/dt = rho g,   d E_B/dt = rho g . u,
# the work of the force on the velocity the fluxes carry. A kick over dt keeps rho, and so
# u' = u + dt rho g / (rho + rho_A) = u + dt g / gamma_A: the factor the pressure gradient
# and the Lorentz force get, which keeps a corrected cell in hydrostatic balance. The energy
# is the exact work of the impulse on the mean velocity,
#   Delta E_B = (rho + rho_A)(u'^2 - u^2)/2 = dt rho g . (u + u')/2,
# and with E = E_B - rho_A u^2/2 the physical energy gains rho (u'^2 - u^2)/2, the change of
# the physical kinetic energy: the internal energy is unchanged, as in the ideal kick. With
# rho_A = 0 the ideal kick runs, to the bit.
@inline _kick_cell!(U, i, j, k, dt, gx, gy, gz, ::Nothing) = _kick_cell!(U, i, j, k, dt, gx, gy, gz)
@inline function _kick_cell!(U::AbstractArray{T,4}, i, j, k, dt::T, gx::T, gy::T, gz::T,
                             rhoA::AbstractArray) where {T}
    @inbounds begin
        rA = rhoA[1, i, j, k]
        # iszero, not `rA > 0`: an unset inertia (NaN) must poison the state, not kick ideally
        iszero(rA) && return _kick_cell!(U, i, j, k, dt, gx, gy, gz)
        rho = U[IRHO, i, j, k]
        px, py, pz = U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k]
        ke_old = (px * px + py * py + pz * pz) / (2rho)
        px = rho * _boris_velocity(px / rho, rho, rho, dt * rho * gx, rA)
        py = rho * _boris_velocity(py / rho, rho, rho, dt * rho * gy, rA)
        pz = rho * _boris_velocity(pz / rho, rho, rho, dt * rho * gz, rA)
        ke_new = (px * px + py * py + pz * pz) / (2rho)
        U[IMX, i, j, k] = px
        U[IMY, i, j, k] = py
        U[IMZ, i, j, k] = pz
        U[IEGAS, i, j, k] += ke_new - ke_old
    end
    return nothing
end

# One velocity component after a momentum source with a Boris correction: `u0` the velocity
# and `rho0` the density before it, `rho` the density after it, `dm` its momentum (the
# impulse), `rA` the extra inertia. The impulse goes to m_B = (rho0 + rA) u0, which the new
# density then shares: u = (m_B + dm)/(rho + rA). Written as a correction to `u0`, so that
# m_B is not formed where rA >> rho and a kick, which keeps the density, reads
# u0 + dm/(rho + rA).
@inline _boris_velocity(u0, rho0, rho, dm, rA) = u0 + (dm + (rho0 - rho) * u0) / (rho + rA)

# Self-gravity: g = -grad phi by central differences, plus the uniform external
# acceleration `gext` ((0, 0, 0) without one, which leaves every value unchanged).
@inline function _gravity_kick_cell!(i, j, k, U::AbstractArray{T,4}, phi, dt::T,
                                     inv2dx::NTuple{3,T}, off, gext::NTuple{3,T}, rhoA,
                                     ::Val{A}) where {T,A}
    @inbounds begin
        ip, jp, kp = i - off[1], j - off[2], k - off[3]
        gx = A[1] ? -(phi[ip+1, jp, kp] - phi[ip-1, jp, kp]) * inv2dx[1] : zero(T)
        gy = A[2] ? -(phi[ip, jp+1, kp] - phi[ip, jp-1, kp]) * inv2dx[2] : zero(T)
        gz = A[3] ? -(phi[ip, jp, kp+1] - phi[ip, jp, kp-1]) * inv2dx[3] : zero(T)
        _kick_cell!(U, i, j, k, dt, gx + gext[1], gy + gext[2], gz + gext[3], rhoA)
    end
    return nothing
end

# A uniform external field alone.
@inline _uniform_kick_cell!(i, j, k, U::AbstractArray{T,4}, dt::T, g::NTuple{3,T}, rhoA) where {T} =
    _kick_cell!(U, i, j, k, dt, g[1], g[2], g[3], rhoA)

# The extra inertia a momentum source must respect: the frozen `rho_A` of the step with a
# Boris correction, `nothing` without one.
_kick_inertia(sim) = has_boris(sim) ? sim.mw.rhoA : nothing

# --- the potential and the kick ------------------------------------------------

_reset_guess!(s::MultigridPoisson) = fill!(s.phi, zero(eltype(s.phi)))
function _reset_guess!(s::OpenBoundaryPoisson)
    fill!(s.inner.phi, zero(eltype(s.phi)))
    s.outer === nothing || fill!(s.outer.phi, zero(eltype(s.phi)))
    return s
end

_reset_guess!(s::FFTPoisson) = s         # a direct solve has no first guess

_potential(gw::GravityWorkspace) = gw.solver.phi

# The particles' density at a cell of the potential's index space; `false`, a zero of
# every float type (`x + false === x`), without particles, so the gas-only numbers
# are those of a simulation that has never heard of particles. The kernels take the
# mesh's `rhop` (or `nothing`), not the mesh.
@inline _particle_density(::Nothing, i, j, k) = false
@inline _particle_density(rhop::AbstractArray, i, j, k) = @inbounds rhop[i, j, k]
_rhop(::Nothing) = nothing
_rhop(pm::ParticleMesh) = pm.rhop

# Whether the interior density, gas plus particles, differs bit for bit from the one
# the potential was solved for.
_density_changed(gw::GravityWorkspace, U, n) = _density_changed(_backend(gw.solver), gw, U, n)

function _density_changed(::_HostBackend, gw::GravityWorkspace{T}, U::Array{T,4}, n) where {T}
    off = gw.offset
    g = _ghosts(n)
    rs = gw.rho_solved
    rhop = _rhop(gw.pm)
    box = (1:n[1], 1:n[2], 1:n[3])
    d = _reduce_rows(max, gw.rowbuf, box, true) do j, k
        s = zero(T)
        @inbounds for i in 1:n[1]
            ip, jp, kp = i + g[1], j + g[2], k + g[3]
            rho = U[IRHO, ip+off[1], jp+off[2], kp+off[3]] + _particle_density(rhop, ip, jp, kp)
            s = max(s, T(!isequal(rho, rs[i, j, k])))
        end
        s
    end
    return d > 0
end

# On a device: an `or` over the cells, which no order changes, as the device's own
# `mapreduce` over views of the gas density, the cache and, with particles, their density
# (no buffer the size of the grid).
function _density_changed(::KABackend, gw::GravityWorkspace, U, n)
    g, off = _ghosts(n), gw.offset
    box = ntuple(d -> (1+g[d]):(n[d]+g[d]), 3)
    rho = view(U, IRHO, box[1] .+ off[1], box[2] .+ off[2], box[3] .+ off[3])
    return _differs_any(rho, gw.rho_solved, _rhop(gw.pm), box)
end
_differs_any(rho, rs, ::Nothing, box) = mapreduce(_differs, |, rho, rs; init=false)
_differs_any(rho, rs, rhop::AbstractArray, box) =
    mapreduce(_differs, |, rho, view(rhop, box...), rs; init=false)

# Whether a cell's density, gas (plus particles), differs bit for bit from the cached one.
@inline _differs(rho, rs) = !isequal(rho, rs)
@inline _differs(rho, rhop, rs) = !isequal(rho + rhop, rs)

# Whether the potential in the workspace serves the current density: that of the same
# density, bit for bit, or, with `solver = :auto`, one that meets the tolerance for it. The
# FFT's potential solves `L phi = f` for the density it was solved for, so for another
# its residual is the difference of the two right-hand sides, and no Laplacian is needed
# to know it. The density compared with stays that of the last solve, so slow changes add
# up until they pass the tolerance. (On a periodic box the change of the mean, which is not
# part of the residual, is counted too; the gas alone conserves it.)
function _potential_holds(gw::GravityWorkspace{T}, U, n) where {T}
    gw.solved || return false
    p = gw.params
    p.solver === :auto && p.warm_start === true || return !_density_changed(gw, U, n)
    return 4 * T(pi) * p.G * _density_change(_backend(gw.solver), gw, U, n) <= gw.last.target
end

# The largest change of a cell's density, gas plus particles, since the last solve; NaN
# if there is one, which no tolerance accepts.
function _density_change(::_HostBackend, gw::GravityWorkspace{T}, U::Array{T,4}, n) where {T}
    off, g = gw.offset, _ghosts(n)
    rs, rhop = gw.rho_solved, _rhop(gw.pm)
    return _reduce_rows(max, gw.rowbuf, (1:n[1], 1:n[2], 1:n[3]), true) do j, k
        s = zero(T)
        @inbounds for i in 1:n[1]
            ip, jp, kp = i + g[1], j + g[2], k + g[3]
            rho = U[IRHO, ip+off[1], jp+off[2], kp+off[3]] + _particle_density(rhop, ip, jp, kp)
            s = max(s, abs(rho - rs[i, j, k]))
        end
        s
    end
end
function _density_change(::KABackend, gw::GravityWorkspace{T}, U, n) where {T}
    g, off = _ghosts(n), gw.offset
    box = ntuple(d -> (1+g[d]):(n[d]+g[d]), 3)
    rho = view(U, IRHO, box[1] .+ off[1], box[2] .+ off[2], box[3] .+ off[3])
    rhop = _rhop(gw.pm)
    rhop === nothing && return mapreduce(_change, max, rho, gw.rho_solved; init=zero(T))
    return mapreduce(_change, max, rho, view(rhop, box...), gw.rho_solved; init=zero(T))
end
@inline _change(rho, rs) = abs(rho - rs)
@inline _change(rho, rhop, rs) = abs(rho + rhop - rs)

# The right-hand side `4 pi G rho` at cell (i, j, k) of the potential, and the density
# it is built from, kept for the cache.
@inline function _gravity_rhs_cell!(i, j, k, rhs, rs, U, rhop, off, g, fourpiG)
    @inbounds begin
        rho = U[IRHO, i+off[1], j+off[2], k+off[3]] + _particle_density(rhop, i, j, k)
        rhs[i, j, k] = fourpiG * rho
        rs[i-g[1], j-g[2], k-g[3]] = rho
    end
    return nothing
end

# The minimum of the right-hand side over the interior.
function _rhs_min(::_HostBackend, gw::GravityWorkspace{T}, rhs, box) where {T}
    return -_reduce_rows(max, gw.rowbuf, box, true) do j, k
        m = typemin(T)
        @inbounds for i in box[1]
            m = max(m, -rhs[i, j, k])
        end
        m
    end
end
_rhs_min(::KABackend, gw::GravityWorkspace{T}, rhs, box) where {T} =
    -mapreduce(-, max, view(rhs, box...); init=typemin(T))

"""
    update_potential!(sim) -> sim

Solve for the gravitational potential of the current density, unless the
workspace already holds it (the density it was solved for is the current one, bit
for bit, or with `solver = :auto` close enough to it for the tolerance). [`step!`](@ref) calls this; a diagnostic that reads the potential does
too, which may solve but never changes the state.
"""
function update_potential!(sim)
    gw = sim.gw
    gw === nothing && throw(ArgumentError("the simulation has no self-gravity"))
    n = sim.grid.n
    gw.pm === nothing || _deposit_if_moved!(gw.pm, sim)
    _potential_holds(gw, sim.U, n) && return sim
    _solve_potential!(gw, sim.U, n)
    sim.diag.gravity_solves += 1
    sim.diag.gravity_cycles += gw.last.cycles
    return sim
end

function _solve_potential!(gw::GravityWorkspace{T}, U::AbstractArray{T,4}, n) where {T}
    s, p = gw.solver, gw.params
    be = _backend(s)
    rhs = poisson_rhs(s)
    box = interior_ranges(s)
    fourpiG = 4 * T(pi) * p.G
    # The cache is invalid from here until the solve returns: the kernel below writes the
    # new density into it, and a solve that throws (a non-finite residual) must not leave
    # `solved` set over that density, or the next read would take the old potential as
    # current (a NaN density compares `isequal` to itself).
    gw.solved = false
    # the right-hand side, and the density it is built from for the cache
    launch!(be, box, _gravity_rhs_cell!, rhs, gw.rho_solved, U, _rhop(gw.pm), gw.offset,
            _ghosts(n), fourpiG)
    rhsmin = _rhs_min(be, gw, rhs, box)
    # Quokka scales abstol by |min 4 pi G rho|. On a periodic box the equation solved
    # is for 4 pi G (rho - mean rho), and against the background density that scale
    # lets a small perturbation go unsolved: for a 1e-4 Jeans wave it allowed a
    # residual of a tenth of the right-hand side. So there the scale is the minimum
    # of the right-hand side actually solved.
    if gw.kind === :periodic
        rhsmin -= _sum(be, rhs, box, gw.rowbuf, true) / prod(length, box)
    end
    p.warm_start === true || _reset_guess!(s)
    gw.last = poisson_solve!(s; reltol=p.reltol, abstol=p.abstol * abs(rhsmin))
    gw.solved = true
    return gw
end

"""
    apply_gravity!(sim, dt) -> sim

Kick the gas (unless `hydro = false`) and the gravitating particles by the
gravitational acceleration over `dt`: `-grad phi` of the self-gravity, solving
for the potential first if the density, gas plus particles, has changed since the
last solve, plus the uniform `external_gravity`. [`step!`](@ref) calls it with
`dt/2` before the advance and after it. With a Boris correction the gas kick goes
to `(rho + rho_A) u`, with the `rho_A` of the step in `sim.mw.rhoA`, which `step!`
sets before the first kick.
"""
function apply_gravity!(sim, dt)
    T = eltype(sim.U)
    gw, g = sim.gw, sim.grid
    gext = _external_acceleration(sim)
    rhoA = _kick_inertia(sim)
    if gw === nothing
        launch!(sim.hw.backend, interior_box(g), _uniform_kick_cell!, sim.U, T(dt), gext, rhoA)
        return sim
    end
    update_potential!(sim)
    inv2dx = ntuple(d -> g.active[d] ? 1 / (2g.dx[d]) : zero(T), 3)
    gw.kick_gas &&
        launch!(sim.hw.backend, interior_box(g), _gravity_kick_cell!, sim.U, _potential(gw), T(dt),
                inv2dx, gw.offset, gext, rhoA, Val(g.active))
    gw.pm === nothing || kick_particles!(gw.pm, sim, T(dt))
    return sim
end

has_external_gravity(sim) = sim.external_gravity !== nothing

# Whether a step kicks anything by gravity, self-gravity or external.
_has_kick(sim) = has_gravity(sim) || has_external_gravity(sim)

# The uniform external acceleration, (0, 0, 0) without one.
_external_acceleration(sim) =
    has_external_gravity(sim) ? sim.external_gravity : ntuple(_ -> zero(eltype(sim.U)), 3)

"""
    gravitational_potential(sim) -> Array

The gravitational potential over the interior, as a fresh `(nx, ny, nz)` array,
solved for the current density if the workspace does not already hold it.
"""
function gravitational_potential(sim)
    update_potential!(sim)
    phi = _potential(sim.gw)
    return _host_array(phi[interior_ranges(sim.gw.solver)...])
end

# The acceleration along `d` over the interior: -grad phi by the kick's central
# differences, plus the uniform external field.
function _gravitational_acceleration(sim, d::Int)
    g = sim.grid
    ext = _external_acceleration(sim)[d]
    has_gravity(sim) || return fill(ext, g.n)
    update_potential!(sim)
    phi = _host_array(_potential(sim.gw))
    g.active[d] || return fill(ext, g.n)
    gh = _ghosts(g.n)
    e = ntuple(q -> q == d ? 1 : 0, 3)
    return [-(phi[i+gh[1]+e[1], j+gh[2]+e[2], k+gh[3]+e[3]] -
              phi[i+gh[1]-e[1], j+gh[2]-e[2], k+gh[3]-e[3]]) / (2g.dx[d]) + ext
            for i in 1:g.n[1], j in 1:g.n[2], k in 1:g.n[3]]
end

# One step in Quokka's order, for comparing with Quokka only: the advance, then a
# solve for the new density and a kick over the whole step (Quokka's
# `ellipticSolveAllLevels`, called after `timeStepWithSubcycling`). `step!` kicks a
# half step either side instead; N steps of this are the Strang sequence without its
# first half-kick and with an extra one at the end (docs/gravity.md).
function _step_quokka_order!(sim, dt)
    T = eltype(sim.U)
    has_boris(sim) && boris_inertia!(sim, T(dt))
    advance_hydro!(sim, T(dt))
    # the drift belongs to the advance, as in `_step!`
    has_particles(sim) && drift_particles!(sim, T(dt))
    apply_gravity!(sim, T(dt))
    # Quokka's `particleMeshInteraction`, after the kick
    # floored first: the last stage leaves the state unrepaired, and the sinks read
    # its pressure and divide by its density
    has_sinks(sim) && (enforce_state!(sim); sink_step!(sim, T(dt)))
    has_particles(sim) && particle_feedback!(sim, sim.t, T(dt))
    enforce_state!(sim)
    _advance_clock!(sim, T(dt))
    sim.dt = T(dt)
    sim.step += 1
    sim.diag.steps += 1
    return sim
end
