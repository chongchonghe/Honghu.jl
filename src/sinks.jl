# Sink particles: accretion from the gas within a few cells, and formation where the
# gas is Jeans unstable. Quokka's `particle_accretion.hpp` and the sink half of
# `particle_creation.hpp`, transliterated: Bondi-Hoyle-Lyttleton accretion in the
# form of Krumholz, McKee & Klein (2004), with a Gaussian kernel, the 25% cap, the
# Jeans clamp and the density floor, and a sink formed in a Jeans-unstable cell that
# is a local density maximum outside every accretion zone.
#
# Where Honghu differs, on purpose:
# - The accretion zone is cut at a non-periodic boundary, where Quokka reads ghost
#   cells: a ghost cell is not gas, so the cut keeps the mass of gas plus sinks exact.
# - A cell is in a zone when a sink counted it, where Quokka tests that its limited
#   removal is negative: the same set, except where a zero removal (a cell at the
#   floor) or an underflowed weight would let Quokka form a sink inside a zone.
# - A sink formed in a step counts its zone at once, so no second sink forms in it in
#   the same step; Quokka flags every cell from one state and forms them all, two
#   cells that tie included.
# - The state is floored before the sinks act (`_step!`), so they read an admissible
#   one; Quokka's `FixupState` does the same before its particle-mesh step.
# - On the host the passes are serial over sinks, in particle order, so the bits are
#   those of any thread count, without atomics or Quokka's round-off stripping
#   (`roundoffMultiFab`). On a device every cell of every zone is a work-item, the
#   requests add atomically and the sums over a zone are the device's reductions, so
#   the device agrees with the host to round-off ("passes over the zones" below).
# - The sinks act after the drift, before the closing half-kick (`_step!`), so the kick
#   sees the density after accretion and a step keeps its one Poisson solve; Quokka's
#   order, after the second kick, is `_step_quokka_order!`'s.
# - A limited cell keeps the fraction of its mass formed directly (rho_J / rho, where
#   Quokka's 1 + (rho_J / rho - 1) rounds to zero), the sinks divide the removal by
#   their shares of the request (Quokka's ratio of limited to requested change
#   overflows for a subnormal request), and a cell stays strictly above the density
#   floor in accretion and formation, where the floor would reset it.
# - Gas at zero pressure has a defined rate and Jeans density (`_bondi_rate`,
#   `_jeans_density`), where Quokka's are NaN; a massless sink accretes nothing.
#
# The zone of a sink is the cube of `2 r_acc + 1` cells around the cell that holds
# it, and within it the cells whose centres lie within `r_acc dx_max` of the sink
# (with Quokka's tolerance 1.0001), or the whole cube with the uniform kernel.
# Interior cells are counted from 1; a zone index `c` along a direction is the
# cell `c` of an unbounded lattice, wrapped across a periodic direction.

"""
    SinkAccretion(r_acc, uniform, max_alfven_speed)

The accretion of a sink: Bondi-Hoyle-Lyttleton accretion from the gas within
`r_acc` cells (Krumholz, McKee & Klein 2004), Quokka's scheme. Internal: users pick
[`Sink`](@ref).
"""
struct SinkAccretion <: AbstractParticlePhysics
    r_acc::Int
    uniform::Bool
    max_alfven_speed::Float64          # <= 0: no Alfven-speed floor
end
required_components(::SinkAccretion) = (:mass, :vx, :vy, :vz, :mdot, :Lx, :Ly, :Lz)
_runs_on_device(::SinkAccretion) = true

"""
    SinkFormation(r_acc, start_time, uniform)

The formation of sinks: a sink forms in a cell denser than the Jeans density, outside
every accretion zone (those of the sinks formed in the same step included; `uniform`
says the zones are cubes), and densest within `r_acc` cells, from the time
`start_time` on. Quokka's sink creation. Internal: users pick [`Sink`](@ref).
"""
struct SinkFormation <: AbstractParticlePhysics
    r_acc::Int
    start_time::Float64
    uniform::Bool
end
required_components(::SinkFormation) = (:mass, :vx, :vy, :vz)
_runs_on_device(::SinkFormation) = true

"""
    Sink(; name = :sink, r_acc = 3, kernel = :gaussian, max_alfven_speed = nothing,
         creation_start_time = 0)

Sink particles, Quokka's `Sink`: point masses that gravitate like
[`Gravitating`](@ref) particles, accrete the gas around them, and form where the gas
is Jeans unstable. Components `mass`, `vx`, `vy`, `vz`, `mdot` (the mass accreted in
the last step over its length) and `Lx`, `Ly`, `Lz` (the angular momentum of the gas
accreted, about the sink, summed since it formed).

- Accretion: the Bondi-Hoyle-Lyttleton rate `4 pi rho r_BH^2 sqrt(v^2 + lambda^2 c_f^2)`
  (Krumholz, McKee & Klein 2004), from the gas within `r_acc` cells, spread over them
  by a Gaussian kernel (`kernel = :uniform`: equally over the cube of `2 r_acc + 1`
  cells), no cell losing more than a quarter of its mass in a step, except that a
  cell above the Jeans density is brought down to it.
- Formation: a sink forms at the centre of a cell denser than the Jeans density
  `rho_J = J^2 pi c_s^2 (1 + 0.74/beta) / (G dx^2)`, `J = 1/4`, that lies outside
  every accretion zone and is the densest within `r_acc` cells, and takes the mass
  above `rho_J`. Since no sink forms in the zone of another, the zone does the work
  of merging sinks at birth. `creation_start_time = Inf` turns formation off.
- `max_alfven_speed`: with MHD, a density floor for accretion, `2 E_B / v_A^2`, so
  that accretion does not raise the Alfven speed above it (Quokka's
  `sink_max_alfven_speed`).

Needs a 3D simulation with `hydro = true` and [`SelfGravity`](@ref); a simulation
holds at most one type with sinks. `name` keys `sim.particles`. See
`docs/particles.md`.
"""
struct Sink <: AbstractParticleType
    name::Symbol
    r_acc::Int
    kernel::Symbol
    max_alfven_speed::Union{Nothing,Float64}
    creation_start_time::Float64
end

function Sink(; name::Symbol=:sink, r_acc::Integer=3, kernel::Symbol=:gaussian,
              max_alfven_speed::Union{Nothing,Real}=nothing, creation_start_time::Real=0.0)
    r_acc >= 1 || throw(ArgumentError("Sink: r_acc must be at least one cell, got $r_acc"))
    kernel in (:gaussian, :uniform) ||
        throw(ArgumentError("Sink: kernel must be :gaussian or :uniform, got :$kernel"))
    max_alfven_speed === nothing || max_alfven_speed > 0 ||
        throw(ArgumentError("Sink: max_alfven_speed must be positive, or nothing for no " *
                            "Alfven-speed floor; got $max_alfven_speed"))
    isnan(creation_start_time) && throw(ArgumentError("Sink: creation_start_time is NaN"))
    return Sink(name, Int(r_acc), kernel,
                max_alfven_speed === nothing ? nothing : Float64(max_alfven_speed),
                Float64(creation_start_time))
end
particle_components(::Type{Sink}) = (:mass, :vx, :vy, :vz, :mdot, :Lx, :Ly, :Lz)
particle_physics(s::Sink) =
    (CICGravity(),
     SinkAccretion(s.r_acc, s.kernel === :uniform,
                   s.max_alfven_speed === nothing ? -1.0 : s.max_alfven_speed),
     SinkFormation(s.r_acc, s.creation_start_time, s.kernel === :uniform))

_is_sink_module(m) = m isa Union{SinkAccretion,SinkFormation}
_has_sinks(pt::AbstractParticleType) = any(_is_sink_module, particle_physics(pt))

# What sinks need of a simulation; `particles` are the types, before their sets exist.
function _check_sinks(particles, grid::CartesianGrid, hydro::Bool, boundaries::Boundaries)
    sinks = filter(_has_sinks, collect(particles))
    isempty(sinks) && return nothing
    length(sinks) == 1 ||
        throw(ArgumentError("a simulation holds at most one particle type with sinks, got " *
                            join((":$(pt.name)" for pt in sinks), ", ")))
    pt = only(sinks)
    all(grid.active) ||
        throw(ArgumentError("sinks (:$(pt.name)) need a 3D simulation: the Bondi-Hoyle rate " *
                            "and the Jeans density are 3D"))
    hydro || throw(ArgumentError("sinks (:$(pt.name)) accrete the gas: they need hydro = true"))
    # a zone wraps across a direction only when both its faces are periodic (as the
    # gravity solver does), so a periodic face beside another kind would cut it there
    bcs = (boundaries.x, boundaries.y, boundaries.z)
    for d in 1:3
        (bcs[d][1] isa Periodic) == (bcs[d][2] isa Periodic) ||
            throw(ArgumentError("sinks (:$(pt.name)) need both faces of a direction periodic " *
                                "or neither, got $(nameof(typeof(bcs[d][1]))) and " *
                                "$(nameof(typeof(bcs[d][2]))) in direction $d"))
    end
    return nothing
end

"""
    SinkWorkspace

The buffers of the sinks. Over the interior cells: `rate`, the relative change of
density that the sinks ask of each cell, summed over them; `count`, the number of zones
that cover the cell, read by formation (a cell with a nonzero count is in a zone), and
turned negative by the sink that takes the cell's gas, so that each cell gives it once;
and `flag`, the cells that form a sink. Per sink, resized with their number: `sums`,
the sums over each sink's zone (`NZONE_TERMS` of them, sink fastest), and `sink`, each
sink's rate, kernel radius, sum of kernel weights and mass taken. On a device, `zone`
holds the terms that each cell of each zone adds to those sums, `(2 r_acc + 1)^3` cells
fastest, then sinks, then terms, for the device's own reduction: `NZONE_TERMS (2 r_acc
+ 1)^3 N_sink` numbers, 22 MB for 1000 sinks at `r_acc = 3` in `Float64`. On the host it
stays empty, and each sum runs over its zone in order. Allocated once by
[`Simulation`](@ref) when it has sinks, and moved by [`on_backend`](@ref) with the gas;
`rate`, `count` and `flag` are back to zero between steps.
"""
struct SinkWorkspace{T<:AbstractFloat,A<:AbstractArray{T,3},C<:AbstractArray{Int32,3},
                     F<:AbstractArray{Bool,3},V<:AbstractVector{T}}
    rate::A
    count::C
    flag::F
    zone::V
    sums::V
    sink::V
    periodic::NTuple{3,Bool}
end

function SinkWorkspace(grid::CartesianGrid{T}, boundaries::Boundaries) where {T}
    n = grid.n
    return SinkWorkspace(zeros(T, n), zeros(Int32, n), zeros(Bool, n), T[], T[], T[],
                         gravity_boundaries(boundaries, grid))
end

# The workspace where `backend` runs (`on_backend`).
_sink_workspace_to(::AbstractBackend, ::Nothing) = nothing
function _sink_workspace_to(b::AbstractBackend, sw::SinkWorkspace)
    mv(A) = to_backend(b, A)
    return SinkWorkspace(mv(sw.rate), mv(sw.count), mv(sw.flag), mv(sw.zone), mv(sw.sums),
                         mv(sw.sink), sw.periodic)
end

has_sinks(sim) = sim.sw !== nothing

# --- the zone ------------------------------------------------------------------------

const _R_ACC_TOLERANCE = 1.0001
const _JEANS_NUMBER = 0.25

# The interior index (from 1) of the lattice cell `c` (from 0) along a direction of `n`
# cells, wrapped if periodic; 0 when it lies outside a non-periodic box.
@inline function _zone_index(c::Int, n::Int, periodic::Bool)
    0 <= c < n && return c + 1
    periodic || return 0
    return mod(c, n) + 1
end

# The lattice cell (from 0) that holds `x`; a sink on the high face of the box is in
# the last cell.
@inline function _host_cell(x::T, xlo::T, dx::T, n::Int) where {T}
    return clamp(unsafe_trunc(Int, floor((x - xlo) / dx)), 0, n - 1)
end

# The cell-centred quantities of the padded cell (i, j, k): isothermal sound speed
# sqrt(P/rho), thermal pressure and magnetic energy. The pressure is the floor's own
# arithmetic (`_velocity_pressure`), so a floored cell reads P >= 0 here too; with
# other arithmetic a cell at the pressure floor with ekin/eint above ~1e16 reads
# P < 0 by an ulp of E. It is clamped at zero all the same, because the formation
# scan reads the state after accretion, whose rescaling of E - E_B rounds at an ulp
# of E as well.
@inline function _cell_thermo(U::AbstractArray{T,4}, B, eos, i, j, k) where {T}
    @inbounds begin
        rho = U[IRHO, i, j, k]
        mx, my, mz = U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k]
        E = U[IEGAS, i, j, k]
    end
    # in the state's precision, whatever the equation of state's
    P = max(T(_velocity_pressure(rho, mx, my, mz, E, eos, B, i, j, k)[4]), zero(T))
    emag = magnetic_energy(B, i, j, k)
    return sqrt(P / rho), P, T(emag)
end

# Quokka's `computePlasmaBeta`: P / E_B, and the largest float without a field.
@inline _plasma_beta(P::T, emag::T) where {T} = emag <= 0 ? floatmax(T) : P / emag

# Quokka's `computeJeansDensity`, J^2 pi c_s^2 (1 + 0.74/beta) / (G dx^2), with
# c_s^2 / beta written as E_B / rho: the same number, but defined at P = 0, where
# Quokka's form is 0 * Inf (NaN, which no density exceeds) and this one the magnetic
# Jeans density.
@inline function _jeans_density(cs::T, emag::T, rho::T, dxmax::T, G::T) where {T}
    cs_eff_sq = cs * cs + T(0.74) * emag / rho
    return T(_JEANS_NUMBER)^2 * T(pi) * cs_eff_sq / (G * (dxmax * dxmax))
end

# What every pass over a zone needs of the simulation.
function _sink_geometry(sim, s::Int, uniform::Bool)
    g = sim.grid
    T = eltype(sim.U)
    dxmax = max(g.dx[1], g.dx[2], g.dx[3])
    racc2 = T(s * s) * dxmax * dxmax
    return (; g, dxmax, racc2, kernel2=uniform ? T(Inf) : racc2, s,
            periodic=sim.sw.periodic)
end

# --- passes over the zones ------------------------------------------------------------
#
# A pass over the zones is a kernel of one zone cell `q` of one sink `p`,
# `f(q, p, _, args...)`, `q` counting the cube of `2 r_acc + 1` cells along x fastest.
# On the host the pass runs serially, sink by sink in particle order and each zone in
# order, so the bits are those of any thread count; on a device every pair is a
# work-item, the scatters into cells add atomically (`_scatter_add!`) and a sum over a
# zone is the device's reduction, so a device agrees with the host to round-off where
# zones overlap or a sum has more than one term.

# The lattice cell, from 0, of sink `p` along each direction.
@inline _sink_cell(p, x, y, z, g) =
    @inbounds (_host_cell(x[p], g.xlo[1], g.dx[1], g.n[1]),
               _host_cell(y[p], g.xlo[2], g.dx[2], g.n[2]),
               _host_cell(z[p], g.xlo[3], g.dx[3], g.n[3]))

# The cell of the zone of sink `p` at index `q`: its interior index (0 outside a
# non-periodic box) and its lattice cell, from 0, along each direction. The host's loops
# pass the lattice cell itself as `h`, found once per sink; a device work-item passes an
# `Int` and finds it from the sink's position, which costs divisions, a floor and a
# clamp per zone cell: on the host, that made a pass over 2000 zones 50% slower.
@inline function _zone_cell(q::Int, p::Int, h::NTuple{3,Int}, x, y, z, geo)
    g = geo.g
    ci, cj, ck = h
    return (_zone_index(ci, g.n[1], geo.periodic[1]), _zone_index(cj, g.n[2], geo.periodic[2]),
            _zone_index(ck, g.n[3], geo.periodic[3]), ci, cj, ck)
end
@inline function _zone_cell(q::Int, p::Int, h::Int, x, y, z, geo)
    g = geo.g
    s = geo.s
    w = 2s + 1
    r = q - 1
    a = r % w - s
    r = r ÷ w
    b = r % w - s
    c = r ÷ w - s
    hx, hy, hz = _sink_cell(p, x, y, z, g)
    ci = hx + a
    cj = hy + b
    ck = hz + c
    return (_zone_index(ci, g.n[1], geo.periodic[1]), _zone_index(cj, g.n[2], geo.periodic[2]),
            _zone_index(ck, g.n[3], geo.periodic[3]), ci, cj, ck)
end

_zone_cells(s::Int) = (2s + 1)^3

# The index of term `n` of zone cell `q` of sink `p` in `sw.zone`, and of term `n` of sink
# `p` in `sw.sums` and `sw.sink`.
@inline _zone_at(q, p, n, nz, np) = q + nz * ((p - 1) + np * (n - 1))
@inline _sum_at(p, n, np) = p + np * (n - 1)

const NZONE_TERMS = 8

# The buffers for `np` sinks with zones of `nz` cells; resized only when `np` changes.
function _sink_buffers!(sw::SinkWorkspace, be, nz::Int, np::Int)
    length(sw.sums) == NZONE_TERMS * np || resize!(sw.sums, NZONE_TERMS * np)
    length(sw.sink) == 4np || resize!(sw.sink, 4np)
    nzone = be isa _HostBackend ? 0 : nz * np * NZONE_TERMS
    length(sw.zone) == nzone || resize!(sw.zone, nzone)
    return nothing
end

# Run a pass over the zones of `np` sinks at `pos = (x, y, z, geo)`, `f(q, p, h,
# args...)`: on the host `h` is the lattice cell of zone cell `q`, on a device the `Int`
# 1. The arguments travel as one tuple: passed one by one, twenty of them, the calls
# were dispatched at run time and allocated (Julia 1.13).
function _launch_zones!(::_HostBackend, nz::Int, np::Int, f::F, args::Tuple, pos) where {F}
    x, y, z, geo = pos
    s = geo.s
    for p in 1:np
        hx, hy, hz = _sink_cell(p, x, y, z, geo.g)
        q = 0
        for c in -s:s, b in -s:s, a in -s:s     # `a` fastest, as `q` counts
            q += 1
            f(q, p, (hx + a, hy + b, hz + c), args...)
        end
    end
    return nothing
end
_launch_zones!(be::AbstractBackend, nz::Int, np::Int, f::F, args::Tuple, pos) where {F} =
    launch!(_plane_backend(be), (1:nz, 1:np, 1:1), _zone_call!, f, args)

@inline _zone_call!(q, p, k, f::F, args::Tuple) where {F} = f(q, p, k, args...)

# The sums over each zone of the `N` terms `t(q, p, h, args...)` (a tuple, `N <=
# NZONE_TERMS`) into `sw.sums`: on the host in zone order from zero, as one loop over the
# zone adds them; on a device every term is written to `sw.zone` and the device sums the
# first `N` rows.
function _zone_sums!(::_HostBackend, sw::SinkWorkspace, nz::Int, np::Int, ::Val{N}, t::F,
                     args::Tuple, pos) where {N,F}
    sums = sw.sums
    x, y, z, geo = pos
    s = geo.s
    @inbounds for p in 1:np
        hx, hy, hz = _sink_cell(p, x, y, z, geo.g)
        acc = ntuple(_ -> zero(eltype(sums)), Val(N))
        q = 0
        for c in -s:s, b in -s:s, a in -s:s     # `a` fastest, as `q` counts
            q += 1
            acc = map(+, acc, t(q, p, (hx + a, hy + b, hz + c), args...))
        end
        for n in 1:length(acc)
            sums[_sum_at(p, n, np)] = acc[n]
        end
    end
    return nothing
end
function _zone_sums!(be::AbstractBackend, sw::SinkWorkspace, nz::Int, np::Int, ::Val{N},
                     t::F, args::Tuple, pos) where {N,F}
    _launch_zones!(be, nz, np, _zone_terms_cell!, (sw.zone, nz, np, t, args), pos)
    m = N * np
    # reshaped views, not reshaped vectors: on Julia 1.10 an `Array` once reshaped is
    # marked shared and `_sink_buffers!` could no longer `resize!` it.
    sum!(reshape(view(sw.sums, 1:m), 1, m), reshape(view(sw.zone, 1:(nz * m)), nz, m))
    return nothing
end

@inline function _zone_terms_cell!(q, p, h, zone, nz, np, t::F, args::Tuple) where {F}
    v = t(q, p, h, args...)
    @inbounds for n in 1:length(v)
        zone[_zone_at(q, p, n, nz, np)] = v[n]
    end
    return nothing
end

# The sum over the sinks of term `n` of `sw.sink`: on the host in particle order, by the
# device's reduction on a device.
function _sink_total(::_HostBackend, sink::AbstractVector{T}, n::Int, np::Int) where {T}
    s = zero(T)
    @inbounds for p in 1:np
        s += sink[_sum_at(p, n, np)]
    end
    return s
end
_sink_total(::AbstractBackend, sink, n::Int, np::Int) =
    sum(view(sink, _sum_at(1, n, np):_sum_at(np, n, np)))

# --- the rate --------------------------------------------------------------------------

# What a cell of the zone adds to the sums of Quokka's `compute_Mdot_and_r_K`: the
# density, momentum, `c_s rho`, magnetic energy and pressure of the gas within `r_acc
# dx_max` of the sink (with Quokka's tolerance), and one for the cell count.
@inline function _bondi_terms(q, p, h, U::AbstractArray{T,4}, B, eos, x, y, z, geo) where {T}
    g = geo.g
    ii, jj, kk, ci, cj, ck = _zone_cell(q, p, h, x, y, z, geo)
    none = (zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))
    (ii == 0 || jj == 0 || kk == 0) && return none
    @inbounds xr = x[p] - g.xlo[1] - (ci + T(0.5)) * g.dx[1]
    @inbounds yr = y[p] - g.xlo[2] - (cj + T(0.5)) * g.dx[2]
    @inbounds zr = z[p] - g.xlo[3] - (ck + T(0.5)) * g.dx[3]
    xr * xr + yr * yr + zr * zr > geo.racc2 * T(_R_ACC_TOLERANCE) && return none
    i, j, k = ii + g.ng[1], jj + g.ng[2], kk + g.ng[3]
    cs, P, emag = _cell_thermo(U, B, eos, i, j, k)
    @inbounds rho = U[IRHO, i, j, k]
    @inbounds return (rho, U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k], cs * rho, emag,
                      P, one(T))
end

# Quokka's `compute_Mdot_and_r_K` from the sums of a zone: the Bondi-Hoyle-Lyttleton
# rate of a sink of mass `m` and velocity `(vxp, vyp, vzp)`, and the radius of its kernel.
@inline function _bondi_from_sums(sum_rho::T, sum_px::T, sum_py::T, sum_pz::T, sum_cs::T,
                                  sum_emag::T, sum_P::T, ncells::T, m::T, vxp::T, vyp::T,
                                  vzp::T, G::T, geo) where {T}
    rho_inf = sum_rho / ncells
    # relative to the sink, so that the rate is Galilean invariant
    vx_inf = sum_px / sum_rho - vxp
    vy_inf = sum_py / sum_rho - vyp
    vz_inf = sum_pz / sum_rho - vzp
    cs_inf = sum_cs / sum_rho
    beta = _plasma_beta(sum_P, sum_emag)
    # the fast speed, c_f^2 = c_s^2 + v_A^2 = c_s^2 (1 + 2/beta); at zero pressure
    # (beta = 0) that form is 0 * Inf, and v_A^2 = 2 E_mag / rho is its limit
    cf2 = beta > 0 ? cs_inf * cs_inf * (1 + 2 / beta) : 2 * sum_emag / sum_rho
    v2 = vx_inf * vx_inf + vy_inf * vy_inf + vz_inf * vz_inf
    # cold gas at rest about the sink, with no field: the Bondi radius is infinite, and
    # so is the rate (the formula gives Inf^2 * 0); `_cell_request` turns it into a
    # request for all of each cell's mass, which `_cell_keep` caps. A massless sink has
    # r_BH = 0 * Inf there, and the limit of G m / (v^2 + c_f^2) at m = 0: no rate.
    r_acc = geo.s * geo.dxmax
    v2 + cf2 > 0 || return (m > 0 ? T(Inf) : zero(T)), r_acc / 2
    r_BH = G * m / (v2 + cf2)
    lambda = T(exp(1.5) / 4)
    mdot = 4 * T(pi) * rho_inf * r_BH * r_BH * sqrt(v2 + lambda * lambda * cf2)
    r_K = r_BH < geo.dxmax / 4 ? geo.dxmax / 4 : r_BH <= r_acc / 2 ? r_BH : r_acc / 2
    return mdot, r_K
end

# The rate and kernel radius of sink `p` into `sink`, from the sums of its zone.
@inline function _bondi_sink!(p, sink, sums, np::Int, mass, vx, vy, vz, G, geo)
    @inbounds begin
        s = ntuple(n -> sums[_sum_at(p, n, np)], Val(8))
        mdot, r_K = _bondi_from_sums(s..., mass[p], vx[p], vy[p], vz[p], G, geo)
        sink[_sum_at(p, 1, np)] = mdot
        sink[_sum_at(p, 2, np)] = r_K
    end
    return nothing
end

# The rate of one sink at `(xp, yp, zp)` and the radius of its kernel, on the host:
# what `_bondi_terms` and `_bondi_from_sums` give the sink step.
function _bondi_rate(U::AbstractArray{T,4}, B, eos, G::T, geo, xp::T, yp::T, zp::T, m::T, vxp::T,
                     vyp::T, vzp::T) where {T}
    acc = ntuple(_ -> zero(T), Val(8))
    for q in 1:_zone_cells(geo.s)
        acc = map(+, acc, _bondi_terms(q, 1, 1, U, B, eos, (xp,), (yp,), (zp,), geo))
    end
    return _bondi_from_sums(acc..., m, vxp, vyp, vzp, G, geo)
end

# The kernel weight of the zone cell at squared distance `r2` from the sink, or zero
# when the cell is outside the kernel's zone.
@inline function _kernel_weight(r2::T, r_K::T, geo) where {T}
    r2 > geo.kernel2 * T(_R_ACC_TOLERANCE) && return zero(T)
    return isinf(geo.kernel2) ? one(T) : exp(-r2 / (r_K * r_K))
end

# The vector from the sink to the centre of lattice cell (ci, cj, ck).
@inline _zone_offset(g::CartesianGrid{T}, ci, cj, ck, xp, yp, zp) where {T} =
    (g.xlo[1] + (ci + T(0.5)) * g.dx[1] - xp,
     g.xlo[2] + (cj + T(0.5)) * g.dx[2] - yp,
     g.xlo[3] + (ck + T(0.5)) * g.dx[3] - zp)

# The kernel weight of zone cell `q` of sink `p`: the term of the zone's kernel sum.
@inline function _weight_terms(q, p, h, x, y, z, sink::AbstractVector{T}, np::Int, geo) where {T}
    ii, jj, kk, ci, cj, ck = _zone_cell(q, p, h, x, y, z, geo)
    (ii == 0 || jj == 0 || kk == 0) && return (zero(T),)
    @inbounds xo, yo, zo = _zone_offset(geo.g, ci, cj, ck, x[p], y[p], z[p])
    @inbounds return (_kernel_weight(xo * xo + yo * yo + zo * zo, sink[_sum_at(p, 2, np)], geo),)
end

@inline _copy_weight_sum!(p, sink, sums, np::Int) =
    (@inbounds sink[_sum_at(p, 3, np)] = sums[_sum_at(p, 1, np)]; nothing)

# --- accretion -------------------------------------------------------------------------

accrete!(ps, ::AbstractParticlePhysics, sim, dt) = 0.0
form_sinks!(ps, ::AbstractParticlePhysics, sim, dt) = 0

"""
    sink_step!(sim, dt) -> sim

The sinks' step over `dt`: accretion, then formation. [`step!`](@ref) calls it after
the drift and before the closing half-kick. Adds the mass accreted to
`sim.diag.mass_accreted` and the number of sinks formed to `sim.diag.sinks_formed`.
"""
function sink_step!(sim, dt)
    dtT = convert(eltype(sim.U), dt)
    # folds that return their sums: a closure here that updated captured state would
    # allocate on every call (Julia 1.10)
    accreted = _foldtypes(values(sim.particles), 0.0) do a, ps
        _foldtypes((b, m) -> b + accrete!(ps, m, sim, dtT), _physics(ps), a)
    end
    formed = _foldtypes(values(sim.particles), 0) do a, ps
        _foldtypes((b, m) -> b + form_sinks!(ps, m, sim, dtT), _physics(ps), a)
    end
    sim.diag.mass_accreted += accreted
    sim.diag.sinks_formed += formed
    _clear_zones!(sim)
    return sim
end

# `f(be, args...)` on the backend of the sinks. `sim.hw.backend` is a field of abstract
# type, so the host's is split out here, and a CPU step dispatches statically.
@inline function _on_sink_backend(f::F, sim, args::Vararg{Any,N}) where {F,N}
    be = _particle_backend(sim)
    be isa CPUThreads && return f(CPUThreads(), args...)
    be isa CPUSerial && return f(CPUSerial(), args...)
    return f(be, args...)
end

accrete!(ps::ParticleSet{T}, acc::SinkAccretion, sim, dt::T) where {T} =
    length(ps) == 0 ? 0.0 : _on_sink_backend(_accrete!, sim, ps, acc, sim, dt)

function _accrete!(be, ps::ParticleSet{T}, acc::SinkAccretion, sim, dt::T) where {T}
    np = length(ps)
    geo = _sink_geometry(sim, acc.r_acc, acc.uniform)
    sw = sim.sw
    nz = _zone_cells(acc.r_acc)
    lim = _sink_limits(sim, acc)
    pos = (ps.x, ps.y, ps.z, geo)
    _request_accretion!(be, sw, ps, sim.U, sim.B, sim.eos, lim[1], geo, dt)
    # Quokka's `UpdateParticleMassAndMomentumInBox`: each sink takes its share of each
    # cell, with the gas's momentum and, about the sink, its angular momentum
    _zone_sums!(be, sw, nz, np, Val(7), _take_terms,
                (sw.rate, sim.U, sim.B, sim.eos, ps.x, ps.y, ps.z, ps.vx, ps.vy, ps.vz, sw.sink,
                 np, geo, dt, cellvolume(geo.g), lim), pos)
    sbe = _scatter_backend(be)                 # the host's sinks in order, on one task
    launch!(sbe, 1:np, _update_sink!, ps.mass, ps.vx, ps.vy, ps.vz, ps.mdot, ps.Lx, ps.Ly,
            ps.Lz, sw.sums, sw.sink, np, dt)
    macc = _sink_total(be, sw.sink, 4, np)
    # Quokka's `UpdateHydroState`, each cell once
    _launch_zones!(be, nz, np, _gas_take_cell!,
                   (sim.U, sw.rate, sw.count, _scatter_adder(be), sim.B, sim.eos, ps.x, ps.y,
                    ps.z, geo, lim, sim.nscalars), pos)
    return Float64(macc)
end

# What the limit of a cell's accretion reads: the gravitational constant, the density
# floor and the largest Alfven speed (<= 0: none).
function _sink_limits(sim, acc::SinkAccretion)
    T = eltype(sim.U)
    return (T(sim.gw.params.G), T(sim.floors.rho), T(acc.max_alfven_speed))
end

# Quokka's `ComputeAccretionRateInBox`: each sink's rate, from the sums over its zone,
# and the sum of its kernel weights; then each sink adds to each cell of its zone the
# relative change of density it asks for, `-Mdot w / w_sum dt / (V rho)`, and counts
# itself there.
function _request_accretion!(be, sw::SinkWorkspace{T}, ps, U, B, eos, G, geo, dt::T) where {T}
    np = length(ps)
    nz = _zone_cells(geo.s)
    _sink_buffers!(sw, be, nz, np)
    pos = (ps.x, ps.y, ps.z, geo)
    _zone_sums!(be, sw, nz, np, Val(8), _bondi_terms, (U, B, eos, ps.x, ps.y, ps.z, geo), pos)
    sbe = _scatter_backend(be)                 # the host's sinks in order, on one task
    launch!(sbe, 1:np, _bondi_sink!, sw.sink, sw.sums, np, ps.mass, ps.vx, ps.vy, ps.vz, T(G),
            geo)
    _zone_sums!(be, sw, nz, np, Val(1), _weight_terms, (ps.x, ps.y, ps.z, sw.sink, np, geo), pos)
    launch!(sbe, 1:np, _copy_weight_sum!, sw.sink, sw.sums, np)
    _launch_zones!(be, nz, np, _request_cell!,
                   (sw.rate, sw.count, _scatter_adder(be), U, ps.x, ps.y, ps.z, sw.sink, np, geo,
                    dt, cellvolume(geo.g)), pos)
    return nothing
end

# A sink whose rate is infinite (`_bondi_from_sums`) asks each cell of its zone for all
# of its mass, whatever the kernel, and the quarter cap of `_cell_keep` then holds.
# A step of zero length takes nothing.
@inline _infinite_request(dt::T) where {T} = dt > 0 ? -one(T) : zero(T)

# The relative change of density that a sink of rate `mdot` asks of a zone cell of
# kernel weight `w`: the request pass and the update pass both compute it here, so a
# sink's share of a cell's summed request is exact.
@inline _cell_request(mdot::T, w::T, w_sum::T, dt::T, vol::T, rho::T) where {T} =
    isinf(mdot) ? _infinite_request(dt) : (-mdot * w / w_sum) * dt / (vol * rho)

# The request of sink `p` of zone cell `q`, added to the cell's, and the sink counted there.
@inline function _request_cell!(q, p, h, rate::AbstractArray{T,3}, count, add, U, x, y, z, sink,
                                np::Int, geo, dt::T, vol::T) where {T}
    g = geo.g
    ii, jj, kk, ci, cj, ck = _zone_cell(q, p, h, x, y, z, geo)
    (ii == 0 || jj == 0 || kk == 0) && return nothing
    @inbounds xo, yo, zo = _zone_offset(g, ci, cj, ck, x[p], y[p], z[p])
    r2 = xo * xo + yo * yo + zo * zo
    r2 > geo.kernel2 * T(_R_ACC_TOLERANCE) && return nothing
    @inbounds begin
        rho = U[IRHO, ii+g.ng[1], jj+g.ng[2], kk+g.ng[3]]
        mdot, r_K, w_sum = sink[_sum_at(p, 1, np)], sink[_sum_at(p, 2, np)], sink[_sum_at(p, 3, np)]
    end
    _scatter_add!(add, rate, ii, jj, kk,
                  _cell_request(mdot, _kernel_weight(r2, r_K, geo), w_sum, dt, vol, rho))
    _scatter_add!(add, count, ii, jj, kk, Int32(1))
    return nothing
end

# Quokka's `ComputeScaleDown`, for the cell (i, j, k) whose summed request is `req`: the
# fraction of its mass that the cell keeps where the Jeans density or a floor clamps it,
# and zero where it grants the request (capped at a quarter of its mass or not). A cell
# that the request leaves above the Jeans density is brought down to it, and no cell
# goes below the density floor (or the Alfven-speed floor). The clamped fraction is
# formed directly (rho_J / rho, not 1 + (rho_J / rho - 1), which rounds to 0 below
# rho_J / rho ~ 1e-16) and is never zero, and a cell is left strictly above the density
# floor, where `enforce_state!` would reset it, momentum and energy included. A function
# of the cell's state and summed request alone, so each pass that needs it computes it
# again and gets the same number.
@inline function _cell_keep(req::T, U, B, eos, i, j, k, dxmax::T, lim::NTuple{3,T}) where {T}
    G, rho_floor, max_alfven = lim
    req < 0 || return zero(T)
    keep = max(1 + req, T(0.75))
    clamped = false
    cs, P, emag = _cell_thermo(U, B, eos, i, j, k)
    @inbounds rho = U[IRHO, i, j, k]
    rho_J = _jeans_density(cs, emag, rho, dxmax, G)
    # Quokka tests the raw request here, not the capped one
    (1 + req) * rho > rho_J && (keep = rho_J / rho; clamped = true)
    floor_rho = rho_floor
    max_alfven > 0 && (floor_rho = max(floor_rho, 2 * emag / (max_alfven * max_alfven)))
    eff = min(floor_rho, rho)
    keep * rho < eff && (keep = eff / rho; clamped = true)
    if keep < 1 && !(keep * rho > rho_floor)
        keep = min(nextfloat(max(rho_floor, floatmin(T))) / rho, one(T))
        while keep < 1 && !(keep * rho > rho_floor)
            keep = nextfloat(keep)
        end
        clamped = true
    end
    return clamped ? keep : zero(T)
end

# What sink `p` takes from zone cell `q`: its share of the cell's request, `Mdot w / w_sum
# dt` where the cell grants every request, and otherwise its part of the request times
# the mass that the cell gives up; with it, the gas's momentum and, about the sink, its
# angular momentum.
@inline function _take_terms(q, p, h, rate, U::AbstractArray{T,4}, B, eos, x, y, z, vx, vy, vz,
                             sink, np::Int, geo, dt::T, vol::T, lim) where {T}
    g = geo.g
    ii, jj, kk, ci, cj, ck = _zone_cell(q, p, h, x, y, z, geo)
    none = (zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))
    (ii == 0 || jj == 0 || kk == 0) && return none
    @inbounds xo, yo, zo = _zone_offset(g, ci, cj, ck, x[p], y[p], z[p])
    r2 = xo * xo + yo * yo + zo * zo
    r2 > geo.kernel2 * T(_R_ACC_TOLERANCE) && return none
    i, j, k = ii + g.ng[1], jj + g.ng[2], kk + g.ng[3]
    @inbounds begin
        rho = U[IRHO, i, j, k]
        req = rate[ii, jj, kk]
        mdot, r_K, w_sum = sink[_sum_at(p, 1, np)], sink[_sum_at(p, 2, np)], sink[_sum_at(p, 3, np)]
    end
    keep = _cell_keep(req, U, B, eos, i, j, k, geo.dxmax, lim)
    w = _kernel_weight(r2, r_K, geo)
    dmc = if !(req < 0)
        zero(T)
    elseif iszero(keep) && req >= T(-0.25)     # the cell grants every request
        isinf(mdot) ? -_infinite_request(dt) * vol * rho : mdot * w / w_sum * dt
    else
        # this sink's part of the cell's request, as it was made, times the mass that
        # the cell gives up (a ratio of the limited to the requested change, formed
        # first, overflows for a subnormal request)
        rem = iszero(keep) ? T(0.25) : 1 - keep
        _cell_request(mdot, w, w_sum, dt, vol, rho) / req * (rem * vol * rho)
    end
    @inbounds vxc, vyc, vzc = U[IMX, i, j, k] / rho, U[IMY, i, j, k] / rho, U[IMZ, i, j, k] / rho
    @inbounds vrx, vry, vrz = vxc - vx[p], vyc - vy[p], vzc - vz[p]
    return (dmc, dmc * vxc, dmc * vyc, dmc * vzc, dmc * (yo * vrz - zo * vry),
            dmc * (zo * vrx - xo * vrz), dmc * (xo * vry - yo * vrx))
end

# Sink `p` takes the sums of its zone: mass, momentum (so its velocity) and angular
# momentum, and `mdot`; the mass taken goes to `sink` for the total.
@inline function _update_sink!(p, mass, vx, vy, vz, mdot, Lx, Ly, Lz, sums, sink, np::Int,
                               dt::T) where {T}
    @inbounds begin
        dm = sums[_sum_at(p, 1, np)]
        m = mass[p]
        mnew = m + dm
        mass[p] = mnew
        if mnew > 0          # a massless sink accretes nothing, and keeps its velocity
            vx[p] = (m * vx[p] + sums[_sum_at(p, 2, np)]) / mnew
            vy[p] = (m * vy[p] + sums[_sum_at(p, 3, np)]) / mnew
            vz[p] = (m * vz[p] + sums[_sum_at(p, 4, np)]) / mnew
        end
        mdot[p] = dt > 0 ? dm / dt : zero(T)     # a step of zero length takes nothing
        Lx[p] += sums[_sum_at(p, 5, np)]
        Ly[p] += sums[_sum_at(p, 6, np)]
        Lz[p] += sums[_sum_at(p, 7, np)]
        sink[_sum_at(p, 4, np)] = dm
    end
    return nothing
end

# Whether this pass takes cell (i, j, k) of `count`: once, by the first sink whose zone
# covers it, which turns the count negative. Formation reads it as nonzero all the
# same, and `_clear_zones!` zeroes it. On a device the turn is a compare-and-swap
# (`HonghuKernelAbstractionsExt`).
@inline function _claim!(::_PlainAdd, count, i, j, k)
    @inbounds c = count[i, j, k]
    c > 0 || return false
    @inbounds count[i, j, k] = -c
    return true
end

# Quokka's `UpdateHydroState` for zone cell `q` of sink `p`, if this sink takes the cell:
# the density, the momentum, the gas part of the total energy and the mass scalars
# shrink to the fraction that the cell keeps, so the velocity, the specific internal
# energy and the mass fractions are kept, and the field with its energy.
@inline function _gas_take_cell!(q, p, h, U::AbstractArray{T,4}, rate, count, add, B, eos, x, y,
                                 z, geo, lim, nscalars::Int) where {T}
    g = geo.g
    ii, jj, kk, _, _, _ = _zone_cell(q, p, h, x, y, z, geo)
    (ii == 0 || jj == 0 || kk == 0) && return nothing
    _claim!(add, count, ii, jj, kk) || return nothing
    i, j, k = ii + g.ng[1], jj + g.ng[2], kk + g.ng[3]
    @inbounds req = rate[ii, jj, kk]
    keep = _cell_keep(req, U, B, eos, i, j, k, geo.dxmax, lim)
    f = iszero(keep) ? max(1 + req, T(0.75)) : keep
    emag = T(magnetic_energy(B, i, j, k))
    @inbounds begin
        rho, mx, my, mz = U[IRHO, i, j, k], U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k]
        E = U[IEGAS, i, j, k]
        U[IRHO, i, j, k] = rho * f
        U[IMX, i, j, k] = mx * f
        U[IMY, i, j, k] = my * f
        U[IMZ, i, j, k] = mz * f
        U[IEGAS, i, j, k] = (E - emag) * f + emag
        for n in 1:nscalars
            U[scalar_index(n), i, j, k] *= f
        end
    end
    return nothing
end

# Every buffer back to zero over the zones of the sinks; a sink formed in this step
# clears cells that are already clear.
function _clear_zones!(sim)
    _foreach(values(sim.particles)) do ps
        _foreach(m -> _clear_zones!(sim, ps, m), _physics(ps))
    end
    return nothing
end
_clear_zones!(sim, ps, ::AbstractParticlePhysics) = nothing
_clear_zones!(sim, ps, acc::SinkAccretion) =
    length(ps) == 0 ? nothing : _on_sink_backend(_clear_zones!, sim, sim, ps, acc)
function _clear_zones!(be::AbstractBackend, sim, ps, acc::SinkAccretion)
    geo = _sink_geometry(sim, acc.r_acc, acc.uniform)
    _launch_zones!(be, _zone_cells(acc.r_acc), length(ps), _clear_zone_cell!,
                   (sim.sw.rate, sim.sw.count, ps.x, ps.y, ps.z, geo), (ps.x, ps.y, ps.z, geo))
    return nothing
end

# Zone cell `q` of sink `p` cleared. Where zones overlap, every sink writes the same zeros.
@inline function _clear_zone_cell!(q, p, h, rate::AbstractArray{T,3}, count, x, y, z, geo) where {T}
    ii, jj, kk, _, _, _ = _zone_cell(q, p, h, x, y, z, geo)
    (ii == 0 || jj == 0 || kk == 0) && return nothing
    @inbounds rate[ii, jj, kk] = zero(T)
    @inbounds count[ii, jj, kk] = Int32(0)
    return nothing
end

# --- formation -------------------------------------------------------------------------

# Quokka's `checkSinkCreation`, one cell: denser than the Jeans density, in no zone,
# and the densest of the cells within `s` cells (ties allowed); and, Honghu's, with mass
# above the density it would keep (`_formation_keep`), so that gas at the density floor
# flags nothing: on a device every flagged cell is copied to the host. Flags the cell
# and returns whether it did.
@inline function _sink_candidate_cell(i, j, k, flag, count, U::AbstractArray{T,4}, B, eos,
                                      g::CartesianGrid{T}, G::T, dxmax::T, s::Int,
                                      periodic::NTuple{3,Bool}, rho_floor::T) where {T}
    ii, jj, kk = i - g.ng[1], j - g.ng[2], k - g.ng[3]
    @inbounds flag[ii, jj, kk] = false
    @inbounds count[ii, jj, kk] == 0 || return false
    cs, P, emag = _cell_thermo(U, B, eos, i, j, k)
    @inbounds rho = U[IRHO, i, j, k]
    rho_J = _jeans_density(cs, emag, rho, dxmax, G)
    rho > rho_J || return false
    rho > _keep_density(rho_J, rho_floor) || return false
    for c in -s:s, b in -s:s, a in -s:s
        (a == 0 && b == 0 && c == 0) && continue
        a * a + b * b + c * c <= s * s || continue
        ni = _zone_index(ii - 1 + a, g.n[1], periodic[1])
        nj = _zone_index(jj - 1 + b, g.n[2], periodic[2])
        nk = _zone_index(kk - 1 + c, g.n[3], periodic[3])
        (ni == 0 || nj == 0 || nk == 0) && continue
        @inbounds U[IRHO, ni+g.ng[1], nj+g.ng[2], nk+g.ng[3]] > rho && return false
    end
    @inbounds flag[ii, jj, kk] = true
    return true
end

# Add to `taken` the linear index of each interior cell in the zone of a sink at the
# centre of interior cell `at`, as the accretion pass counts it: the cells within
# `s dx_max` of it, or its whole cube.
function _take_zone!(taken::Set{Int}, at::NTuple{3,Int}, g::CartesianGrid{T}, s::Int,
                     uniform::Bool, periodic::NTuple{3,Bool}) where {T}
    dxmax = max(g.dx[1], g.dx[2], g.dx[3])
    racc2 = T(s * s) * dxmax * dxmax * T(_R_ACC_TOLERANCE)
    for c in -s:s, b in -s:s, a in -s:s
        ii = _zone_index(at[1] - 1 + a, g.n[1], periodic[1])
        jj = _zone_index(at[2] - 1 + b, g.n[2], periodic[2])
        kk = _zone_index(at[3] - 1 + c, g.n[3], periodic[3])
        (ii == 0 || jj == 0 || kk == 0) && continue
        r2 = (a * g.dx[1])^2 + (b * g.dx[2])^2 + (c * g.dx[3])^2
        (uniform || r2 <= racc2) && push!(taken, ii + g.n[1] * (jj - 1 + g.n[2] * (kk - 1)))
    end
    return nothing
end

# The interior cell of linear index `l` of an interior array.
@inline function _interior_cell(l::Integer, n::NTuple{3,Int})
    r = Int(l) - 1
    return (r % n[1] + 1, (r ÷ n[1]) % n[2] + 1, r ÷ (n[1] * n[2]) + 1)
end

# The density that forming a sink leaves cell (i, j, k): rho_J, but strictly above the
# density floor, where `enforce_state!` would reset it and make again mass given to the
# sink. With the cell's density and magnetic energy.
@inline function _formation_keep(U::AbstractArray{T,4}, B, eos, i, j, k, dxmax::T, G::T,
                                 rho_floor::T) where {T}
    cs, P, emag = _cell_thermo(U, B, eos, i, j, k)
    @inbounds rho = U[IRHO, i, j, k]
    return rho, _keep_density(_jeans_density(cs, emag, rho, dxmax, G), rho_floor), emag
end

@inline function _keep_density(rho_J::T, rho_floor::T) where {T}
    rho_keep = max(rho_J, rho_floor)
    while !(rho_keep > rho_floor)
        rho_keep = nextfloat(rho_keep)
    end
    return rho_keep
end

# Candidate `c`, the flagged cell of linear index `cand[c]`, its flag cleared: whether it
# has mass above what it would keep, and the sink it would form, at its centre with that
# mass and its velocity, into column `c` of `out`. Reads the state only.
@inline function _sink_candidate!(c, out::AbstractArray{T}, cand, flag, U, B, eos,
                                  g::CartesianGrid{T}, dxmax::T, G::T, rho_floor::T,
                                  vol::T) where {T}
    @inbounds begin
        l = cand[c]
        flag[l] = false
        ii, jj, kk = _interior_cell(l, g.n)
        i, j, k = ii + g.ng[1], jj + g.ng[2], kk + g.ng[3]
        rho, rho_keep, _ = _formation_keep(U, B, eos, i, j, k, dxmax, G, rho_floor)
        x, y, z = cellcenter(g, i, j, k)
        out[1, c] = rho > rho_keep ? one(T) : zero(T)
        out[2, c] = x
        out[3, c] = y
        out[4, c] = z
        out[5, c] = (rho - rho_keep) * vol
        out[6, c] = U[IMX, i, j, k] / rho
        out[7, c] = U[IMY, i, j, k] / rho
        out[8, c] = U[IMZ, i, j, k] / rho
    end
    return nothing
end

# The gas of cell `cells[c]`, which forms a sink: it keeps `rho_keep`. The field and its
# energy stay; the kinetic and internal energy leave with the mass, both in proportion
# to it at fixed velocity and temperature: E - E_B is scaled, as `_gas_take_cell!` does
# (subtracting the part that leaves would cancel to zero for a cell that keeps less
# than 1e-16 of its mass), and the mass scalars with the density.
@inline function _form_sink_cell!(c, cells, U::AbstractArray{T,4}, B, eos, g::CartesianGrid{T},
                                  dxmax::T, G::T, rho_floor::T, nscalars::Int) where {T}
    @inbounds begin
        ii, jj, kk = _interior_cell(cells[c], g.n)
        i, j, k = ii + g.ng[1], jj + g.ng[2], kk + g.ng[3]
        rho, rho_keep, emag = _formation_keep(U, B, eos, i, j, k, dxmax, G, rho_floor)
        sc = rho_keep / rho
        mx, my, mz, E = U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k], U[IEGAS, i, j, k]
        U[IEGAS, i, j, k] = (E - emag) * sc + emag
        U[IRHO, i, j, k] = rho_keep
        U[IMX, i, j, k] = mx * sc
        U[IMY, i, j, k] = my * sc
        U[IMZ, i, j, k] = mz * sc
        for n in 1:nscalars
            U[scalar_index(n), i, j, k] *= sc
        end
    end
    return nothing
end

# Quokka's sink creation: the cells are flagged by a cell kernel from the state after
# accretion, then each flagged cell, in cell order, gives a sink its mass above the
# Jeans density (`initializeSinkLikeParticles`). A flagged cell in the zone of a sink
# formed before it in this step forms none: two cells that tie, or two maxima closer
# than a zone, form one sink, the first in cell order. Quokka forms both. Flagged cells
# are rare: the host chooses among them from a copy of their candidates, the chosen
# cells give up their mass in one kernel, and the sinks are added at once. Returns the
# number formed.
form_sinks!(ps::ParticleSet{T}, f::SinkFormation, sim, dt::T) where {T} =
    sim.t >= f.start_time ? _on_sink_backend(_form_sinks!, sim, ps, f, sim) : 0

function _form_sinks!(be, ps::ParticleSet{T}, f::SinkFormation, sim) where {T}
    g = sim.grid
    sw = sim.sw
    G = T(sim.gw.params.G)
    rho_floor = T(sim.floors.rho)
    dxmax = max(g.dx[1], g.dx[2], g.dx[3])
    nflag = launch_reduce(+, 0, be, interior_box(g), _sink_candidate_cell, sw.flag, sw.count,
                          sim.U, sim.B, sim.eos, g, G, dxmax, f.r_acc, sw.periodic, rho_floor)
    nflag == 0 && return 0
    # `vec` marks `sw.flag` shared on Julia 1.10, which is harmless: it is never resized
    cand = findall(vec(sw.flag))                  # in cell order, where the flags are
    nc = length(cand)
    out = similar(sw.rate, T, (8, nc))
    launch!(be, 1:nc, _sink_candidate!, out, cand, sw.flag, sim.U, sim.B, sim.eos, g, dxmax, G,
            rho_floor, cellvolume(g))
    hout, hcand = _host_array(out), _host_array(cand)
    sel = Int[]
    # The cells of the chosen sinks' zones, each zone entered once: uniform unstable gas
    # flags every cell, and a test against every chosen sink would be quadratic in them.
    taken = Set{Int}()
    for c in 1:nc
        hout[1, c] > 0 || continue                # no mass to give (round-off)
        hcand[c] in taken && continue             # in the zone of a sink just chosen
        push!(sel, c)
        _take_zone!(taken, _interior_cell(hcand[c], g.n), g, f.r_acc, f.uniform, sw.periodic)
    end
    isempty(sel) && return 0
    launch!(be, 1:length(sel), _form_sink_cell!, to_backend(be, hcand[sel]), sim.U, sim.B,
            sim.eos, g, dxmax, G, rho_floor, sim.nscalars)
    add_particles!(sim, ps.name; x=hout[2, sel], y=hout[3, sel], z=hout[4, sel],
                   mass=hout[5, sel], vx=hout[6, sel], vy=hout[7, sel], vz=hout[8, sel])
    return length(sel)
end
