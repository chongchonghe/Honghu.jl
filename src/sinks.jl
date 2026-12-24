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
# - The passes are serial over sinks, in particle order, so the bits are those of any
#   thread count, without atomics or Quokka's round-off stripping (`roundoffMultiFab`).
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
_device_name(::SinkAccretion) = "sink accretion"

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
_device_name(::SinkFormation) = "sink formation"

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
    SinkWorkspace{T}

The per-cell buffers of the sinks, over the interior cells: `rate`, the relative
change of density that the sinks ask of each cell, and then zero where the cell
grants it or the fraction of its mass that the cell keeps where the Jeans density or
a floor clamps it; `scale`, that request, kept for the sinks to divide the removal
in proportion to their shares of it; `count`, the
number of zones that cover the cell (negative while the cell is being limited, and
read by formation); and `flag`, the cells that form a sink. Allocated once by
[`Simulation`](@ref) when it has sinks; every buffer is back to zero between steps.
"""
struct SinkWorkspace{T<:AbstractFloat}
    rate::Array{T,3}
    scale::Array{T,3}
    count::Array{Int32,3}
    flag::Array{Bool,3}
    periodic::NTuple{3,Bool}
end

function SinkWorkspace(grid::CartesianGrid{T}, boundaries::Boundaries) where {T}
    n = grid.n
    return SinkWorkspace{T}(zeros(T, n), ones(T, n), zeros(Int32, n), zeros(Bool, n),
                            gravity_boundaries(boundaries, grid))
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

# Quokka's `compute_Mdot_and_r_K`: the Bondi-Hoyle-Lyttleton rate of sink `p` from the
# gas of its zone, and the radius of its kernel.
function _bondi_rate(U::AbstractArray{T,4}, B, eos, G::T, geo, ix, iy, iz, xp::T, yp::T, zp::T,
                     m::T, vxp::T, vyp::T, vzp::T) where {T}
    g = geo.g
    s = geo.s
    ncells = 0
    sum_rho = sum_px = sum_py = sum_pz = sum_cs = sum_emag = sum_P = zero(T)
    for c in -s:s, b in -s:s, a in -s:s
        ii = _zone_index(ix + a, g.n[1], geo.periodic[1])
        jj = _zone_index(iy + b, g.n[2], geo.periodic[2])
        kk = _zone_index(iz + c, g.n[3], geo.periodic[3])
        (ii == 0 || jj == 0 || kk == 0) && continue
        x = xp - g.xlo[1] - (ix + a + T(0.5)) * g.dx[1]
        y = yp - g.xlo[2] - (iy + b + T(0.5)) * g.dx[2]
        z = zp - g.xlo[3] - (iz + c + T(0.5)) * g.dx[3]
        x * x + y * y + z * z > geo.racc2 * T(_R_ACC_TOLERANCE) && continue
        i, j, k = ii + g.ng[1], jj + g.ng[2], kk + g.ng[3]
        cs, P, emag = _cell_thermo(U, B, eos, i, j, k)
        @inbounds rho = U[IRHO, i, j, k]
        sum_rho += rho
        @inbounds sum_px += U[IMX, i, j, k]
        @inbounds sum_py += U[IMY, i, j, k]
        @inbounds sum_pz += U[IMZ, i, j, k]
        sum_cs += cs * rho
        sum_emag += emag
        sum_P += P
        ncells += 1
    end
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
    # request for all of each cell's mass, which `_limit_accretion!` caps. A massless
    # sink has r_BH = 0 * Inf there, and the limit of G m / (v^2 + c_f^2) at m = 0: no rate.
    r_acc = geo.s * geo.dxmax
    v2 + cf2 > 0 || return (m > 0 ? T(Inf) : zero(T)), r_acc / 2
    r_BH = G * m / (v2 + cf2)
    lambda = T(exp(1.5) / 4)
    mdot = 4 * T(pi) * rho_inf * r_BH * r_BH * sqrt(v2 + lambda * lambda * cf2)
    r_K = r_BH < geo.dxmax / 4 ? geo.dxmax / 4 : r_BH <= r_acc / 2 ? r_BH : r_acc / 2
    return mdot, r_K
end

# The kernel weight of the zone cell at offset (x, y, z) from the sink, or zero when the
# cell is outside the zone.
@inline function _kernel_weight(r2::T, r_K::T, geo) where {T}
    r2 > geo.kernel2 * T(_R_ACC_TOLERANCE) && return zero(T)
    return isinf(geo.kernel2) ? one(T) : exp(-r2 / (r_K * r_K))
end

# The sum of the kernel weights of a zone.
function _kernel_sum(geo, ix, iy, iz, xp::T, yp::T, zp::T, r_K::T) where {T}
    g = geo.g
    s = geo.s
    w_sum = zero(T)
    for c in -s:s, b in -s:s, a in -s:s
        _zone_index(ix + a, g.n[1], geo.periodic[1]) == 0 && continue
        _zone_index(iy + b, g.n[2], geo.periodic[2]) == 0 && continue
        _zone_index(iz + c, g.n[3], geo.periodic[3]) == 0 && continue
        x, y, z = _zone_offset(g, ix + a, iy + b, iz + c, xp, yp, zp)
        w_sum += _kernel_weight(x * x + y * y + z * z, r_K, geo)
    end
    return w_sum
end

# The vector from the sink to the centre of lattice cell (ci, cj, ck).
@inline _zone_offset(g::CartesianGrid{T}, ci, cj, ck, xp, yp, zp) where {T} =
    (g.xlo[1] + (ci + T(0.5)) * g.dx[1] - xp,
     g.xlo[2] + (cj + T(0.5)) * g.dx[2] - yp,
     g.xlo[3] + (ck + T(0.5)) * g.dx[3] - zp)

@inline _host(ps, p, g) = (_host_cell(ps.x[p], g.xlo[1], g.dx[1], g.n[1]),
                           _host_cell(ps.y[p], g.xlo[2], g.dx[2], g.n[2]),
                           _host_cell(ps.z[p], g.xlo[3], g.dx[3], g.n[3]))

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

function accrete!(ps::ParticleSet{T}, acc::SinkAccretion, sim, dt::T) where {T}
    length(ps) == 0 && return 0.0
    geo = _sink_geometry(sim, acc.r_acc, acc.uniform)
    G = sim.gw.params.G
    sw = sim.sw
    _request_accretion!(sw, ps, sim.U, sim.B, sim.eos, G, geo, dt)
    _limit_accretion!(sw, ps, sim.U, sim.B, sim.eos, G, geo, sim.floors.rho,
                      T(acc.max_alfven_speed))
    macc = _update_sinks!(sw, ps, sim.U, sim.B, sim.eos, G, geo, dt)
    _update_gas!(sw, ps, sim.U, sim.B, geo, sim.nscalars)
    return Float64(macc)
end

# A sink whose rate is infinite (`_bondi_rate`) asks each cell of its zone for all of
# its mass, whatever the kernel, and the quarter cap of `_limit_accretion!` then holds.
# A step of zero length takes nothing.
@inline _infinite_request(dt::T) where {T} = dt > 0 ? -one(T) : zero(T)

# The relative change of density that a sink of rate `mdot` asks of a zone cell of
# kernel weight `w`: the request pass and the update pass both compute it here, so a
# sink's share of a cell's summed request is exact.
@inline _cell_request(mdot::T, w::T, w_sum::T, dt::T, vol::T, rho::T) where {T} =
    isinf(mdot) ? _infinite_request(dt) : (-mdot * w / w_sum) * dt / (vol * rho)

# Quokka's `ComputeAccretionRateInBox`: each sink adds to each cell of its zone the
# relative change of density it asks for, `-Mdot w / w_sum dt / (V rho)`, and counts
# itself there.
function _request_accretion!(sw::SinkWorkspace{T}, ps, U, B, eos, G, geo, dt::T) where {T}
    g = geo.g
    s = geo.s
    vol = cellvolume(g)
    @inbounds for p in 1:length(ps)
        ix, iy, iz = _host(ps, p, g)
        xp, yp, zp = ps.x[p], ps.y[p], ps.z[p]
        mdot, r_K = _bondi_rate(U, B, eos, G, geo, ix, iy, iz, xp, yp, zp, ps.mass[p],
                                ps.vx[p], ps.vy[p], ps.vz[p])
        w_sum = _kernel_sum(geo, ix, iy, iz, xp, yp, zp, r_K)
        for c in -s:s, b in -s:s, a in -s:s
            ii = _zone_index(ix + a, g.n[1], geo.periodic[1])
            jj = _zone_index(iy + b, g.n[2], geo.periodic[2])
            kk = _zone_index(iz + c, g.n[3], geo.periodic[3])
            (ii == 0 || jj == 0 || kk == 0) && continue
            x, y, z = _zone_offset(g, ix + a, iy + b, iz + c, xp, yp, zp)
            r2 = x * x + y * y + z * z
            r2 > geo.kernel2 * T(_R_ACC_TOLERANCE) && continue
            rho = U[IRHO, ii+g.ng[1], jj+g.ng[2], kk+g.ng[3]]
            sw.rate[ii, jj, kk] += _cell_request(mdot, _kernel_weight(r2, r_K, geo), w_sum,
                                                 dt, vol, rho)
            sw.count[ii, jj, kk] += Int32(1)
        end
    end
    return nothing
end

# Quokka's `ComputeScaleDown`, over the cells of the zones, each once: the summed
# request is capped at a quarter of the cell's mass, then a cell that the request
# leaves above the Jeans density is brought down to it, and no cell goes below the
# density floor (or the Alfven-speed floor). A limited cell's count turns negative.
# `scale` then holds the request, and `rate` zero where the cell grants it (capped at
# a quarter or not), or the fraction of its mass that the cell keeps where the Jeans
# density or a floor clamps it, formed directly (rho_J / rho, not 1 + (rho_J / rho - 1),
# which rounds to 0 below rho_J / rho ~ 1e-16); a clamped fraction is never zero. A
# cell is left strictly above the density floor, where `enforce_state!` would reset
# it, momentum and energy included.
function _limit_accretion!(sw::SinkWorkspace{T}, ps, U, B, eos, G, geo, rho_floor::T,
                           max_alfven::T) where {T}
    g = geo.g
    s = geo.s
    @inbounds for p in 1:length(ps)
        ix, iy, iz = _host(ps, p, g)
        for c in -s:s, b in -s:s, a in -s:s
            ii = _zone_index(ix + a, g.n[1], geo.periodic[1])
            jj = _zone_index(iy + b, g.n[2], geo.periodic[2])
            kk = _zone_index(iz + c, g.n[3], geo.periodic[3])
            (ii == 0 || jj == 0 || kk == 0) && continue
            sw.count[ii, jj, kk] > 0 || continue        # outside every zone, or done
            sw.count[ii, jj, kk] = -sw.count[ii, jj, kk]
            req = sw.rate[ii, jj, kk]
            sw.scale[ii, jj, kk] = req
            sw.rate[ii, jj, kk] = zero(T)
            req < 0 || continue
            i, j, k = ii + g.ng[1], jj + g.ng[2], kk + g.ng[3]
            keep = max(1 + req, T(0.75))
            clamped = false
            cs, P, emag = _cell_thermo(U, B, eos, i, j, k)
            rho = U[IRHO, i, j, k]
            rho_J = _jeans_density(cs, emag, rho, geo.dxmax, G)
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
            clamped && (sw.rate[ii, jj, kk] = keep)
        end
    end
    return nothing
end

# Quokka's `UpdateParticleMassAndMomentumInBox`: each sink takes its share of each cell,
# `Mdot w / w_sum dt` times the cell's scale, with the gas's momentum and, about the
# sink, its angular momentum. The rate and kernel are computed again from the same
# state, so they are those of the request. Returns the mass accreted by all sinks.
function _update_sinks!(sw::SinkWorkspace{T}, ps, U, B, eos, G, geo, dt::T) where {T}
    g = geo.g
    s = geo.s
    vol = cellvolume(g)
    macc = zero(T)
    @inbounds for p in 1:length(ps)
        ix, iy, iz = _host(ps, p, g)
        xp, yp, zp = ps.x[p], ps.y[p], ps.z[p]
        pvx, pvy, pvz = ps.vx[p], ps.vy[p], ps.vz[p]
        mdot, r_K = _bondi_rate(U, B, eos, G, geo, ix, iy, iz, xp, yp, zp, ps.mass[p],
                                pvx, pvy, pvz)
        w_sum = _kernel_sum(geo, ix, iy, iz, xp, yp, zp, r_K)
        dm = dpx = dpy = dpz = dLx = dLy = dLz = zero(T)
        for c in -s:s, b in -s:s, a in -s:s
            ii = _zone_index(ix + a, g.n[1], geo.periodic[1])
            jj = _zone_index(iy + b, g.n[2], geo.periodic[2])
            kk = _zone_index(iz + c, g.n[3], geo.periodic[3])
            (ii == 0 || jj == 0 || kk == 0) && continue
            x, y, z = _zone_offset(g, ix + a, iy + b, iz + c, xp, yp, zp)
            r2 = x * x + y * y + z * z
            r2 > geo.kernel2 * T(_R_ACC_TOLERANCE) && continue
            i, j, k = ii + g.ng[1], jj + g.ng[2], kk + g.ng[3]
            rho = U[IRHO, i, j, k]
            w = _kernel_weight(r2, r_K, geo)
            req = sw.scale[ii, jj, kk]
            keep = sw.rate[ii, jj, kk]
            dmc = if !(req < 0)
                zero(T)
            elseif iszero(keep) && req >= T(-0.25)     # the cell grants every request
                isinf(mdot) ? -_infinite_request(dt) * vol * rho : mdot * w / w_sum * dt
            else
                # this sink's part of the cell's request, as it was made, times the mass
                # that the cell gives up (a ratio of the limited to the requested change,
                # formed first, overflows for a subnormal request)
                rem = iszero(keep) ? T(0.25) : 1 - keep
                _cell_request(mdot, w, w_sum, dt, vol, rho) / req * (rem * vol * rho)
            end
            vx, vy, vz = U[IMX, i, j, k] / rho, U[IMY, i, j, k] / rho, U[IMZ, i, j, k] / rho
            vrx, vry, vrz = vx - pvx, vy - pvy, vz - pvz
            dm += dmc
            dpx += dmc * vx
            dpy += dmc * vy
            dpz += dmc * vz
            dLx += dmc * (y * vrz - z * vry)
            dLy += dmc * (z * vrx - x * vrz)
            dLz += dmc * (x * vry - y * vrx)
        end
        m = ps.mass[p]
        mnew = m + dm
        ps.mass[p] = mnew
        if mnew > 0          # a massless sink accretes nothing, and keeps its velocity
            ps.vx[p] = (m * pvx + dpx) / mnew
            ps.vy[p] = (m * pvy + dpy) / mnew
            ps.vz[p] = (m * pvz + dpz) / mnew
        end
        ps.mdot[p] = dt > 0 ? dm / dt : zero(T)     # a step of zero length takes nothing
        ps.Lx[p] += dLx
        ps.Ly[p] += dLy
        ps.Lz[p] += dLz
        macc += dm
    end
    return macc
end

# Quokka's `UpdateHydroState`, over the cells of the zones, each once: the density, the
# momentum, the gas part of the total energy and the mass scalars shrink to the
# fraction that the cell keeps, so the velocity, the specific internal energy and the mass
# fractions are kept, and the field with its energy. The counts turn positive again.
function _update_gas!(sw::SinkWorkspace{T}, ps, U::AbstractArray{T,4}, B, geo, nscalars::Int) where {T}
    g = geo.g
    s = geo.s
    @inbounds for p in 1:length(ps)
        ix, iy, iz = _host(ps, p, g)
        for c in -s:s, b in -s:s, a in -s:s
            ii = _zone_index(ix + a, g.n[1], geo.periodic[1])
            jj = _zone_index(iy + b, g.n[2], geo.periodic[2])
            kk = _zone_index(iz + c, g.n[3], geo.periodic[3])
            (ii == 0 || jj == 0 || kk == 0) && continue
            sw.count[ii, jj, kk] < 0 || continue
            sw.count[ii, jj, kk] = -sw.count[ii, jj, kk]
            keep = sw.rate[ii, jj, kk]
            f = iszero(keep) ? max(1 + sw.scale[ii, jj, kk], T(0.75)) : keep
            i, j, k = ii + g.ng[1], jj + g.ng[2], kk + g.ng[3]
            emag = T(magnetic_energy(B, i, j, k))
            U[IRHO, i, j, k] *= f
            U[IMX, i, j, k] *= f
            U[IMY, i, j, k] *= f
            U[IMZ, i, j, k] *= f
            U[IEGAS, i, j, k] = (U[IEGAS, i, j, k] - emag) * f + emag
            for n in 1:nscalars
                U[scalar_index(n), i, j, k] *= f
            end
        end
    end
    return nothing
end

# Every buffer back to zero (and `scale` to one) over the zones of the sinks; a sink
# formed in this step clears cells that are already clear.
function _clear_zones!(sim)
    _foreach(values(sim.particles)) do ps
        _foreach(m -> _clear_zones!(sim.sw, ps, m, sim.grid), _physics(ps))
    end
    return nothing
end
_clear_zones!(sw, ps, ::AbstractParticlePhysics, g) = nothing
function _clear_zones!(sw::SinkWorkspace{T}, ps, acc::SinkAccretion, g) where {T}
    s = acc.r_acc
    @inbounds for p in 1:length(ps)
        ix, iy, iz = _host(ps, p, g)
        for c in -s:s, b in -s:s, a in -s:s
            ii = _zone_index(ix + a, g.n[1], sw.periodic[1])
            jj = _zone_index(iy + b, g.n[2], sw.periodic[2])
            kk = _zone_index(iz + c, g.n[3], sw.periodic[3])
            (ii == 0 || jj == 0 || kk == 0) && continue
            sw.rate[ii, jj, kk] = zero(T)
            sw.scale[ii, jj, kk] = one(T)
            sw.count[ii, jj, kk] = Int32(0)
        end
    end
    return nothing
end

# --- formation -------------------------------------------------------------------------

# Quokka's `checkSinkCreation`, one cell: denser than the Jeans density, in no zone,
# and the densest of the cells within `s` cells (ties allowed). Flags the cell and
# returns whether it did.
@inline function _sink_candidate_cell(i, j, k, flag, count, U::AbstractArray{T,4}, B, eos,
                                      g::CartesianGrid{T}, G::T, dxmax::T, s::Int,
                                      periodic::NTuple{3,Bool}) where {T}
    ii, jj, kk = i - g.ng[1], j - g.ng[2], k - g.ng[3]
    @inbounds flag[ii, jj, kk] = false
    @inbounds count[ii, jj, kk] == 0 || return false
    cs, P, emag = _cell_thermo(U, B, eos, i, j, k)
    @inbounds rho = U[IRHO, i, j, k]
    rho > _jeans_density(cs, emag, rho, dxmax, G) || return false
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

# Count the zone of a sink at the centre of lattice cell (ci, cj, ck) in `sw.count`, as
# the accretion pass would: the cells within `s dx_max` of it, or its whole cube.
function _mark_zone!(sw::SinkWorkspace{T}, g::CartesianGrid{T}, ci, cj, ck, s::Int,
                     uniform::Bool) where {T}
    dxmax = max(g.dx[1], g.dx[2], g.dx[3])
    racc2 = T(s * s) * dxmax * dxmax * T(_R_ACC_TOLERANCE)
    @inbounds for c in -s:s, b in -s:s, a in -s:s
        ii = _zone_index(ci + a, g.n[1], sw.periodic[1])
        jj = _zone_index(cj + b, g.n[2], sw.periodic[2])
        kk = _zone_index(ck + c, g.n[3], sw.periodic[3])
        (ii == 0 || jj == 0 || kk == 0) && continue
        r2 = (a * g.dx[1])^2 + (b * g.dx[2])^2 + (c * g.dx[3])^2
        (uniform || r2 <= racc2) && (sw.count[ii, jj, kk] += Int32(1))
    end
    return nothing
end

# Quokka's sink creation: the cells are flagged on threads from the state after
# accretion, then each flagged cell, in cell order, gives a sink its mass above the
# Jeans density (`initializeSinkLikeParticles`). Each new sink counts its zone at once,
# so a flagged cell in it forms none: two cells that tie, or two maxima closer than a
# zone, form one sink, the first in cell order. Quokka forms both. Returns the number
# formed.
function form_sinks!(ps::ParticleSet{T}, f::SinkFormation, sim, dt::T) where {T}
    sim.t >= f.start_time || return 0
    g = sim.grid
    sw = sim.sw
    G = sim.gw.params.G
    dxmax = max(g.dx[1], g.dx[2], g.dx[3])
    nflag = launch_reduce(+, 0, CPUThreads(), interior_box(g), _sink_candidate_cell, sw.flag,
                          sw.count, sim.U, sim.B, sim.eos, g, G, dxmax, f.r_acc, sw.periodic)
    nflag == 0 && return 0
    U = sim.U
    vol = cellvolume(g)
    formed = 0
    @inbounds for kk in 1:g.n[3], jj in 1:g.n[2], ii in 1:g.n[1]
        sw.flag[ii, jj, kk] || continue
        sw.flag[ii, jj, kk] = false
        sw.count[ii, jj, kk] == 0 || continue         # in the zone of a sink just formed
        i, j, k = ii + g.ng[1], jj + g.ng[2], kk + g.ng[3]
        cs, P, emag = _cell_thermo(U, sim.B, sim.eos, i, j, k)
        rho = U[IRHO, i, j, k]
        # the cell keeps rho_J, but strictly above the density floor, where
        # `enforce_state!` would reset it and make again mass given to the sink
        rho_keep = max(_jeans_density(cs, emag, rho, dxmax, G), sim.floors.rho)
        while !(rho_keep > sim.floors.rho)
            rho_keep = nextfloat(rho_keep)
        end
        rho > rho_keep || continue                    # no mass above both to give
        vx, vy, vz = U[IMX, i, j, k] / rho, U[IMY, i, j, k] / rho, U[IMZ, i, j, k] / rho
        x, y, z = cellcenter(g, i, j, k)
        add_particles!(sim, ps.name; x, y, z, mass=(rho - rho_keep) * vol, vx, vy, vz)
        # The field and its energy stay; the kinetic and internal energy leave with the
        # mass, both in proportion to it at fixed velocity and temperature: E - E_B is
        # scaled, as `_update_gas!` does (subtracting the part that leaves would cancel
        # to zero for a cell that keeps less than 1e-16 of its mass).
        sc = rho_keep / rho
        U[IEGAS, i, j, k] = (U[IEGAS, i, j, k] - emag) * sc + emag
        U[IRHO, i, j, k] = rho_keep
        U[IMX, i, j, k] *= sc
        U[IMY, i, j, k] *= sc
        U[IMZ, i, j, k] *= sc
        for n in 1:sim.nscalars
            U[scalar_index(n), i, j, k] *= sc
        end
        _mark_zone!(sw, g, ii - 1, jj - 1, kk - 1, f.r_acc, f.uniform)
        formed += 1
    end
    return formed
end
