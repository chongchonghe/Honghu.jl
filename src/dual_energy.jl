# The dual energy formalism: a modified entropy evolved beside the total energy, for gas
# whose internal energy is lost in the truncation error of the total energy.
#
# `E - E_kin - E_mag` is a small difference of large numbers in cold supersonic or strongly
# magnetised gas. The scheme's truncation error in `E` is then heat, or a negative
# pressure. The modified entropy density (Ryu et al. 1993, ApJ 414, 1; Springel 2010,
# MNRAS 401, 791)
#
#     S = p / rho^(gamma - 1),     dS/dt + div(S u) = 0   away from shocks,
#
# needs no subtraction. What is stored and reconstructed is the entropy per unit mass,
# `K = S / rho = p / rho^gamma`, uniform wherever the gas has one entropy; its flux is the
# Riemann mass flux times the upwind `K`, so uniform `K` stays uniform to round-off.
#
# In every Runge-Kutta stage each cell takes its internal energy from one of the two
# (`_choose_energy`): from `E` where `E - E_kin - E_mag > eta max(E)`, the maximum over the
# cell and its face neighbours at the start of the stage, and `K` is then reset from it, so
# that shocks heat the entropy; from `K` elsewhere, and `E` is then rewritten. The neighbours
# are Enzo's (Bryan et al. 1995, Comput. Phys. Commun. 89, 149; Bryan et al. 2014, ApJS 211,
# 19, sec. 4.1.1, eq. 45 of arXiv:1307.2265): the error a cell receives through a face
# scales with the energy of the cell across it, so a test of the cell's own energy lets that
# error in as heat ahead of a shock. The energies are those of the start of the stage because
# the fluxes were taken from them, and because one kernel can then update the gas and the
# entropy and choose.
#
# Everything that reads the state still reads `E`: only this file reads `K`. A source,
# a floor or a boundary changes `E` and not `K`, and `refresh_entropy!` follows it before
# the entropy is next advected.

"""
    DualEnergy(; eta = 0.01)

The dual energy formalism, passed as `Simulation(dual_energy = DualEnergy())`: keeps the
temperature right in cold, highly supersonic or strongly magnetised gas, where the
internal energy `E - E_kin - E_mag` is lost in the truncation error of `E`. Off by default.

The simulation evolves the modified entropy `S = p / rho^(gamma - 1)` beside the total
energy, in an array of its own: `sim.U` has the rows it has without. In every Runge-Kutta
stage a cell whose internal energy is below `eta` times the largest total energy that itself
and its face neighbours had at the start of the stage takes it from `S`, and its total energy
is rewritten to match; every other cell keeps its total energy, and `S` is reset from it.

The price is exact conservation of energy: the rewritten cells gain or lose the truncation
error they would have held as heat, and a shock in gas that stays below the threshold does
not heat it. A larger `eta` keeps more of the error out and loses more of both: the
default is right from about Mach 300 up, and leaves some cells wrong at Mach 30 to 100. The
change is visible in [`conserved_totals`](@ref), and `sim.diag.dual_energy_cells` counts the
cell updates that took the entropy. Among them are cells beside a shock whose own entropy a
stage used up, and which got that of the start of the step back.

Mass, momentum and magnetic flux are conserved as before. `eta = 0` takes the entropy only
where the internal energy is not positive.

A cell that takes the entropy does not see sources that change its internal energy by
less than eight units of round-off of its total energy in a step. At Mach `M` that is about
`1e-15 M^2` of the internal energy in `Float64` and `5e-7 M^2` in `Float32`: use `Float64`
for slow cooling or heating of cold gas.
"""
struct DualEnergy{T<:AbstractFloat}
    eta::T
    function DualEnergy{T}(eta) where {T<:AbstractFloat}
        0 <= eta < 1 || throw(ArgumentError("DualEnergy needs 0 <= eta < 1, got $eta"))
        return new{T}(eta)
    end
end
DualEnergy(; eta::Real=0.01) = DualEnergy{typeof(float(eta))}(eta)

# How many units of round-off of `E` the internal energies of `E` and `S` may differ by and
# still be the same number: a kick, which leaves the internal energy alone, adds the change
# of kinetic energy to `E` in a few rounded operations.
const _ENTROPY_ULPS = 8

# Raised to `gamma - 1` twice a stage in every cell: `exp` of a `log` costs a device half of
# what `^` does, and its error, a few units of round-off, is far below the scheme's.
# `rho^gamma` itself is never formed: in single precision it underflows at the densities of
# interstellar gas in CGS units, where `K`, `rho` and `rho^(gamma - 1)` do not.
@inline _rho_gm1(rho, gm1) = exp(gm1 * log(rho))
@inline _entropy(rho, p, w) = p / rho / w           # `w` from `_rho_gm1`
@inline _entropy_pressure(rho, K, w) = K * w * rho

# The arrays of the formalism (`sim.hw.dual`). `K[1, ...]` is the state, `K = p / rho^gamma`,
# in an array of its own: as a sixth row of the gas state it would cost every pass over the
# state, its primitives and its fluxes a fifth more memory traffic, which is what limits a
# step on a GPU. `K[2, ...]` is the total energy the entropy was last matched to, where a
# stage reads its neighbours' while it writes the new ones. `K1` and `K2` are the same pair
# after the odd and the even stages of a step but the last, which returns to `K`: a stage reads
# one and writes another, so nothing is copied. `rhoK` is the stage of `rho K`, for the
# sweeps that take one direction at a time.
struct DualWorkspace{A,B<:Boundaries}
    K::A
    K1::A
    K2::A
    rhoK::A
    boundaries::B
end
function DualWorkspace(g::CartesianGrid{T}, b::Boundaries, nstages::Integer) where {T}
    K2 = nstages > 2 ? allocate(g, 2) : Array{T,4}(undef, 0, 0, 0, 0)
    return DualWorkspace(allocate(g, 2), allocate(g, 2), K2, allocate(g, 1), _entropy_boundaries(b))
end
_dual_to(backend, dw::DualWorkspace) =
    DualWorkspace(map(A -> to_backend(backend, A), (dw.K, dw.K1, dw.K2, dw.rhoK))..., dw.boundaries)
_dual_to(backend, ::Nothing) = nothing

# What stage `s` of a step reads and writes. A method of one stage writes `K1` too, since a
# cell's flux reads its neighbours; `advance_hydro!` copies it back.
_entropy_source(dw::DualWorkspace, s::Int) = s == 1 ? dw.K : iseven(s) ? dw.K1 : dw.K2
_entropy_target(dw::DualWorkspace, s::Int, last::Bool) =
    last && s > 1 ? dw.K : isodd(s) ? dw.K1 : dw.K2

# The ghosts of `K` copy the interior where those of the gas do. Behind a face held at a
# state they are zero, which `_snapshot_cell!` replaces by the entropy of that state.
_entropy_bc(bc::Union{Periodic,Outflow,Reflecting}) = bc
_entropy_bc(::BoundaryCondition) = Fixed((0.0, 0.0))
_entropy_boundaries(b::Boundaries) =
    Boundaries(map(_entropy_bc, b.x), map(_entropy_bc, b.y), map(_entropy_bc, b.z))

# `K` is reconstructed as the gas is, by one of the methods that have a cell kernel. It is
# about 1e26 in interstellar gas in CGS units, whose square is no Float32: of the limiters
# only van Leer's uses the size of the product of two differences, not just its sign.
_entropy_recon(r::AbstractReconstruction) = has_tiled_method(r) ? r : PLM()
_entropy_recon(::PLM{VanLeer}) = PLM(_WideVanLeer())
struct _WideVanLeer <: AbstractLimiter end
@inline function limit(::_WideVanLeer, dL::T, dR::T) where {T}
    same = ((dL > 0) & (dR > 0)) | ((dL < 0) & (dR < 0))
    return same ? 2 * dL * (dR / (dL + dR)) : zero(T)
end

# --- from an internal energy ----------------------------------------------------------------

# The threshold of Quokka's `SyncDualEnergy`.
const _QUOKKA_ETA = 1e-3

"""
    set_entropy!(sim, eint)

Set the entropy of a [`DualEnergy`](@ref) from the internal energy density `eint` of the interior
cells, as another code evolved it beside the total energy. As in Quokka, `eint` counts where
`E - E_kin` is at most 1e-3 of `E`, and `E` is then rewritten to match. In every other cell, and
in all of them for `eint = nothing`, the next step takes the entropy from `E`. For a gas
without a magnetic field; nothing without a `DualEnergy`.
"""
function set_entropy!(sim, eint)
    dw = sim.hw.dual
    dw === nothing && return nothing
    # no entropy: `refresh_entropy!` sets it, whatever the simulation held before
    fill!(dw.K, 0)
    eint === nothing && return nothing
    K, U = _host_array(dw.K), _host_array(sim.U)
    launch!(CPUThreads(), interior_box(sim.grid), _set_entropy_cell!, K, U, eint, sim.eos,
            eltype(U)(adiabatic_index(sim.eos)) - 1, sim.grid.lo)
    K === dw.K || copyto!(dw.K, K)
    U === sim.U || copyto!(sim.U, U)
    return nothing
end

@inline function _set_entropy_cell!(i, j, k, K, U::AbstractArray{T,4}, eint, eos, gm1::T,
                                    lo::NTuple{3,Int}) where {T}
    @inbounds begin
        rho, E, e = U[IRHO, i, j, k], U[IEGAS, i, j, k], eint[i-lo[1]+1, j-lo[2]+1, k-lo[3]+1]
        # by the velocities, as in `_choose_energy`
        vx, vy, vz = U[IMX, i, j, k] / rho, U[IMY, i, j, k] / rho, U[IMZ, i, j, k] / rho
        ekin = rho * (vx * vx + vy * vy + vz * vz) / 2
        if (rho > 0) & (e > 0) & !(E - ekin > T(_QUOKKA_ETA) * E)
            K[1, i, j, k] = _entropy(rho, pressure(eos, rho, e), _rho_gm1(rho, gm1))
            U[IEGAS, i, j, k] = ekin + e
        end
    end
    return nothing
end

# --- before the sweeps ------------------------------------------------------------------

"""
    refresh_entropy!(S, prim, U, eos, grid, compare, backend)

Bring the entropy `S[1, ...]` up to date with the total energy. With `compare` a cell whose
two internal energies differ by more than the round-off of `E` takes the entropy of `E`:
after sources, floors or a user changed `E` alone. A cell where they agree keeps its entropy,
which holds more digits than `E` can when the gas is cold. Without `compare` only the ghost
cells are visited: they take the energy the boundary gave them, and an entropy where they
have none.
"""
function refresh_entropy!(S, prim, U::AbstractArray{T,4}, eos, g::CartesianGrid{T}, compare::Bool,
                          backend) where {T}
    launch!(backend, (1:g.dims[1], 1:g.dims[2], 1:g.dims[3]), _refresh_entropy_cell!, S, prim, U,
            eos, T(adiabatic_index(eos)) - 1, compare, g.lo, g.hi)
    return nothing
end

@inline function _refresh_entropy_cell!(i, j, k, S, prim, U::AbstractArray{T,4}, eos, gm1::T,
                                        compare::Bool, lo::NTuple{3,Int}, hi::NTuple{3,Int}) where {T}
    interior = (lo[1] <= i <= hi[1]) & (lo[2] <= j <= hi[2]) & (lo[3] <= k <= hi[3])
    interior & !compare && return nothing
    @inbounds begin
        s, E = S[1, i, j, k], U[IEGAS, i, j, k]
        if compare | !(s > 0)
            rho, p = prim[IRHO, i, j, k], prim[IPRE, i, j, k]
            w = _rho_gm1(rho, gm1)
            # false for a NaN of a ghost cell never filled, too
            same = (s > 0) & (abs(internal_energy(eos, rho, p) - internal_energy(eos, rho, _entropy_pressure(rho, s, w))) <=
                              _ENTROPY_ULPS * eps(T) * E)
            same || (S[1, i, j, k] = _entropy(rho, p, w))
        end
        S[2, i, j, k] == E || (S[2, i, j, k] = E)
    end
    return nothing
end

# The floors, the conversion and the refresh in one pass, for a device.
function _floor_cons2prim_entropy!(S, prim, U::AbstractArray{T,4}, eos, g::CartesianGrid{T},
                                   floors::Floors{T}, bfield, backend, nscalars::Integer,
                                   renormalise::Bool, compare::Bool) where {T}
    eint_min = internal_energy(eos, floors.rho, floors.pressure)
    c = launch_mapreduce(_floor_counts, +, Int64(0), UInt8, backend, (1:g.dims[1], 1:g.dims[2], 1:g.dims[3]),
                         _floor_prim_entropy_cell!, S, prim, U, eos, floors, eint_min, bfield,
                         Val(Int(nscalars)), Val(renormalise), T(adiabatic_index(eos)) - 1, compare, g.lo, g.hi)
    return Int(c & ((Int64(1) << 32) - 1)), Int(c >> 32)
end

@inline function _floor_prim_entropy_cell!(i, j, k, S, prim, U, eos, floors, eint_min, bfield,
                                           ns::Val, r::Val, gm1, compare::Bool, lo, hi)
    c = _floor_prim_cell!(i, j, k, prim, U, eos, floors, eint_min, bfield, ns, r)
    _refresh_entropy_cell!(i, j, k, S, prim, U, eos, gm1, compare | (c & 0x03 != 0), lo, hi)
    return c
end

# --- the flux of the entropy --------------------------------------------------------------

# `-div(rho K u)` of the cell along `D`: the Riemann mass fluxes `F` of its two faces times
# the reconstructed `K` of the upwind cell. Both cells of a face compute the same product.
@inline function _entropy_div(i, j, k, F, snap, recon, ::Val{D}, invdx) where {D}
    e1, e2, e3 = _shift(Val(D))
    @inbounds Fm, Fp = F[IRHO, i, j, k], F[IRHO, i + e1, j + e2, k + e3]
    lo, hi = _edges(recon, snap, Val(D), 1, i, j, k)
    Km = Fm >= 0 ? last(_edges(recon, snap, Val(D), 1, i - e1, j - e2, k - e3)) : lo
    Kp = Fp >= 0 ? hi : first(_edges(recon, snap, Val(D), 1, i + e1, j + e2, k + e3))
    return -invdx * (Fp * Kp - Fm * Km)
end

# The stage of `rho K` in the sweeps that take one direction at a time: the first writes
# `a rho0 K0 + b rho K` and its own divergence to `rhoK`, before the last overwrites the gas of
# the start of the step, and the others add theirs. `ent` is a tuple of what that takes, or
# `nothing`.
_entropy_sweep!(backend, box, F, ::Nothing, d::Val, invdx, ow::Val) = nothing
function _entropy_sweep!(backend, box, F, ent::Tuple, d::Val, invdx, ow::Val)
    rhoK, S, S0, prim, U0, recon, (a, b, c) = ent
    launch!(backend, box, _entropy_sweep_cell!, rhoK, F, S, S0, prim, U0, recon, a, b, c, d, invdx, ow)
    return nothing
end
@inline function _entropy_sweep_cell!(i, j, k, rhoK, F, S, S0, prim, U0, recon, a, b, c, d::Val,
                                      invdx, ow::Val)
    x = c * _entropy_div(i, j, k, F, S, recon, d, invdx)
    _entropy_stage_cell!(i, j, k, rhoK, S, S0, prim, U0, a, b, x, ow)
    return nothing
end
@inline function _entropy_stage_cell!(i, j, k, rhoK, S, S0, prim, U0, a, b, x, ::Val{OW}) where {OW}
    @inbounds rhoK[1, i, j, k] = x + (OW ? a * (U0[IRHO, i, j, k] * S0[1, i, j, k]) +
                                            b * (prim[IRHO, i, j, k] * S[1, i, j, k]) : rhoK[1, i, j, k])
    return nothing
end

# --- the choice ----------------------------------------------------------------------------

# The largest total energy among the cell and its face neighbours at the start of the stage:
# the energies whose fluxes the stage has just taken.
@inline function _energy_scale(i, j, k, snap, ::Val{A1}, ::Val{A2}, ::Val{A3}) where {A1,A2,A3}
    @inbounds begin
        s = snap[2, i, j, k]
        A1 && (s = max(s, snap[2, i - 1, j, k], snap[2, i + 1, j, k]))
        A2 && (s = max(s, snap[2, i, j - 1, k], snap[2, i, j + 1, k]))
        A3 && (s = max(s, snap[2, i, j, k - 1], snap[2, i, j, k + 1]))
    end
    return s
end

# The entropy and the total energy of a cell after a stage, and whether the internal energy
# came from the entropy. `rhoK` is the stage's `rho K`, `K0` the entropy at the start of the
# step: where a stage took more entropy out of a cell than it held, as it can beside a
# shock, the cell gets that back. A cell without a usable density or energy is left to the
# floors, which count it.
@inline function _choose_energy(rho::T, mx, my, mz, E, emag, rhoK, K0, scale, eos, gm1::T,
                                eta::T) where {T}
    (rho > 0) & isfinite(E) || return zero(T), E, false
    # by the velocities: the square of a momentum of thin gas in CGS units is no Float32
    vx, vy, vz = mx / rho, my / rho, mz / rho
    bulk = rho * (vx * vx + vy * vy + vz * vz) / 2 + emag
    eint = E - bulk
    w = _rho_gm1(rho, gm1)
    eint > eta * scale && return _entropy(rho, pressure(eos, rho, eint), w), E, false
    K = rhoK > 0 ? rhoK / rho : K0
    K > 0 || return zero(T), E, false
    return K, bulk + internal_energy(eos, rho, _entropy_pressure(rho, K, w)), true
end

"""
    choose_energy!(S1, S, dw, U, eos, dual, grid, bfield, backend) -> Int

Finish a Runge-Kutta stage of the entropy and choose the internal energy of every interior
cell ([`DualEnergy`](@ref)); return how many took it from the entropy. `U` holds the stage of
the gas and `dw.rhoK` that of `rho K`; `S` is the entropy before the stage and `S1` after it.
"""
function choose_energy!(S1, S, dw::DualWorkspace, U::AbstractArray{T,4}, eos, dual::DualEnergy,
                        g::CartesianGrid{T}, bfield, backend) where {T}
    return launch_reduce(+, 0, backend, interior_box(g), _choose_energy_cell!, S1, S, dw.K, dw.rhoK, U,
                         eos, bfield, T(adiabatic_index(eos)) - 1, T(dual.eta), map(Val, g.active)...)
end

@inline function _choose_energy_cell!(i, j, k, S1, S, S0, rhoK, U, eos, bfield, gm1, eta, a1::Val,
                                      a2::Val, a3::Val)
    @inbounds begin
        s, E, took = _choose_energy(U[IRHO, i, j, k], U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k],
                                    U[IEGAS, i, j, k], magnetic_energy(bfield, i, j, k), rhoK[1, i, j, k],
                                    S0[1, i, j, k], _energy_scale(i, j, k, S, a1, a2, a3), eos, gm1, eta)
        S1[1, i, j, k] = s
        S1[2, i, j, k] = E
        took && (U[IEGAS, i, j, k] = E)
    end
    return Int(took)
end

# The last kernel of the right-hand side of MHD, and of any on a device (`_divergence3_cell!`), with the entropy's
# flux, its stage and the choice in it: no pass of its own.
function _launch_dual_update!(backend, g::CartesianGrid{T}, fluxes, invdx, nv::Val, update, rhoA,
                              S1, S, S0, recon, eos, dual::DualEnergy, bfield) where {T}
    return launch_mapreduce(Int, +, 0, UInt8, backend, interior_box(g), _dual_update_cell!, fluxes...,
                            invdx, map(Val, g.active)..., nv, update, rhoA, S1, S, S0,
                            _entropy_recon(recon), eos, bfield, T(adiabatic_index(eos)) - 1, T(dual.eta))
end

@inline function _dual_update_cell!(i, j, k, f1, f2, f3, invdx, a1::Val, a2::Val, a3::Val, nv::Val,
                                    update, rhoA, S1, S, S0, recon, eos, bfield, gm1, eta)
    d = _div_along(a1, nothing, f1, (1, 0, 0), invdx[1], nv, i, j, k)
    d = _div_along(a2, d, f2, (0, 1, 0), invdx[2], nv, i, j, k)
    d = _div_along(a3, d, f3, (0, 0, 1), invdx[3], nv, i, j, k)
    x = _entropy_div_along(a1, zero(gm1), i, j, k, f1, S, recon, Val(1), invdx[1])
    x = _entropy_div_along(a2, x, i, j, k, f2, S, recon, Val(2), invdx[2])
    x = _entropy_div_along(a3, x, i, j, k, f3, S, recon, Val(3), invdx[3])
    a, U0, b, U, c = update
    @inbounds begin
        K0 = S0[1, i, j, k]
        rhoK = a * (U0[IRHO, i, j, k] * K0) + b * (U[IRHO, i, j, k] * S[1, i, j, k]) + c * x
        u = _stage_state(d, update, nv, i, j, k, rhoA)
        s, E, took = _choose_energy(u[IRHO], u[IMX], u[IMY], u[IMZ], u[IEGAS],
                                    magnetic_energy(bfield, i, j, k), rhoK, K0,
                                    _energy_scale(i, j, k, S, a1, a2, a3), eos, gm1, eta)
        S1[1, i, j, k] = s
        S1[2, i, j, k] = E
    end
    _store_rows!(_stage_target(update), Base.setindex(u, E, IEGAS), i, j, k)
    return UInt8(took)
end
@inline _entropy_div_along(::Val{false}, x, args...) = x
@inline _entropy_div_along(::Val{true}, x, i, j, k, F, snap, recon, d::Val, invdx) =
    x + _entropy_div(i, j, k, F, snap, recon, d, invdx)
