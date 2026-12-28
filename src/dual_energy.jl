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
# needs no subtraction, and is advected exactly as a mass scalar is: the Riemann mass flux
# times the upwind `S / rho`. It is the last row of `sim.U`, after the mass scalars, and
# the sweeps and the stage update carry it as one more of them (`_nadvected`).
#
# After every Runge-Kutta stage each cell takes its internal energy from one of the two
# (`sync_dual_energy!`): from `E` where `E - E_kin - E_mag > eta max(E)`, the maximum
# over the cell and its face neighbours, and `S` is then reset from it, so that shocks
# heat the entropy; from `S` elsewhere, and `E` is then rewritten. The neighbours are
# Enzo's (Bryan et al. 1995, Comput. Phys. Commun. 89, 149; Bryan et al. 2014, ApJS 211,
# 19, sec. 4.1.1, eq. 45 of arXiv:1307.2265): the error a cell receives through a face
# scales with the energy of the cell across it, so a test of the cell's own energy lets that
# error in as heat ahead of a shock.
#
# Everything that reads the state still reads `E`: only this file reads `S`. A source,
# a floor or a boundary changes `E` and not `S`, and `refresh_entropy!` follows it before
# the entropy is next advected.

"""
    DualEnergy(; eta = 0.01)

The dual energy formalism, passed as `Simulation(dual_energy = DualEnergy())`: keeps the
temperature right in cold, highly supersonic or strongly magnetised gas, where the
internal energy `E - E_kin - E_mag` is lost in the truncation error of `E`. Off by default.

The simulation evolves the modified entropy `S = p / rho^(gamma - 1)` beside the total
energy. After every Runge-Kutta stage a cell whose internal energy is below `eta` times
the largest total energy among itself and its face neighbours takes it from `S`, and its
total energy is rewritten to match; every other cell keeps its total energy, and `S` is
reset from it.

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

"""
    refresh_entropy!(U, eos, dual, box, bfield, backend)

Reset the entropy row of `U` from the total energy over the cells `box`, wherever the two
give internal energies that differ by more than the round-off of `E`: after sources, floors
and ghost fills, which change `E` alone. A cell where they agree keeps its entropy, which
holds more digits than `E` can when the gas is cold.
"""
function refresh_entropy!(U::AbstractArray{T,4}, eos::AbstractEOS, ::DualEnergy, box, bfield,
                          backend::AbstractBackend) where {T}
    launch!(backend, box, _refresh_entropy_cell!, U, eos, bfield, size(U, 1),
            T(adiabatic_index(eos)) - 1, _ENTROPY_ULPS * eps(T))
    return nothing
end

@inline function _refresh_entropy_cell!(i, j, k, U::AbstractArray{T,4}, eos, bfield, is::Int,
                                        gm1::T, tol::T) where {T}
    @inbounds begin
        rho, E, S = U[IRHO, i, j, k], U[IEGAS, i, j, k], U[is, i, j, k]
        if !(rho > 0)                           # for the floors, which reset `E` and count it
            U[is, i, j, k] = zero(T)
            return nothing
        end
        eint = E - _bulk_energy(U, bfield, rho, i, j, k)
        w = rho^gm1
        # false for a NaN of a ghost cell never filled, too
        same = (S > 0) & (abs(eint - internal_energy(eos, rho, S * w)) <= tol * E)
        U[is, i, j, k] = ifelse(same, S, ifelse(eint > 0, pressure(eos, rho, eint) / w, zero(T)))
    end
    return nothing
end

# The kinetic and the magnetic energy of a cell: what `E` holds besides the internal energy.
@inline function _bulk_energy(U, bfield, rho, i, j, k)
    @inbounds mx, my, mz = U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k]
    return (mx * mx + my * my + mz * mz) / (2rho) + magnetic_energy(bfield, i, j, k)
end

"""
    sync_dual_energy!(U, U0, scratch, eos, dual, grid, bfield, backend) -> Int

Choose the internal energy of every interior cell after a Runge-Kutta stage
([`DualEnergy`](@ref)), and return how many took it from the entropy. The ghost cells of
`U` must be current. `U0` is the state at the start of the step: where a stage took more
entropy out of a cell than it held, as it can beside a shock, the cell gets its entropy per
unit mass of `U0` back. `scratch` is an array of the size of `U`, overwritten: the maxima are
taken over the whole grid before any energy is rewritten, so that the answer does not depend
on the order of the cells.
"""
function sync_dual_energy!(U::AbstractArray{T,4}, U0::AbstractArray{T,4},
                           scratch::AbstractArray{T,4}, eos::AbstractEOS, dual::DualEnergy,
                           g::CartesianGrid{T}, bfield, backend::AbstractBackend) where {T}
    box = interior_box(g)
    # one number per cell, contiguous in the scratch: as a row of a state array it would
    # cost the memory bandwidth of all the rows, twice
    nx, ny, nz = g.dims
    scale = reshape(scratch, nx, ny, nz * size(scratch, 1))
    launch!(backend, box, _energy_scale_cell!, scale, U, g.active)
    return launch_reduce(+, 0, backend, box, _sync_dual_energy_cell!, U, U0, scale, eos, bfield,
                         size(U, 1), T(adiabatic_index(eos)) - 1, T(dual.eta))
end

@inline function _energy_scale_cell!(i, j, k, scale, U, act::NTuple{3,Bool})
    @inbounds begin
        s = U[IEGAS, i, j, k]
        act[1] && (s = max(s, U[IEGAS, i - 1, j, k], U[IEGAS, i + 1, j, k]))
        act[2] && (s = max(s, U[IEGAS, i, j - 1, k], U[IEGAS, i, j + 1, k]))
        act[3] && (s = max(s, U[IEGAS, i, j, k - 1], U[IEGAS, i, j, k + 1]))
        scale[i, j, k] = s
    end
    return nothing
end

# A cell without a usable density, energy or entropy is left to the floors, which count it.
@inline function _sync_dual_energy_cell!(i, j, k, U::AbstractArray{T,4}, U0, scale, eos, bfield,
                                         is::Int, gm1::T, eta::T) where {T}
    @inbounds begin
        rho, E, S = U[IRHO, i, j, k], U[IEGAS, i, j, k], U[is, i, j, k]
        rho > 0 && isfinite(E) || return 0
        bulk = _bulk_energy(U, bfield, rho, i, j, k)
        eint = E - bulk
        if eint > eta * scale[i, j, k]
            U[is, i, j, k] = pressure(eos, rho, eint) / rho^gm1
            return 0
        end
        if !(S > 0)
            S = rho * (U0[is, i, j, k] / U0[IRHO, i, j, k])
            S > 0 || return 0
            U[is, i, j, k] = S
        end
        U[IEGAS, i, j, k] = bulk + internal_energy(eos, rho, S * rho^gm1)
    end
    return 1
end

# --- boundaries held at a state ---------------------------------------------------------
#
# The user's `Fixed` and `FunctionBC` states have the documented rows, without the entropy.
# A zero is appended for it, which `refresh_entropy!` replaces.

_with_entropy_row(bc::BoundaryCondition) = bc
_with_entropy_row(bc::Fixed{N,T}) where {N,T} = Fixed((Tuple(bc.state)..., zero(T)))
_with_entropy_row(bc::FunctionBC) = FunctionBC(_EntropyRow(bc.f))
_with_entropy_row(b::Boundaries) = Boundaries(map(_with_entropy_row, b.x), map(_with_entropy_row, b.y),
                                              map(_with_entropy_row, b.z))

struct _EntropyRow{F}
    f::F
end
@inline function (w::_EntropyRow)(x, y, z, t)
    s = w.f(x, y, z, t)
    return (_state_tuple(s)..., zero(s[1]))
end
@inline _state_tuple(s::Tuple) = s
@inline _state_tuple(s::SVec{N}) where {N} = ntuple(n -> s[n], Val(N))
_map_tables(g, w::_EntropyRow) = _EntropyRow(_map_tables(g, w.f))
_kernel_form(w::_EntropyRow) = _EntropyRow(_kernel_form(w.f))
