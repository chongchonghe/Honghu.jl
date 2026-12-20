# The grid driver of the cooling: one cell kernel, launched over the interior on the
# simulation's backend (a GPU's too, with the table on the device: `on_backend`).

"""
    CoolStepStats(cells, steps, max_steps, failures, repairs)

What one [`cooling_step!`](@ref) did: the `cells` integrated, the solver's work summed
over them (substeps of [`HeunEulerCooling`](@ref), pieces of [`ExactCooling`](@ref)), the
most work in any one cell, the cells whose integration did not reach the end of the
step, and the cells that arrived with no positive internal energy and were raised to the
temperature floor. Recorded in [`Diagnostics`](@ref) as `cool_cells`, `cool_steps`,
`cool_max` and `cool_failures`; the `repairs` are added to `floors_hydro`, so that
[`nrepaired`](@ref) counts them as it would had `enforce_floors!` made them.
"""
struct CoolStepStats
    cells::Int
    steps::Int
    max_steps::Int
    failures::Int
    repairs::Int
end

# One cell: read it, integrate its internal energy, store the total energy once. Returns
# its work, whether it failed and whether it was repaired, packed in one `UInt32`
# (`_cool_pack`): a device stores that per cell, 4 bytes rather than a tuple's 32, which
# made the reduction 37% of `cooling_step!` at 256^3 on an MI250X. `_cool_unpack` turns it
# into (work, work, failed, repaired), reduced by `_cool_reduce` to (sum, max, failures,
# repairs).
# A cell with eint <= 0 is a state the advance left inadmissible: raising it here would hide
# it from `enforce_floors!`, which runs after, so it is counted as a floor repair. Raising
# the integrated energy to `Efloor` is the floor the user set, not a repair, and is not.
@inline function _cool_cell!(i, j, k, U::AbstractArray{T,4}, f, solver, eos, dt, Tfloor,
                             heat_per_H, bfield) where {T}
    @inbounds begin
        rho = U[IRHO, i, j, k]
        mx, my, mz, E = U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k], U[IEGAS, i, j, k]
    end
    rho > 0 || return _cool_pack(0, false, false)
    eint = E - (mx * mx + my * my + mz * mz) / (2rho) - magnetic_energy(bfield, i, j, k)
    Efloor = eint_from_temperature(eos, rho, Tfloor)
    if eint <= 0
        # nothing to integrate, but the temperature floor still holds
        @inbounds U[IEGAS, i, j, k] = E + (Efloor - eint)
        return _cool_pack(0, false, true)
    end
    heat = heat_per_H * hydrogen_mass_fraction(f) * rho / CGS.m_p
    y, n, ok = integrate_cooling(solver, f, eos, rho, heat, eint, dt, Efloor)
    @inbounds U[IEGAS, i, j, k] = E + (max(y, Efloor) - eint)
    return _cool_pack(n, !ok, false)
end

# The work in the low 30 bits, held at 2^30 - 1 (a billion substeps in one cell, far past
# any `max_steps` a run can afford), the failure and the repair in bits 31 and 30.
const _COOL_NMAX = (1 << 30) - 1
@inline _cool_pack(n, failed::Bool, repaired::Bool) =
    UInt32(min(n, _COOL_NMAX)) | (UInt32(failed) << 31) | (UInt32(repaired) << 30)
@inline function _cool_unpack(x::UInt32)
    n = Int(x & UInt32(_COOL_NMAX))
    return (n, n, Int((x >> 31) & 0x1), Int((x >> 30) & 0x1))
end
@inline _cool_reduce(a, b) = (a[1] + b[1], max(a[2], b[2]), a[3] + b[3], a[4] + b[4])

"""
    cooling_step!(sim, dt) -> CoolStepStats

Apply `sim.cooling` ([`Cooling`](@ref)) to every interior cell over `dt`, and record what
the solver did in `sim.diag`. [`step!`](@ref) calls it for half the step before the
advance and half after it. Throws an `ArgumentError` for a simulation built without
`cooling`.
"""
function cooling_step!(sim, dt)
    c = sim.cooling
    c === nothing && throw(ArgumentError("cooling_step! needs a Simulation built with `cooling`"))
    T = eltype(sim.U)
    box = interior_box(sim.grid)
    nsum, nmax, nfail, nrep = launch_mapreduce(_cool_unpack, _cool_reduce, (0, 0, 0, 0), UInt32,
                                               sim.hw.backend, box, _cool_cell!, sim.U, c.f,
                                               c.solver, sim.eos, T(dt), T(c.temperature_floor),
                                               T(c.heating_rate), sim.B)
    stats = CoolStepStats(prod(length, box), nsum, nmax, nfail, nrep)
    _record!(sim.diag, stats)
    return stats
end
