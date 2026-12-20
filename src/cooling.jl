# Optically thin radiative cooling and heating of the gas: what a cell's gas does.
#
# Three layers, as the chemistry has them (`chemistry.jl`, `chemistry_solvers.jl`,
# `chemistry_step.jl`):
#
#   - an `AbstractCoolingFunction` says what the gas does: its net heating rate per volume
#     at a density and internal energy (this file);
#   - an `AbstractCoolingSolver` integrates that rate over a step in one cell
#     (`cooling_solvers.jl`);
#   - `Cooling` holds one of each with the temperature floor and a uniform heating, and is
#     what `Simulation(cooling = ...)` takes; `cooling_step!` runs it on the grid
#     (`cooling_step.jl`).
#
# A new cooling law is a new `AbstractCoolingFunction` with two methods, and runs with the
# generic solver; a new integrator is a new `AbstractCoolingSolver` with one. Neither
# touches `step!`.

"""
    AbstractCoolingFunction

Supertype of the cooling and heating laws that [`Cooling`](@ref) integrates. A subtype
`F` implements

  - [`net_heating_rate`](@ref)`(f::F, eos, rho, eint)`, the net heating rate per volume
    (erg cm^-3 s^-1; negative where the gas cools) of gas of density `rho` and internal
    energy density `eint`;
  - [`hydrogen_mass_fraction`](@ref)`(f::F)`, which turns a heating rate per H nucleus
    into one per volume.

The rate receives the simulation's `eos`, so a law written in the temperature calls
[`temperature`](@ref)`(eos, rho, eint)`. It is then integrated by
[`HeunEulerCooling`](@ref), which needs nothing more. `test/test_extensions.jl` defines a
law with exactly these two methods and runs a simulation with it.
"""
abstract type AbstractCoolingFunction end

"""
    net_heating_rate(f::AbstractCoolingFunction, eos, rho, eint)

The net heating rate per volume, in erg cm^-3 s^-1, of gas of density `rho` and internal
energy density `eint`: positive where it heats, negative where it cools. It excludes the
uniform heating of [`Cooling`](@ref), which is added to it.
"""
function net_heating_rate end

"""
    hydrogen_mass_fraction(f::AbstractCoolingFunction)

The hydrogen mass fraction `X_H` the cooling law assumes, so that `n_H = X_H rho / m_p`.
"""
function hydrogen_mass_fraction end

"""
    ResampledCooling(table = read_cooling_table())

The net heating rate of a resampled cooling table ([`read_cooling_table`](@ref)), Quokka's
`ResampledCooling`: `rho^2 Lambda(rho, e)`, `Lambda` the table's `cooling_rate`
interpolated bilinearly in the [`fast_lg`](@ref) coordinates of `rho` and
`e = eint / rho`, and clamped at the table's edges. CGS units. Its hydrogen mass fraction
is the table's `cloudy_H_mass_fraction`, and `include_pe` says whether the table's heating
includes photoelectric heating by dust.

Its default solver is [`ExactCooling`](@ref), which integrates this interpolant exactly.
Use [`TabulatedEOS`](@ref) of the same table as the `eos`, so that the temperature the run
reports, and the temperature floor, are the table's.
"""
struct ResampledCooling{T<:AbstractFloat,M<:AbstractMatrix{T},S<:Union{String,Nothing}} <: AbstractCoolingFunction
    grid::FastLogGrid{T}
    rate::M                  # net heating rate / rho^2, (n_rho, n_e); a device array on a GPU
    X_H::T
    include_pe::Bool
    source::S                # the file it came from; `nothing` in a kernel (`_kernel_form`)
end

function ResampledCooling(table::FastLogTable=read_cooling_table())
    X_H = parse(Float64, table.attributes["cloudy_H_mass_fraction"])
    pe = parse(Int, get(table.attributes, "include_pe", "0")) != 0
    return ResampledCooling(table.grid, table["cooling_rate"], X_H, pe, table.source)
end

# Its table where a kernel reads it (`_map_tables`, `tables.jl`), and without its file name,
# a `String` that a device kernel cannot take, as a kernel's argument (`_kernel_form`).
_map_tables(g, f::ResampledCooling) = ResampledCooling(f.grid, g(f.rate), f.X_H, f.include_pe, f.source)
_kernel_form(f::ResampledCooling) = ResampledCooling(f.grid, f.rate, f.X_H, f.include_pe, nothing)

function Base.show(io::IO, f::ResampledCooling)
    print(io, "ResampledCooling(", f.source, ", ", f.grid.n[1], " x ", f.grid.n[2], ", X_H = ",
          round(f.X_H; sigdigits=4), f.include_pe ? ", with photoelectric heating" : "", ")")
end

@inline net_heating_rate(f::ResampledCooling, eos, rho, eint) =
    interpolate(f.grid, f.rate, rho, eint / rho) * (rho * rho)
@inline hydrogen_mass_fraction(f::ResampledCooling) = f.X_H

"""
    PowerLawCooling(; Lambda0, T0 = 1e4, alpha, X_H = 0.7)

Cooling at the rate per volume `n_H^2 Lambda0 (T/T0)^alpha`, with `n_H = X_H rho / m_p`
and `T` the temperature of the simulation's `eos`; zero where `T <= 0`. CGS units
(`Lambda0` in erg cm^3 s^-1).

A model, not a fit to any gas: with [`IdealGas`](@ref) the isochoric cooling has the
closed form `T(t)^(1 - alpha) = T_0^(1 - alpha) - (1 - alpha) t / t_c` (`alpha != 1`),
which the tests and the cooling test page use to check an integrator.
"""
struct PowerLawCooling{T<:AbstractFloat} <: AbstractCoolingFunction
    Lambda0::T
    T0::T
    alpha::T
    X_H::T
end

function PowerLawCooling(; Lambda0::Real, T0::Real=1e4, alpha::Real, X_H::Real=0.7)
    Lambda0 >= 0 || throw(ArgumentError("Lambda0 must be non-negative, got $Lambda0"))
    T0 > 0 || throw(ArgumentError("T0 must be positive, got $T0"))
    0 < X_H <= 1 || throw(ArgumentError("X_H must be in (0, 1], got $X_H"))
    return PowerLawCooling(promote(float(Lambda0), float(T0), float(alpha), float(X_H))...)
end

@inline function net_heating_rate(f::PowerLawCooling, eos, rho, eint)
    nH = f.X_H * rho / CGS.m_p
    T = temperature(eos, rho, eint)
    # no thermal energy, no cooling: and with alpha < 0 the law itself diverges at T = 0
    T > 0 || return zero(eint)
    return -nH * nH * f.Lambda0 * (T / f.T0)^f.alpha
end
@inline hydrogen_mass_fraction(f::PowerLawCooling) = f.X_H

"""
    AbstractCoolingSolver

Supertype of the integrators of a cooling law over a step in one cell. A subtype `S`
implements

    integrate_cooling(solver::S, f, eos, rho, heat, E0, dt, Efloor) -> (E, steps, ok)

which advances `dE/dt = net_heating_rate(f, eos, rho, E) + heat` from `E0` over `dt` at
fixed density, `heat` a constant rate per volume, and returns the final internal energy,
the work done (substeps or segments, for [`Diagnostics`](@ref)) and whether it reached
`dt`. `Efloor`, the energy of the temperature floor, is the scale of the energy and a
level the solver may stop at. A solver that integrates only some laws also implements
`supports_cooling(solver, f)`, which [`Cooling`](@ref) checks.
"""
abstract type AbstractCoolingSolver end

supports_cooling(::AbstractCoolingSolver, ::AbstractCoolingFunction) = true

"""
    Cooling(f::AbstractCoolingFunction; solver = default_cooling_solver(f),
            temperature_floor = 2.7, heating_rate = 0.0)

Optically thin radiative cooling and heating of the gas: pass it as
`Simulation(cooling = ...)`. Each cell's internal energy obeys

    dEint/dt = net_heating_rate(f, eos, rho, Eint) + n_H heating_rate

at fixed density and velocity, with `n_H = X_H rho / m_p`, and `solver` integrates it over
each half step. The total energy changes by the change of the internal energy, so the
kinetic and magnetic energies are untouched. Afterwards the internal energy is raised to
that of `temperature_floor` (K, by the simulation's `eos`) if it falls below.

  - `f`: the cooling law, a [`ResampledCooling`](@ref), a [`PowerLawCooling`](@ref), or
    any [`AbstractCoolingFunction`](@ref).
  - `solver`: an [`AbstractCoolingSolver`](@ref); [`ExactCooling`](@ref) for a
    `ResampledCooling`, [`HeunEulerCooling`](@ref) for any other law.
  - `temperature_floor`: must be positive, since both solvers stop the energy at it where
    the gas would otherwise cool to zero in a finite time. Quokka's default, 2.7 K.
  - `heating_rate`: a uniform heating per H nucleus (erg s^-1), Quokka's
    `const_heating_rate_per_H`, such as photoelectric heating for a table without it.

The step is Strang-split: half a step of cooling before the advance and half after, inside
the gravity kicks and around the user's `strang_sources` (before them on the way out, after
them on the way back). The cooling does not limit the time step; [`Diagnostics`](@ref)
counts the solver's work and its failures (`cool_*`). CGS units.
"""
struct Cooling{F<:AbstractCoolingFunction,S<:AbstractCoolingSolver,T<:AbstractFloat}
    f::F
    solver::S
    temperature_floor::T
    heating_rate::T
end

function Cooling(f::AbstractCoolingFunction; solver::AbstractCoolingSolver=default_cooling_solver(f),
                 temperature_floor::Real=2.7, heating_rate::Real=0.0)
    temperature_floor > 0 ||
        throw(ArgumentError("temperature_floor must be positive, got $temperature_floor"))
    isfinite(heating_rate) || throw(ArgumentError("heating_rate must be finite"))
    supports_cooling(solver, f) ||
        throw(ArgumentError("$(nameof(typeof(solver))) does not integrate a $(nameof(typeof(f)))"))
    return Cooling(f, solver, Float64(temperature_floor), Float64(heating_rate))
end

# Its law with its tables where a kernel reads them (`_map_tables`, `tables.jl`). A cooling
# can run on a device when its law and its solver can be kernel arguments.
_map_tables(g, c::Cooling) = Cooling(_map_tables(g, c.f), c.solver, c.temperature_floor, c.heating_rate)
_kernel_form(c::Cooling) = Cooling(_kernel_form(c.f), c.solver, c.temperature_floor, c.heating_rate)
_device_ready(c::Cooling) = _device_ready(_kernel_form(c.f)) && _device_ready(c.solver)

function Base.show(io::IO, c::Cooling)
    print(io, "Cooling(", c.f, ", ", c.solver, ", T_floor = ", c.temperature_floor, " K")
    iszero(c.heating_rate) || print(io, ", heating = ", c.heating_rate, " erg/s/H")
    print(io, ")")
end
