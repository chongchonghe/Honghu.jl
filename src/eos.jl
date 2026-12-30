# Equation of state.
#
# All energies here are *volumetric* (erg cm^-3), matching the conserved
# variables, except `cv` which is specific (erg g^-1 K^-1).

"""
    AbstractEOS

Supertype for equations of state.

A concrete subtype `E` must implement

  - [`pressure`](@ref)`(eos, rho, eint)`
  - [`internal_energy`](@ref)`(eos, rho, p)`
  - [`soundspeed`](@ref)`(eos, rho, p)`
  - [`adiabatic_index`](@ref)`(eos)`
  - [`temperature`](@ref)`(eos, rho, eint)`
  - [`eint_from_temperature`](@ref)`(eos, rho, T)`
  - [`heat_capacity`](@ref)`(eos, rho, T)`

Only the first four are needed for pure hydrodynamics; the rest are used by the
radiation-matter coupling, and [`temperature`](@ref) and
[`eint_from_temperature`](@ref) also by the cooling ([`Cooling`](@ref)). An EOS whose
heat capacity depends on the temperature also returns `false` from
[`has_constant_heat_capacity`](@ref), so that a run with radiation refuses it. For a run
with `T = Float32` the methods must return the type of `rho`, whatever the type of the
EOS's own parameters (`oftype(rho, ...)`). `test/test_extensions.jl` pins this list: it defines
an EOS implementing exactly these methods and runs a simulation with it.

!!! warning "The built-in HLLC solver assumes a gamma-law gas"
    [`HLLC`](@ref) uses `adiabatic_index(eos)` as a scalar in the Roe-averaged
    sound speed and in Rider's wave-speed correction, so it is *structurally* a
    gamma-law solver. Defining `adiabatic_index` on a genuinely non-ideal EOS
    silences the `MethodError` and then silently uses an effective constant
    gamma, which is worse than failing. Such an EOS needs its own
    [`AbstractRiemannSolver`](@ref); [`LLF`](@ref) is a good starting point,
    since it needs only the sound speed.
"""
abstract type AbstractEOS end

"""
    IdealGas(; gamma = 5/3, cv = 1.0)

Ideal gas with constant adiabatic index `gamma` and constant specific heat at
constant volume `cv` (per unit mass).

`gamma` and `cv` are independent inputs so that the code stays unit-agnostic:
in code units the usual choice is `cv = 1`, while in CGS you want
`cv = `[`cv_from_mu`](@ref)`(mu, gamma)`.

`cv` only enters through the gas temperature, i.e. only when radiation is
enabled; pure hydrodynamics is unaffected by it.
"""
struct IdealGas{T<:AbstractFloat} <: AbstractEOS
    gamma::T
    cv::T
end

IdealGas(; gamma=5 / 3, cv=1.0) = IdealGas(promote(float(gamma), float(cv))...)

# The equation of state with its numbers in the precision `T`: a Float64 `gamma` in a kernel
# of Float32 states promotes every Riemann solve to Float64, at 1/64 of the speed on many GPUs.
# An equation of state that does not define it is used as it is.
_eos_in(::Type, eos::AbstractEOS) = eos
_eos_in(::Type{T}, eos::IdealGas) where {T} = IdealGas{T}(T(eos.gamma), T(eos.cv))

# The equation of state of the sweeps, which compute in `K` (`Simulation(flux_precision = K)`)
# on a state in `T`: `eos` itself where the two are the same.
_sweep_eos(::Type{T}, ::Type{T}, eos::AbstractEOS) where {T} = eos
_sweep_eos(::Type{K}, ::Type, eos::AbstractEOS) where {K} = _eos_in(K, eos)

"""
    cv_from_mu(mu, gamma; k_B = CGS.k_B, m_u = CGS.m_u)

Specific heat at constant volume of an ideal gas of mean molecular weight `mu`,
`cv = k_B / (mu m_u (gamma - 1))`. Defaults give CGS units (erg g⁻¹ K⁻¹).
"""
cv_from_mu(mu, gamma; k_B=CGS.k_B, m_u=CGS.m_u) = k_B / (mu * m_u * (gamma - 1))

"""
    pressure(eos, rho, eint)

Thermal pressure from mass density `rho` and internal energy *density* `eint`.
"""
@inline pressure(eos::IdealGas, rho, eint) = (eos.gamma - 1) * eint

"""
    internal_energy(eos, rho, p)

Internal energy *density* from mass density and pressure.
"""
@inline internal_energy(eos::IdealGas, rho, p) = _div(p, eos.gamma - 1)

# The internal energy at the pressure floor in gas of density `rho`; `eint_min` is that at the
# density floor, which for a gamma law is the same number and saves a division per cell.
@inline _floor_eint(eos::AbstractEOS, rho, pfloor, eint_min) = internal_energy(eos, rho, pfloor)
@inline _floor_eint(::IdealGas, rho, pfloor, eint_min) = eint_min

"""
    soundspeed(eos, rho, p)

Adiabatic sound speed.
"""
@inline soundspeed(eos::IdealGas, rho, p) = _sqrt(_div(eos.gamma * p, rho))

"""
    temperature(eos, rho, eint)

Gas temperature from mass density and internal energy density.
"""
@inline temperature(eos::IdealGas, rho, eint) = eint / (rho * eos.cv)

"""
    eint_from_temperature(eos, rho, T)

Internal energy density from mass density and temperature.
"""
@inline eint_from_temperature(eos::IdealGas, rho, T) = rho * eos.cv * T

"""
    heat_capacity(eos, rho, T)

Volumetric heat capacity `∂(eint)/∂T` at fixed density.
"""
@inline heat_capacity(eos::IdealGas, rho, T) = rho * eos.cv

"""
    adiabatic_index(eos)

Adiabatic index `gamma`.
"""
@inline adiabatic_index(eos::IdealGas) = eos.gamma

"""
    has_constant_heat_capacity(eos) -> Bool

Whether the volumetric heat capacity per unit density, `heat_capacity(eos, rho, T) / rho`,
is independent of the temperature. The matter-radiation coupling solvers take
`T = E_int / (rho c_v)` with one `c_v` per cell and solve, so `Simulation` refuses
radiation with an EOS for which this is `false`. The default is `true`; an EOS whose heat
capacity varies with `T` must return `false`.
"""
has_constant_heat_capacity(::AbstractEOS) = true

"""
    TabulatedEOS(table = read_cooling_table(); gamma = 5/3)

A gamma-law gas whose temperature comes from a table in density and specific internal
energy, such as the cooling table ([`read_cooling_table`](@ref)), Quokka's `EOSTabulated`.
The pressure, the sound speed and the internal energy are those of [`IdealGas`](@ref)
with `gamma`; only [`temperature`](@ref) and its inverse are the table's. A cooling table's
temperature carries the mean molecular weight of the gas as it ionizes, which a constant
`cv` cannot. CGS units.

The temperature is interpolated in the [`fast_lg`](@ref) coordinate, of `fast_lg(T)`,
and is clamped at the table's edges. [`eint_from_temperature`](@ref) inverts that
interpolant exactly: along the energy it is linear in each table cell, so the inverse is
one search over the nodes and one division, not an iteration. A temperature below
(above) the table's range at that density returns the table's lowest (highest) energy.
[`heat_capacity`](@ref) is `rho / (dT/de)` by a centred difference over half a table
cell, because `T(e)` has kinks at the nodes; it is not constant
([`has_constant_heat_capacity`](@ref)), so a simulation with radiation refuses this EOS.
"""
struct TabulatedEOS{T<:AbstractFloat,M<:AbstractMatrix{T}} <: AbstractEOS
    grid::FastLogGrid{T}
    lgT::M                   # fast_lg of the temperature, (n_rho, n_e); a device array on a GPU
    gamma::T
    elo::T                   # the energy axis, physical (erg g^-1)
    ehi::T
end

function TabulatedEOS(table::FastLogTable=read_cooling_table(); gamma::Real=5 / 3)
    gamma > 1 || throw(ArgumentError("TabulatedEOS needs gamma > 1, got $gamma"))
    return TabulatedEOS(table.grid, _inverse_fast_pow2.(table["temperature"]), Float64(gamma),
                        table.lo[2], table.hi[2])
end

# Its table where a kernel reads it (`_map_tables`, `tables.jl`).
_map_tables(f, eos::TabulatedEOS) = TabulatedEOS(eos.grid, f(eos.lgT), eos.gamma, eos.elo, eos.ehi)

@inline pressure(eos::TabulatedEOS, rho, eint) = (eos.gamma - 1) * eint
@inline internal_energy(eos::TabulatedEOS, rho, p) = p / (eos.gamma - 1)
@inline soundspeed(eos::TabulatedEOS, rho, p) = _sqrt(eos.gamma * p / rho)
@inline adiabatic_index(eos::TabulatedEOS) = eos.gamma
@inline temperature(eos::TabulatedEOS, rho, eint) =
    fast_pow2(interpolate(eos.grid, eos.lgT, rho, eint / rho))
has_constant_heat_capacity(::TabulatedEOS) = false
# the sweeps take no temperature, so a gamma law is all they need of the table
_sweep_eos(::Type{T}, ::Type{T}, eos::TabulatedEOS) where {T} = eos
_sweep_eos(::Type{K}, ::Type, eos::TabulatedEOS) where {K} = IdealGas{K}(K(eos.gamma), one(K))

@inline function eint_from_temperature(eos::TabulatedEOS, rho, Tgas)
    g = eos.grid
    i1, w1 = _locate(g, 1, _fastlog_coord(rho))
    v = fast_lg(Float64(Tgas))
    # `fast_lg` inverts `fast_pow2` to round-off; one Newton step makes it exact enough
    # that the round trip T -> e -> T holds to 1e-14.
    p = fast_pow2(v)
    v -= (p - Tgas) / (p * log(2.0))
    n = g.n[2]
    v <= _row(eos.lgT, i1, w1, 0) && return rho * eos.elo
    v >= _row(eos.lgT, i1, w1, n - 1) && return rho * eos.ehi
    lo, hi = 0, n - 1                       # row(lo) < v < row(hi): bisect over the nodes
    while hi - lo > 1
        mid = (lo + hi) >>> 1
        _row(eos.lgT, i1, w1, mid) <= v ? (lo = mid) : (hi = mid)
    end
    vlo, vhi = _row(eos.lgT, i1, w1, lo), _row(eos.lgT, i1, w1, hi)
    x = _node(g, 2, lo) + (v - vlo) / (vhi - vlo) * g.dc[2]
    return rho * fast_pow2(x)
end

function heat_capacity(eos::TabulatedEOS, rho, Tgas)
    e = eint_from_temperature(eos, rho, Tgas) / rho
    h = e * (fast_pow2(eos.grid.dc[2] / 2) - 1)
    dTde = (temperature(eos, rho, rho * (e + h)) - temperature(eos, rho, rho * (e - h))) / (2h)
    return rho / dTde
end
