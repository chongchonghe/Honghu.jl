# Radiative cooling from a resampled Grackle table: Quokka's `ResampledCooling`.
#
# The table gives, on a grid in (rho, e = Eint/rho), the net heating rate per rho^2 and the
# temperature (Quokka's `extern/cooling/*_resampled*.h5`, written by
# `resample_grackle_cooling_tables.py` from Grackle's Cloudy tables). Interpolation is
# bilinear in Quokka's "fast log" coordinates (`FastMath::lg`, a piecewise-linear log2 built
# on `frexp`), the cooling rate linearly and the temperature in fast-log space, line for line
# as `DataTable::interpolate_single`; with the same coordinates the same table gives the same
# rates to the last bit, and a cooling history agrees with Quokka's without a tolerance for
# the interpolation.
#
# Each cell's internal energy is integrated over the (half) step by Quokka's adaptive
# Heun-Euler pair (`rk_adaptive_integrate` with `rk12_single_step`, `math/ODEIntegrate.hpp`):
# explicit, second order, error-controlled, with Quokka's tolerances and step controller.
# Density and velocity are held fixed, so only the total energy changes, by the change in
# the internal energy.

"""
    CoolingTable

A resampled cooling table: the net volumetric heating rate per `rho^2` and the gas
temperature on a grid in density `rho` (g cm^-3) and specific internal energy `e`
(erg g^-1), both axes spaced uniformly in Quokka's fast-log coordinate. Built by
[`read_cooling_table`](@ref); used by [`ResampledCooling`](@ref) and [`TabulatedEOS`](@ref).

The rate is positive for net heating and negative for net cooling, in erg cm^-3 s^-1
per (g cm^-3)^2, so `rho^2` times it is the heating rate per volume
([`cooling_rate`](@ref)). A point outside the table is clamped onto its edge, as in
Quokka.

`X_H` is the hydrogen mass fraction the table assumes (`cloudy_H_mass_fraction`), which
turns the density into the number of H nuclei per volume `n_H = X_H rho / m_p`;
`include_pe` says whether the table's heating includes photoelectric heating by dust.
"""
struct CoolingTable{T<:AbstractFloat}
    n::NTuple{2,Int}
    cmin::NTuple{2,T}          # the axes' lower ends, in fast-log coordinates
    cmax::NTuple{2,T}
    dc::NTuple{2,T}            # grid spacing in fast-log coordinates
    eint_min::T                # the specific-energy axis, physical (erg/g)
    eint_max::T
    rate::Matrix{T}            # net heating rate / rho^2, (n_rho, n_eint), linear
    lgT::Matrix{T}             # fast-log of the temperature, (n_rho, n_eint)
    X_H::T
    include_pe::Bool
    source::String
end

function Base.show(io::IO, t::CoolingTable)
    print(io, "CoolingTable(", t.source, ", ", t.n[1], " x ", t.n[2], ", X_H = ",
          round(t.X_H; sigdigits=4), t.include_pe ? ", with photoelectric heating" : "", ")")
end

# --- Quokka's FastMath (math/FastMath.hpp) -------------------------------------------
#
# A piecewise-linear log2 and its exact inverse: for x = y 2^n with y in [0.5, 1),
# lg(x) = 2(y - 1) + n, exact at powers of two. Kept, rather than replaced by log2, because
# the table's axes are uniform in this coordinate: with log2 a point would land in a
# different place within its cell, and the rates would differ from Quokka's.

@inline function fast_lg(x::Float64)
    y, n = frexp(x)
    return 2 * (y - 1) + n
end

@inline function fast_pow2(x::Float64)
    flr = floor(x)
    mantissa = (x - flr + 1) / 2
    return ldexp(mantissa, Int(flr) + 1)
end

# The y with fast_pow2(y) == x, by Newton from fast_lg(x) (`FastMath::inverse_pow2`); how a
# table value is stored for fast-log interpolation.
function inverse_fast_pow2(x::Float64)
    y = fast_lg(x)
    for _ in 1:20
        p = fast_pow2(y)
        f = p - x
        abs(f) < 1e-15 * abs(x) && break
        y -= f / (p * log(2.0))
    end
    return y
end

"""
    read_cooling_table(path = DEFAULT_COOLING_TABLE) -> CoolingTable

Read a resampled cooling table in Honghu's text format: the CSV layout of Quokka's
`DataTable::CSVReader` (ten header lines: `Ndim`, `Nx`, `Nout`, input names, output
names, input units, output units, `xlo`, `xhi`, spacing; then for each output `Nx[2]`
rows of `Nx[1]` values), preceded by comment lines `# key = value` that give
`cloudy_H_mass_fraction` and `include_pe`. The outputs must include `cooling_rate` and
`temperature`, and both axes must have `fast_log` spacing, which is what Quokka's
resampler writes.

`data/cooling/convert_quokka_table.py` writes this file from one of Quokka's HDF5
tables. The default, [`DEFAULT_COOLING_TABLE`](@ref), is Quokka's
`CloudyData_UVB=HM2012_resampled.h5`, converted.
"""
function read_cooling_table(path::AbstractString=DEFAULT_COOLING_TABLE)
    attrs = Dict{String,String}()
    lines = String[]
    for l in eachline(path)
        s = strip(l)
        isempty(s) && continue
        if startswith(s, '#')
            kv = split(s[2:end], '='; limit=2)
            length(kv) == 2 && (attrs[strip(kv[1])] = strip(kv[2]))
        else
            push!(lines, s)
        end
    end
    length(lines) >= 10 || throw(ArgumentError("$path: a table needs ten header lines"))
    field(i) = strip.(split(lines[i], ','))
    parse(Int, lines[1]) == 2 ||
        throw(ArgumentError("$path: a cooling table has two inputs, (rho, eint)"))
    nx = Tuple(parse.(Int, field(2)))
    all(>=(2), nx) || throw(ArgumentError("$path: each axis needs at least two nodes, got $nx"))
    nout = parse(Int, lines[3])
    outs = field(5)
    xlo = parse.(Float64, field(8))
    xhi = parse.(Float64, field(9))
    all(==("fast_log"), field(10)) ||
        throw(ArgumentError("$path: both axes must have fast_log spacing, got $(lines[10])"))
    length(lines) == 10 + nout * nx[2] ||
        throw(ArgumentError("$path: expected $(nout * nx[2]) data rows, found $(length(lines) - 10)"))
    function block(name)
        o = findfirst(==(name), outs)
        o === nothing && throw(ArgumentError("$path: no output named $name (has $(join(outs, ", ")))"))
        M = Matrix{Float64}(undef, nx...)
        for i2 in 1:nx[2]
            row = parse.(Float64, split(lines[10+(o-1)*nx[2]+i2], ','))
            length(row) == nx[1] || throw(ArgumentError("$path: a row of $(length(row)) values, expected $(nx[1])"))
            M[:, i2] = row
        end
        return M
    end
    rate = block("cooling_rate")
    temp = block("temperature")
    all(>(0), temp) || throw(ArgumentError("$path: a temperature is not positive"))
    cmin = (fast_lg(xlo[1]), fast_lg(xlo[2]))
    cmax = (fast_lg(xhi[1]), fast_lg(xhi[2]))
    dc = ((cmax[1] - cmin[1]) / (nx[1] - 1), (cmax[2] - cmin[2]) / (nx[2] - 1))
    X_H = parse(Float64, get(attrs, "cloudy_H_mass_fraction", "NaN"))
    isfinite(X_H) || throw(ArgumentError("$path: no `# cloudy_H_mass_fraction = ...` line"))
    pe = parse(Int, get(attrs, "include_pe", "0")) != 0
    return CoolingTable{Float64}(nx, cmin, cmax, dc, xlo[2], xhi[2], rate,
                                 inverse_fast_pow2.(temp), X_H, pe,
                                 get(attrs, "source", basename(path)))
end

"""
    DEFAULT_COOLING_TABLE

The path of the cooling table that comes with Honghu: Quokka's
`extern/cooling/CloudyData_UVB=HM2012_resampled.h5` (Grackle's Cloudy tables for gas of
Solar metallicity in the Haardt & Madau 2012 UV background, with photoelectric heating,
resampled on 30 densities from `2.3e-34` to `2.3e-20` g cm^-3 and 200 specific
energies from `2.4e9` to `2.0e17` erg g^-1), converted by
`data/cooling/convert_quokka_table.py`.
"""
const DEFAULT_COOLING_TABLE = normpath(joinpath(@__DIR__, "..", "data", "cooling",
                                                "CloudyData_UVB=HM2012_resampled.csv"))

# Lower cell index (0-based) and the weight of the upper node along one axis, for a point
# already in fast-log coordinates: `DataTableGpuConst::find_interpolation_data`.
@inline function _table_axis(c, cmin, cmax, dc, n)
    cc = max(cmin, min(c, cmax))
    i = max(0, min(unsafe_trunc(Int, floor((cc - cmin) / dc)), n - 1))
    i == n - 1 && (i = n - 2)
    return i, (cc - (cmin + i * dc)) / dc
end

# Bilinear interpolation of `M` at (rho, e): `interpolate_single` of a 2D DataTable, the
# clamp at the edges and the epsilon below zero included.
@inline function _table_interp(t::CoolingTable, M::Matrix{Float64}, rho, e)
    eps = floatmin(Float64) * 1e10
    i1, w1 = _table_axis(fast_lg(max(Float64(rho), eps)), t.cmin[1], t.cmax[1], t.dc[1], t.n[1])
    i2, w2 = _table_axis(fast_lg(max(Float64(e), eps)), t.cmin[2], t.cmax[2], t.dc[2], t.n[2])
    @inbounds return (1 - w2) * ((1 - w1) * M[i1+1, i2+1] + w1 * M[i1+2, i2+1]) +
                     w2 * ((1 - w1) * M[i1+1, i2+2] + w1 * M[i1+2, i2+2])
end

"""
    cooling_rate(table, rho, Eint)

Net heating rate per volume (erg cm^-3 s^-1; negative where the gas cools) of gas of
density `rho` and internal energy density `Eint`, from a [`CoolingTable`](@ref):
the table's rate at `(rho, Eint/rho)` times `rho^2`. Quokka's `resampled_cooling_function`.
"""
@inline cooling_rate(t::CoolingTable, rho, Eint) = _table_interp(t, t.rate, rho, Eint / rho) * (rho * rho)

"""
    table_temperature(table, rho, Eint)

Gas temperature (K) of density `rho` and internal energy density `Eint` from a
[`CoolingTable`](@ref), interpolated in fast-log space. Quokka's `ComputeTgasFromEgas`.
"""
@inline table_temperature(t::CoolingTable, rho, Eint) = fast_pow2(_table_interp(t, t.lgT, rho, Eint / rho))

"""
    table_eint(table, rho, T)

The internal energy density at which [`table_temperature`](@ref) is `T`, at density
`rho`: the table's lowest (highest) energy where `T` is below (above) its range, and
otherwise the root, found by bisection on the bracket of the table's energy range to
round-off. The inverse Quokka's `ComputeEgasFromTgas` computes with TOMS 748, for the
temperature floor and the initial conditions.
"""
function table_eint(t::CoolingTable, rho, Tgas)
    lo, hi = rho * t.eint_min, rho * t.eint_max
    Tgas <= table_temperature(t, rho, lo) && return lo
    Tgas >= table_temperature(t, rho, hi) && return hi
    # Bisection in log E: the temperature rises with the energy at fixed density, and 64
    # halvings of a factor 1e8 reach round-off.
    for _ in 1:200
        mid = sqrt(lo * hi)
        (mid <= lo || mid >= hi) && break
        table_temperature(t, rho, mid) < Tgas ? (lo = mid) : (hi = mid)
    end
    return hi
end

# --- the integrator (math/ODEIntegrate.hpp) ------------------------------------------

"""
    COOLING_MAX_STEPS

The most substeps the cooling integrator takes in one cell before giving up, Quokka's
`maxStepsODEIntegrate` (2000). A cell that needs more is counted in
`sim.diag.cool_failures` and keeps the energy reached.
"""
const COOLING_MAX_STEPS = 2000

@inline _cool_rhs(t::CoolingTable, rho, heat, E) = cooling_rate(t, rho, E) + heat

# Integrate dE/dt = Edot(rho, E) + heat from 0 to `dt` with Quokka's adaptive Heun-Euler
# pair: `rk_adaptive_integrate` with `rk12_single_step`, N = 1. Returns the final energy,
# the steps taken, and whether it reached `dt`. Constants, the I controller and the retry
# logic are Quokka's.
@inline function _cool_integrate(t::CoolingTable, rho, heat, E0, dt, reltol, abstol)
    ydot0 = _cool_rhs(t, rho, heat, E0)
    dt_guess = 0.1 * abs(E0 / ydot0)
    eta_max, eta_errfail_prev, eta_errfail_again, eta_min_multiple = 20.0, 1.0, 0.3, 0.1
    time = zero(dt)
    h = isnan(dt_guess) ? dt : dt_guess
    y = E0
    for i in 1:COOLING_MAX_STEPS
        time + h > dt && (h = dt - time)
        step_ok = false
        for k in 0:6
            k1 = h * _cool_rhs(t, rho, heat, y)
            k2 = h * _cool_rhs(t, rho, heat, y + k1)
            ynew = y + (k1 + k2) / 2          # SSP-RK2; the difference from Euler is the error
            yerr = (k2 - k1) / 2
            epsilon = abs(yerr) / (reltol * y + abstol)
            eta = epsilon^(-1 / 2)
            if epsilon < 1
                y = ynew
                time += h
                h *= k == 0 ? min(eta, eta_max) : min(eta, eta_errfail_prev)
                step_ok = true
                break
            end
            k == 1 && (eta = min(eta, eta_errfail_again))
            k > 1 && (eta = clamp(eta, eta_min_multiple, eta_errfail_again))
            h *= eta
        end
        step_ok || return y, COOLING_MAX_STEPS, false
        time >= dt && return y, i, true
    end
    return y, COOLING_MAX_STEPS, false
end

# --- the physics and the grid driver -------------------------------------------------

"""
    ResampledCooling(table = read_cooling_table(); temperature_floor = 2.7, heating_rate = 0.0)

Optically thin radiative cooling and heating of the gas from a resampled Grackle table
([`CoolingTable`](@ref)), Quokka's `ResampledCooling` (`cooling/ResampledCooling.hpp`):
pass it as `Simulation(cooling = ...)`. CGS units throughout.

Each cell's internal energy obeys `dEint/dt = rho^2 Lambda(rho, Eint/rho) + n_H Gamma`
at fixed density and velocity, `Lambda` the table's net rate ([`cooling_rate`](@ref)) and
`Gamma = heating_rate` (erg s^-1 per H nucleus) a uniform extra heating, Quokka's
`const_heating_rate_per_H`. It is integrated by Quokka's adaptive explicit Heun-Euler pair
to a relative tolerance of `1e-4` and an absolute one of `1e-2` times the floor energy,
and the result is raised to the energy of `temperature_floor` (K; Quokka's default 2.7)
if it falls below. The floor must be positive: below the table's lowest energy the rate
is constant, the integrator's error estimate vanishes, and only the floor keeps the energy
positive. The total energy changes by the change of the internal energy.

The step is Strang-split as Quokka splits it (`addStrangSplitSourcesWithBuiltin`): half a
step of cooling before the advance and half after, before the user's `strang_sources` on
the way out and after them on the way back. It does not limit the time step; the integrator substeps
instead, up to [`COOLING_MAX_STEPS`](@ref) per cell, and counts the cells that run out in
`sim.diag.cool_failures`.

The table's temperature assumes the composition of the gas Grackle tabulated. For the
temperature of a simulation to be the table's, use [`TabulatedEOS`](@ref) as its `eos`.
"""
struct ResampledCooling{T<:AbstractFloat}
    table::CoolingTable{T}
    temperature_floor::T
    heating_rate::T
end

function ResampledCooling(table::CoolingTable=read_cooling_table(); temperature_floor::Real=2.7,
                          heating_rate::Real=0.0)
    # A floor is required: below the table's lowest energy the rate is clamped to a
    # constant, the Heun-Euler error estimate vanishes, every substep is accepted, and
    # without a floor the energy could be carried below zero.
    temperature_floor > 0 || throw(ArgumentError("temperature_floor must be positive"))
    return ResampledCooling(table, Float64(temperature_floor), Float64(heating_rate))
end

# Quokka's integration tolerances (`computeCooling`): `rtol` is "not recommended to change".
const COOLING_RELTOL = 1e-4
const COOLING_ABSTOL_FRACTION = 0.01

# One cell of `cooling_step!`; returns (substeps, failed). Reads the cell, stores its
# energy once.
@inline function _cool_cell!(i, j, k, U::AbstractArray{T,4}, t::CoolingTable, dt,
                             Tfloor, heat_per_H, bfield) where {T}
    @inbounds begin
        rho = U[IRHO, i, j, k]
        mx, my, mz, E = U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k], U[IEGAS, i, j, k]
    end
    eint = E - (mx * mx + my * my + mz * mz) / (2rho) - magnetic_energy(bfield, i, j, k)
    rho > 0 || return (0, 0)
    Efloor = table_eint(t, rho, Tfloor)       # positive: at least the table's lowest energy
    if eint <= 0
        # nothing to integrate, but the temperature floor still holds
        @inbounds U[IEGAS, i, j, k] = E + (Efloor - eint)
        return (0, 0)
    end
    nH = rho * t.X_H / CGS.m_p
    abstol = COOLING_ABSTOL_FRACTION * Efloor
    y, n, ok = _cool_integrate(t, rho, heat_per_H * nH, eint, dt, COOLING_RELTOL, abstol)
    Enew = max(y, Efloor)
    @inbounds U[IEGAS, i, j, k] = E + (Enew - eint)
    return (n, Int(!ok))
end

@inline _cool_add(a::NTuple{3,Int}, b::NTuple{2,Int}) = (a[1] + b[1], max(a[2], b[1]), a[3] + b[2])
@inline _cool_add(a::NTuple{3,Int}, b::NTuple{3,Int}) = (a[1] + b[1], max(a[2], b[2]), a[3] + b[3])

"""
    cooling_step!(sim, dt) -> sim

Apply `sim.cooling` ([`ResampledCooling`](@ref)) to every interior cell over `dt`, and
add the substeps and failures to `sim.diag` (`cool_cells`, `cool_steps`, `cool_max`,
`cool_failures`). [`step!`](@ref) calls it with half the step before the advance and
after it.
"""
function cooling_step!(sim, dt)
    c = sim.cooling
    g = sim.grid
    T = eltype(sim.U)
    box = interior_box(g)
    nsum, nmax, nfail = launch_reduce(_cool_add, (0, 0, 0), CPUThreads(), box, _cool_cell!,
                                      sim.U, c.table, T(dt), T(c.temperature_floor),
                                      T(c.heating_rate), sim.B)
    d = sim.diag
    d.cool_cells += prod(length, box)
    d.cool_steps += nsum
    d.cool_max = max(d.cool_max, nmax)
    d.cool_failures += nfail
    return sim
end

# --- the tabulated equation of state -------------------------------------------------

"""
    TabulatedEOS(table = read_cooling_table(); gamma = 5/3)

A gamma-law gas whose temperature comes from a cooling table, Quokka's `EOSTabulated`:
the pressure, sound speed and internal energy are those of [`IdealGas`](@ref) with
`gamma`, and [`temperature`](@ref) is [`table_temperature`](@ref), so that the
temperature a simulation reports, and the temperature floor of [`ResampledCooling`](@ref),
are the table's. [`eint_from_temperature`](@ref) inverts the table ([`table_eint`](@ref)),
and [`heat_capacity`](@ref) is `rho / (dT/de)`, the derivative a centred difference of
half a table cell, as Quokka's `ComputeEintTempDerivative`. CGS units. A simulation with
radiation refuses it: the matter-radiation coupling assumes a constant heat capacity.
"""
struct TabulatedEOS{T<:AbstractFloat} <: AbstractEOS
    table::CoolingTable{T}
    gamma::T
end
TabulatedEOS(table::CoolingTable=read_cooling_table(); gamma::Real=5 / 3) =
    TabulatedEOS(table, Float64(gamma))

@inline pressure(eos::TabulatedEOS, rho, eint) = (eos.gamma - 1) * eint
@inline internal_energy(eos::TabulatedEOS, rho, p) = p / (eos.gamma - 1)
@inline soundspeed(eos::TabulatedEOS, rho, p) = _sqrt(eos.gamma * p / rho)
@inline adiabatic_index(eos::TabulatedEOS) = eos.gamma
@inline temperature(eos::TabulatedEOS, rho, eint) = table_temperature(eos.table, rho, eint)
eint_from_temperature(eos::TabulatedEOS, rho, T) = table_eint(eos.table, rho, T)
function heat_capacity(eos::TabulatedEOS, rho, T)
    t = eos.table
    e = table_eint(t, rho, T) / rho
    h = e * (fast_pow2(t.dc[2] / 2) - 1)
    dTde = (table_temperature(t, rho, rho * (e + h)) - table_temperature(t, rho, rho * (e - h))) / (2h)
    return rho / dTde
end
