# Radiative cooling from the resampled Grackle table (`ResampledCooling`).
#
# CGS throughout, as the table is.

# Quokka's `testResampledCoolingTest.cpp`: hot gas at rest cools at constant density.
const _COOL_T0 = 1.0e7                      # K
const _COOL_RHO = 1.0e-26                   # g cm^-3
const _COOL_MU = 0.6 * Honghu.CGS.m_u        # the mean molecular weight of the initial energy
const _COOL_BX = 5.264491941623788e-6       # Quokka's MHD variant: plasma beta of about 1
const _COOL_L = 1.0e23                      # cm

"""
    resampled_cooling(; n = (8, 1, 1), mhd = false, table = read_cooling_table(),
                      heating_rate = 0.0, kwargs...) -> (sim, tmax)

Quokka's `ResampledCoolingTest`: gas of density `1e-26` g cm^-3 at rest, with the
internal energy `rho k_B T / ((gamma - 1) mu)` of `T = 1e7` K and `mu = 0.6 m_u`,
cools at constant density from the resampled table ([`ResampledCooling`](@ref), Quokka's
default temperature floor of 2.7 K) until `tmax = 1e17` s (3.2 Gyr), on a box of side
`1e23` cm with [`Outflow`](@ref) boundaries. The temperature is the table's
([`TabulatedEOS`](@ref)). `cfl = 0.8`, Quokka's; the state stays uniform, so the
hydrodynamics only sets the step.

`mhd = true` adds Quokka's uniform field `B_x = 5.26e-6` G (plasma beta about 1 at the
start), whose energy is part of the total energy and must not be cooled.

[`cooling_reference`](@ref) is Quokka's reference history, from Grackle itself.
"""
function resampled_cooling(; n=(8, 1, 1), mhd::Bool=false, table=read_cooling_table(),
                           heating_rate=0.0, cfl=0.8, kwargs...)
    eos = TabulatedEOS(table; gamma=5 / 3)
    gamma = eos.gamma
    p0 = _COOL_RHO * Honghu.CGS.k_B * _COOL_T0 / _COOL_MU
    sim = Simulation(; n, xhi=(_COOL_L, _COOL_L, _COOL_L), eos, mhd,
                     cooling=ResampledCooling(table; heating_rate),
                     boundaries=Boundaries(Outflow()), cfl, floors=Floors(rho=1e-32, pressure=1e-40),
                     kwargs...)
    if mhd
        set_initial_conditions!((x, y, z) -> (rho=_COOL_RHO, p=p0, bx=_COOL_BX), sim)
    else
        set_initial_conditions!((x, y, z) -> (rho=_COOL_RHO, p=p0), sim)
    end
    return sim, 1.0e17
end

"""
    cooling_reference() -> (t, T)

Quokka's reference for [`resampled_cooling`](@ref): the temperature (K) against time (s)
of the same isochoric cooling computed by Grackle itself
(`extern/cooling/grackle_reference_solution.csv` of Quokka, 98 points to `4e16` s).
"""
function cooling_reference()
    rows = readlines(joinpath(@__DIR__, "data", "grackle_reference_solution.csv"))[2:end]
    t = [parse(Float64, split(r, ',')[1]) for r in rows]
    T = [parse(Float64, split(r, ',')[2]) for r in rows]
    return t, T
end
