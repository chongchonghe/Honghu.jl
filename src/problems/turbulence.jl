# Driven turbulence in a periodic box (`TurbulentDriving`).

"""
    turbulent_box(; n = 32, velocity_dispersion = 0.2, gamma = 1.001, wavenumbers = (2, 3),
                  amplitude = 0.2, kwargs...) -> (sim, tmax)

Quokka's driven-turbulence test (`testTurbulence.cpp`, `inputs/Turbulence.toml`): gas
of density 1 and sound speed 1, at rest in a periodic unit box of `n^3` cells, stirred by
[`TurbulentDriving`](@ref) with a paraboloid spectrum between `wavenumbers` (in `2pi/L`),
the natural mix of solenoidal and compressive modes, the amplitude adjusted towards a
volume-weighted dispersion `velocity_dispersion`, and Quokka's seed. At `tmax`, four
turnover times (10 at the defaults), the dispersion has settled near the target: Quokka's test passes within
7.5% of it. Quokka's gas is isothermal; here it is an ideal gas with `gamma` close to 1,
whose sound speed the heat of the dissipated turbulence raises by `(gamma - 1)` of it,
0.1% at most. Other keywords go to [`TurbulentDriving`](@ref) when they are its own, and
to the [`Simulation`](@ref) otherwise.
"""
function turbulent_box(; n::Integer=32, velocity_dispersion=0.2, gamma=1.001,
                       wavenumbers=(2, 3), amplitude=0.2, kwargs...)
    tkeys = fieldnames(TurbulentDriving)
    tk = (; (k => v for (k, v) in pairs(kwargs) if k in tkeys)...)
    sk = (; (k => v for (k, v) in pairs(kwargs) if !(k in tkeys))...)
    drive = TurbulentDriving(; velocity_dispersion, wavenumbers, amplitude, tk...)
    sim = Simulation(; n=(n, n, n), eos=IdealGas(; gamma), boundaries=Boundaries(Periodic()),
                     turbulence=drive, sk...)
    # p = rho c_s^2 / gamma, so that c_s = 1
    set_initial_conditions!(sim) do x, y, z
        (rho=1.0, p=1.0 / gamma)
    end
    return sim, 4 * sim.turbulence.t_turb
end
