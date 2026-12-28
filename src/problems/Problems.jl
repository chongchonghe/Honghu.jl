"""
    Honghu.Problems

Ready-made test problems. Each function returns a fully initialised
[`Simulation`](@ref) together with a suggested `tmax`, so that a complete run is

```julia
sim, tmax = Honghu.Problems.sod_shock_tube(nx = 512)
run!(sim; tmax)
```

The hydrodynamic problems are the standard verification suite (Sod, smooth
advection, Kelvin-Helmholtz, Sedov) and a cold compression for the dual energy
formalism; the radiation problems exercise each limit
of the two-moment system in turn: free streaming, static diffusion, stiff
matter coupling, dust-gas coupling, a Marshak wave, a shadow, and the Mach 3 radiative shock.
The photoionization problem is the Stromgren sphere of Iliev et al. (2006), Tests 1 and 2.
The MHD problems are the Brio-Wu and Ryu-Jones 2a shock tubes, the Orszag-Tang
vortex and an oblique circularly polarised Alfven wave; the linear waves of every
hydrodynamic and MHD family, oblique in 3D, are AthenaK's convergence test. The self-gravity problems
are a Jeans wave and Quokka's pressureless spherical collapse; the hydrostatic ones an
isothermal atmosphere in a uniform field and a Bonnor-Ebert sphere.

# Varying a problem

Every factory forwards unrecognised keywords to [`Simulation`](@ref), so the
numerical choices are already free:

```julia
sod_shock_tube(nx = 512, reconstruction = PLM(), integrator = SSPRK2())
```

The *physics* inside a radiation problem is not reachable that way, because the
factory builds its own [`RadiationPhysics`](@ref) from constants that only exist
in its body. Overriding the whole object means re-deriving those constants and
getting a running simulation with different physics if you get one wrong. The
knobs worth varying are therefore named keywords in their own right --
`closure`, `beta_order`, and `chat_factor` on `radhydro_shock`:

```julia
radhydro_shock(nx = 256, closure = LevermoreClosure())   # M1 instead of P1
```

which is also the shape [`compare`](@ref) expects: one flat `NamedTuple` per
variant, splatted into the factory.
"""
module Problems

using ..Honghu
using ..Honghu: AbstractClosure
# for `rad_dust_reference`, the one problem whose reference is an ODE solve
using OrdinaryDiffEq: ODEProblem, Rodas5P, AutoFiniteDiff

include("exact.jl")
include("hydro.jl")
include("radiation.jl")
include("stromgren.jl")
include("mhd.jl")
include("linear_wave.jl")
include("boris.jl")
include("gravity.jl")
include("cooling.jl")
include("hydrostatic.jl")
include("particles.jl")
include("supernova.jl")
include("turbulence.jl")
include("dtype_front.jl")     # uses the source kernels of stromgren.jl
include("metrics.jl")     # needs the problem functions it dispatches on

export sod_shock_tube, smooth_advection, kelvin_helmholtz, sedov_blast, cold_compression
export radiation_streaming, radiation_diffusion, matter_coupling, rad_dust
export marshak_wave, radiation_shadow, radhydro_shock, radhydro_shock_super
export marshak_vaytet, radhydro_pulse_dyn, total_erad
export stromgren_iliev, gaussian_kernel, wendland_kernel, ionized_radius, stromgren_radius_analytic, stromgren_radius_finite_c
export dtype_front, dtype_equilibrium_temperatures, dtype_front_reference
export brio_wu, ryu_jones_2a, orszag_tang, alfven_wave
export linear_wave, linear_wave_errors
export boris_wave, boris_pulse, orszag_tang_mmt19, jump_exact, boris_radiation_drag
export coronal_loop, loop_measures, stratified_layer, strat_driver
export jeans_wave, jeans_amplitude, spherical_collapse
export isothermal_atmosphere, atmosphere_errors, bonnor_ebert, bonnor_ebert_measures
export binary_orbit, binary_state, oscillation_in_sphere, oscillation_omega2
export sink_overlap, sink_bondi_hoyle, sink_formation, bondi_hoyle_rate
export turbulent_box
export resampled_cooling, cooling_reference, power_law_cooling, power_law_cooling_exact
export rad_dust_reference, sod_exact, diffusion_exact, radhydro_shock_exact, interpolate_to

end # module Problems
