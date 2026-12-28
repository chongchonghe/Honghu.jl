"""
    Honghu

A three-dimensional radiation-magnetohydrodynamics code in pure Julia.

The Euler equations are solved with an unsplit finite-volume method-of-lines
scheme: piecewise-constant, -linear or -parabolic reconstruction of the
primitive variables, a choice of Riemann solver (HLLC or LLF), and a
strong-stability-preserving Runge-Kutta integrator. With `mhd = true` it
solves ideal MHD instead, with the field face-centred and advanced by
constrained transport (HLLD or LLF, the Q26 EMF and LD04 averaging).

Radiation is treated with the two-moment (M1) approximation, grey or resolved
into `NG` frequency groups (see `RadiationGroups`). Transport uses
an HLL solver built on the M1 closure, and the stiff matter-radiation coupling
is solved implicitly, the two being combined by the second-order,
asymptotic-preserving IMEX PD-ARS scheme. Radiation subcycles inside each hydro
step at the reduced speed of light.

Self-gravity is solved by geometric multigrid, with isolated boundaries by
James's method, or by FFT, and kicks the gas for half a step either side of the advance.
Gravitating particles are deposited onto the grid and interpolated back by
cloud-in-cell weights, and move by kick-drift-kick. A chemical network generated
by JAFF evolves the species and the ionizing photons in every cell, and the gas
cools and heats by a tabulated or analytic law.

Each method is the best that the evidence supports. Many come from Quokka
(Wibking & Krumholz 2022; He, Wibking & Krumholz 2024a, b); where Honghu departs
from Quokka, the documentation names the test that decided it.

# Getting started

```julia
using Honghu

sim = Simulation(n = (256, 1, 1), boundaries = Boundaries(Outflow()),
                 eos = IdealGas(gamma = 1.4))
set_initial_conditions!(sim) do x, y, z
    x < 0.5 ? (rho = 1.0, p = 1.0) : (rho = 0.125, p = 0.1)
end
run!(sim, tmax = 0.2)
```

or start from one of the built-in problems:

```julia
sim, tmax = Honghu.Problems.kelvin_helmholtz(n = 256)
run!(sim; tmax, outdir = "kh", dtout = 0.2)
```
"""
module Honghu

using Printf: @printf, @sprintf
using Dates: Dates   # timestamps only (`compare.jl`, run IDs); a stdlib, not a package
# Three names, not the package: `DenseSolve` factorises the coupling's Newton
# matrix with the first two (see `newton.jl`). Imported selectively because LinearAlgebra
# exports `dot` and `norm`, which `staticvec.jl` defines for `SVec` as its own --
# a blanket `using` would make those definitions an error.
# `mul!` applies the plans of `FFTPoisson` to arrays made before them.
using LinearAlgebra: lu!, ldiv!, mul!

# Nine names, not the package, and for the same reason: OrdinaryDiffEq exports
# `step!`, which this package also exports, so a blanket `using` would leave that
# one name ambiguous for anyone with both in scope -- `step!(sim)` would have to
# be spelled `Honghu.step!`. Naming what is used keeps `step!` this package's.
#
# `AdaptiveCoupling` in `coupling_ode.jl` and `OrdinaryDiffEqChem` in
# `chemistry_solvers.jl` are the only things that need them: `Rosenbrock23` is
# the default algorithm of both and the rest state the problem and read the
# answer. `init`, `solve!` and `reinit!` are for the chemistry integrator that is
# created once per workspace and re-aimed at each cell rather than built anew.
# `SciMLLogging` is the module holding OrdinaryDiffEq's verbosity presets, and the
# last name: `OrdinaryDiffEqChem` passes `SciMLLogging.None()` so that a failing cell
# is reported through its `ChemStats` and not by a warning per cell. All nine come
# from the meta-package; the two sub-package dependencies this file used to name
# went with `ImplicitEulerStepper`.
using OrdinaryDiffEq: ODEProblem, ODEFunction, solve, successful_retcode, Rosenbrock23,
                      init, solve!, reinit!, SciMLLogging

# `OrdinaryDiffEqChem` solves the 4x4 linear systems of its integrator with LinearSolve's
# `SimpleLUFactorization`, a dense LU written in Julia, and nothing else is used from
# the package. The default factorisation and its solve call OpenBLAS, whose
# `blas_memory_alloc` takes a global lock on every call: with four threads the
# chemistry step ran 2.2 times slower than with one. Measured on a 24^3 step, the
# default takes 85 ms on one thread and 184 ms on four; `GenericLUFactorization` takes
# 76 and 176 ms (its solve is still `dgetrs`); this one takes 74 and 20 ms.
using LinearSolve: SimpleLUFactorization

# `BracketedCoupling` hands its one scalar equation to a bracketing root-finder
# through SciMLBase's interface. `Brent`, the default one, names the method: `brent.jl` runs
# it as a loop that a device kernel can hold, and only the others go to `solve`. That is
# `CommonSolve.solve`, the same function the line above imports, so it is not
# imported twice.
using SciMLBase: IntervalNonlinearProblem
using BracketingNonlinearSolve: Brent

# The default cooling table ships gzip-compressed (`data/cooling/*.csv.gz`), and
# `read_table` decompresses it as it reads.
using CodecZlib: GzipDecompressorStream

# --- core types and kernels --------------------------------------------------
include("staticvec.jl")
include("newton.jl")     # Newton on a bordered system; knows no physics
include("constants.jl")
include("tables.jl")     # two-dimensional tables on fast-log axes (the cooling table); no physics
include("planck.jl")     # RadiationGroups, needed by the multigroup opacity below
include("eos.jl")
include("opacity.jl")
include("dust.jl")            # the dust-gas thermal coupling model
include("rsla.jl")             # the variable reduced speed of light, pointwise
include("coupling.jl")            # per-cell matter-radiation coupling interface
include("brent.jl")               # ... the root-finder of the default one, for a kernel
include("coupling_solvers.jl")    # ... and the two in-tree solvers
include("coupling_ode.jl")        # ... and the error-controlled reference solve
include("grid.jl")
include("launch.jl")
include("poisson.jl")           # cell-centred multigrid for the Poisson equation; no physics
include("openbc.jl")            # ... and isolated boundaries for it, by James's method
include("fft_poisson.jl")       # ... and a direct solver by FFT, for every kind of boundary
include("variables.jl")
include("boundary.jl")
include("magnetic_field.jl")       # the face-centred field of MHD, and its magnetic energy
include("limiters.jl")
include("reconstruction.jl")
include("flattening.jl")           # Quokka's shock flattening of the reconstructed states
include("riemann/state.jl")
include("boris.jl")               # the Boris correction: characteristic speeds and the rule for gamma_A
include("riemann/hllc.jl")
include("riemann/llf.jl")
include("riemann/llf_mhd.jl")
include("riemann/hll_mhd.jl")
include("riemann/hlld.jl")
include("riemann/hlld_boris.jl")
include("riemann_radiation.jl")
include("hydro_system.jl")
include("tiling.jl")             # the cache-blocked hydro sweep, on the kernels above
include("dual_energy.jl")        # the entropy beside the total energy, for cold supersonic gas
include("mhd_system.jl")         # constrained transport: the MHD sweep, the EMFs, the induction
include("radiation_system.jl")
include("source_terms.jl")
include("chemistry.jl")            # per-cell chemical network interface
include("chemistry_solvers.jl")    # ... and the two in-tree integrators
include("networks/hydrogen_iliev1.jl")  # ... and the networks JAFF generates (networks/)
include("networks/hydrogen_iliev2.jl")
include("networks/hydrogen_dtype.jl")
include("chemistry_step.jl")       # ... and the grid driver that runs a network in a simulation
include("cooling.jl")              # radiative cooling: the laws and the `Cooling` a simulation takes
include("cooling_solvers.jl")      # ... the integrators of a law in one cell
include("cooling_step.jl")         # ... and the grid driver
include("integrators.jl")
include("particles.jl")           # particle types, components and physics modules; the drift
include("gravity.jl")             # self-gravity: the potential of the gas and its kick
include("particle_mesh.jl")       # ... and of the particles: CIC deposit and kick
include("sinks.jl")              # sink particles: accretion and formation
include("supernova.jl")          # supernova feedback from massive star particles
include("turbulence.jl")         # turbulence driving: OU-driven Fourier modes (TurbGen)
include("simulation.jl")
include("output.jl")
include("quokka_io.jl")       # Quokka checkpoints and plotfiles, read into a state or a checkpoint
include("plotting.jl")
include("metrics.jl")
include("compare.jl")
include("problems/Problems.jl")

# --- public API --------------------------------------------------------------

# grid and state
export CartesianGrid, Simulation, set_initial_conditions!, run!, step!, timestep
export conserved_totals, primitives, gas_temperature, radiation_temperature
export Diagnostics, reset_diagnostics!, nrepaired
export SourceOrder, SourceForward, SourceReverse, CellSource

# physics
export IdealGas, cv_from_mu, RadiationPhysics, Floors
export ConstantOpacity, PowerLawOpacity, UserOpacity, FrequencyOpacity
export LevermoreClosure, EddingtonClosure
export SelfGravity, gravitational_potential
export AbstractParticleType, Gravitating, Sink, ParticleSet, PARTICLE_COMPONENTS, particle_components
export add_particles!, remove_particles!, particle_totals
export MassiveStar, SNThermalOnly, SNThermalOrThermalMomentum, AbstractSNScheme, SN_PROGENITOR, SN_REMNANT
export radial_momentum, sn_momentum_fraction, particle_defaults

# multigroup radiation
export RadiationGroups, ngroups, planck_integral, planck_fractions
export AbstractCoupling, BracketedCoupling, QuokkaCoupling, AdaptiveCoupling
export AbstractDustModel, NoDust, BateKetoDust
export AbstractNetwork, AbstractChemSolver, RosenbrockChem, BackwardEulerChem, OrdinaryDiffEqChem
export NetworkOptions, HydrogenIliev1, HydrogenIliev2, HydrogenDType
export nspecies, nbands, species_names, species_masses, network_reactions, band_edges
export Photochemistry
export TabulatedEOS, has_constant_heat_capacity
export FastLogTable, read_table, read_cooling_table, fast_lg, fast_pow2
export Cooling, AbstractCoolingFunction, ResampledCooling, PowerLawCooling
export net_heating_rate, hydrogen_mass_fraction
export AbstractCoolingSolver, ExactCooling, HeunEulerCooling, cooling_step!
export TurbulentDriving, TurbulenceDriver, turbulence_step!, velocity_dispersion
export AbstractChatLimiter, ConstantChat, StabilityBound, OpticalDepthFit, per_group, flux_form
export AbstractJacobianSolve, DenseSolve, ArrowheadSolve

# numerics
export PCM, PLM, PPM
export HLLC, LLF, HydroState, AbstractRiemannSolver, riemann_flux
export LLFMHD, HLLMHD, HLLD, AbstractMHDRiemannSolver, MagneticField
export DualEnergy
export AbstractBorisCorrection, GlobalBoris, AdaptiveBoris, RempelBoris
export MinMod, MonotonizedCentral, VanLeer, Sweby
export ForwardEuler, SSPRK2, SSPRK3

# boundaries
export Boundaries, Periodic, Outflow, Reflecting, Fixed, FunctionBC

# output
export write_vtk, write_line, write_particles, save_checkpoint, load_checkpoint!, run_id
export QuokkaSnapshot, read_quokka, load_quokka!, quokka_to_checkpoint

# metrics and comparison
export relative_l1, relative_l2, default_metrics
export compare, ComparisonTable, write_comparison, read_comparison, convergence_rate
export plotcompare

# fields and plotting (plotting methods require `using Plots`)
export field, available_fields, coordinates
export plotstate, plotpanels, animate_run

end # module Honghu
