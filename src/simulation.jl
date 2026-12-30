# The simulation object and the top-level time-stepping driver.
#
# One step is operator-split into
#
#   1. an explicit SSP-RK update of the Euler equations (fluxes from the
#      chosen AbstractRiemannSolver), then
#   2. a sequence of IMEX PD-ARS radiation substeps, each of which transports
#      the radiation moments explicitly (HLL + M1) and couples them to the
#      matter implicitly.
#
# The split is the one used by Quokka: radiation subcycles inside the hydro step
# because its signal speed is `chat`, which is normally much larger than
# `|v| + c_s`.

"""
    Diagnostics

Running counters describing how hard the solver had to work, accumulated from
construction and reported by [`run!`](@ref). Read them off `sim.diag`, or reset
them with [`reset_diagnostics!`](@ref).

| field | meaning |
|:---|:---|
| `steps` | steps taken |
| `rad_substeps` | IMEX radiation substeps taken |
| `floors_hydro` | cell updates that hit a gas density or pressure floor |
| `floors_rad` | cell updates projected back onto the M1 admissible set |
| `floors_scalar` | cells where a negative mass-scalar density was clipped to zero |
| `dual_energy_cells` | cell updates, one per Runge-Kutta stage, that took the internal energy from the entropy ([`DualEnergy`](@ref)) |
| `floors_presolve` | cells whose radiation energy was floored before a coupling solve, because the energy the solve conserves was not positive |
| `repairs_postsolve` | cells whose radiation state was repaired after a coupling solve |
| `newton_cells` | cells passed through the implicit coupling solve |
| `newton_iterations` | Newton iterations summed over those cells |
| `newton_max` | worst-case Newton iterations in any one cell |
| `newton_failures` | cells that hit `max_iterations` without converging |
| `chem_cells` | cells passed through the chemistry solve ([`chemistry_step!`](@ref)) |
| `chem_steps` | chemistry solver steps summed over those cells (Newton iterations for [`BackwardEulerChem`](@ref)) |
| `chem_max` | worst-case chemistry steps in any one cell |
| `chem_failures` | cells whose chemistry solve did not converge |
| `cool_cells` | cells passed through the cooling solver ([`cooling_step!`](@ref)), once per half step |
| `cool_steps` | the cooling solver's work summed over those cells: substeps of [`HeunEulerCooling`](@ref), pieces of [`ExactCooling`](@ref) |
| `cool_max` | the most cooling work in any one cell |
| `cool_failures` | cells whose cooling integration did not reach the end of its step |
| `gravity_solves` | Poisson solves for the gravitational potential ([`SelfGravity`](@ref)) |
| `gravity_cycles` | multigrid V-cycles summed over those solves (none with the FFT solver) |
| `particles_lost` | particles removed at an [`Outflow`](@ref) boundary |
| `particle_mass_lost` | their mass |
| `particle_momentum_lost` | their momentum, three components |
| `mass_accreted` | gas mass accreted by sinks ([`Sink`](@ref)) |
| `sinks_formed` | sinks formed |
| `supernovae` | supernovae deposited ([`MassiveStar`](@ref)) |
| `sn_mass_lost` | ejecta mass that fell outside a non-periodic box |
| `sn_energy_lost` | supernova energy that fell outside a non-periodic box (erg) |

A handful of floor hits is normal wherever the solution genuinely reaches
vacuum. `newton_failures > 0` is not: it means the implicit solve gave up, and
the run should not be trusted, and neither should `chem_failures > 0`, which
says the same of the chemistry solve, and `cool_failures > 0` of the cooling.
"""
Base.@kwdef mutable struct Diagnostics
    steps::Int = 0
    rad_substeps::Int = 0
    floors_hydro::Int = 0
    floors_rad::Int = 0
    floors_scalar::Int = 0
    dual_energy_cells::Int = 0
    floors_presolve::Int = 0
    repairs_postsolve::Int = 0
    newton_cells::Int = 0
    newton_iterations::Int = 0
    newton_max::Int = 0
    newton_failures::Int = 0
    chem_cells::Int = 0
    chem_steps::Int = 0
    chem_max::Int = 0
    chem_failures::Int = 0
    cool_cells::Int = 0
    cool_steps::Int = 0
    cool_max::Int = 0
    cool_failures::Int = 0
    gravity_solves::Int = 0
    gravity_cycles::Int = 0
    particles_lost::Int = 0
    particle_mass_lost::Float64 = 0.0
    particle_momentum_lost::NTuple{3,Float64} = (0.0, 0.0, 0.0)
    mass_accreted::Float64 = 0.0
    sinks_formed::Int = 0
    supernovae::Int = 0
    sn_mass_lost::Float64 = 0.0
    sn_energy_lost::Float64 = 0.0
end

# A run and a point in it: how many snapshots `run!` had written, and the step. Both, since a
# state edited between two calls of `run!` is written again at the same step, and a file that
# the user writes with `write_vtk` does not count.
const RunPoint = @NamedTuple{id::String, count::Int, step::Int}

# The run a simulation belongs to: its ID, how many snapshots `run!` has written for it, the
# highest step at which it wrote a file, since a user may set `sim.step` back, and the runs it descends from through checkpoints, each at the point where it was left. They say
# which files of a folder hold its past.
mutable struct RunRecord
    id::String
    written::Int
    step::Int
    history::Vector{RunPoint}
    clock::Float64          # the clock of a single-precision run, and the part of the time
    clock_low::Float64      # that it cannot hold (`_advance_clock!`)
end
RunRecord() = RunRecord(_new_run_id(), 0, 0, RunPoint[], 0.0, 0.0)

const _RUN_COUNT = Threads.Atomic{Int}(0)

# The time in UTC, so that IDs sort by it and mean the same on every machine, and a hash that
# separates runs that start in the same second, as the jobs of an array do. It takes nothing
# from the random generator, which would change a user's seeded initial conditions. All
# characters may stand in a file name.
_new_run_id() = string(Dates.format(Dates.now(Dates.UTC), "yyyymmdd\\THHMMSS\\Z"), "-", _new_hash())
function _new_hash()
    h = hash((gethostname(), getpid(), time_ns(), Threads.atomic_add!(_RUN_COUNT, 1)))
    return uppercase(string(h % UInt32; base=16, pad=8))
end

"""
    run_id(sim) -> String

The unique ID of the run that `sim` belongs to, such as `20261227T031522Z-3F9A1C07`: the time
in UTC at which the simulation was built, and a suffix that separates runs started in the same
second. [`load_checkpoint!`](@ref) starts another run, with an ID of its own. A copy of a
simulation, by `deepcopy` or `on_backend`, keeps the ID.

Every snapshot, particle table and checkpoint holds the ID of its run, and [`run!`](@ref) and
[`save_checkpoint`](@ref) put it in the names of the files that they set aside. Use it to name
your own output, or to find which run a file came from.
"""
run_id(sim) = sim.run.id

"""
    reset_diagnostics!(sim) -> Diagnostics

Zero the counters in `sim.diag`. Useful when timing or scoring a phase of a run
separately from the transient that preceded it.
"""
function reset_diagnostics!(sim)
    d, zero_d = sim.diag, Diagnostics()
    for name in fieldnames(Diagnostics)       # every counter, so a new one needs no edit here
        setfield!(d, name, getfield(zero_d, name))
    end
    return d
end

@inline function _record!(d::Diagnostics, s::SourceStats)
    d.newton_cells += s.cells
    d.newton_iterations += s.newton_iterations
    d.newton_max = max(d.newton_max, s.max_newton)
    d.newton_failures += s.failures
    return d
end

@inline function _record!(d::Diagnostics, s::ChemStepStats)
    d.chem_cells += s.cells
    d.chem_steps += s.steps
    d.chem_max = max(d.chem_max, s.max_steps)
    d.chem_failures += s.failures
    return d
end

@inline function _record!(d::Diagnostics, s::CoolStepStats)
    d.cool_cells += s.cells
    d.cool_steps += s.steps
    d.cool_max = max(d.cool_max, s.max_steps)
    d.cool_failures += s.failures
    d.floors_hydro += s.repairs
    return d
end

function Base.show(io::IO, d::Diagnostics)
    print(io, "Diagnostics(steps = ", d.steps)
    d.rad_substeps > 0 && print(io, ", rad_substeps = ", d.rad_substeps)
    print(io, ", floors = ", d.floors_hydro, " gas / ", d.floors_rad, " rad")
    d.floors_scalar > 0 && print(io, " / ", d.floors_scalar, " scalar")
    d.dual_energy_cells > 0 && print(io, ", dual energy = ", d.dual_energy_cells, " cells")
    if d.newton_cells > 0
        @printf(io, ", newton = %.2f mean / %d max", d.newton_iterations / d.newton_cells,
                d.newton_max)
        d.newton_failures > 0 && print(io, ", ", d.newton_failures, " FAILURES")
    end
    if d.chem_cells > 0
        @printf(io, ", chemistry = %.2f mean / %d max", d.chem_steps / d.chem_cells, d.chem_max)
        d.chem_failures > 0 && print(io, ", ", d.chem_failures, " FAILURES")
    end
    if d.cool_cells > 0
        @printf(io, ", cooling = %.2f mean / %d max", d.cool_steps / d.cool_cells, d.cool_max)
        d.cool_failures > 0 && print(io, ", ", d.cool_failures, " FAILURES")
    end
    d.gravity_solves > 0 &&
        @printf(io, ", gravity = %d solves / %.1f cycles", d.gravity_solves,
                d.gravity_cycles / d.gravity_solves)
    d.particles_lost > 0 &&
        @printf(io, ", particles lost = %d (mass %.6g)", d.particles_lost, d.particle_mass_lost)
    d.mass_accreted > 0 && @printf(io, ", mass accreted = %.6g", d.mass_accreted)
    d.sinks_formed > 0 && print(io, ", sinks formed = ", d.sinks_formed)
    d.supernovae > 0 && print(io, ", supernovae = ", d.supernovae)
    print(io, ")")
end

"""
    SourceOrder

Which half of the Strang-split source step is running: `SourceForward` before
the advance, `SourceReverse` after it.

The order matters only when several source terms are applied in sequence and do
not commute -- reversing the sequence on the second half-step is what keeps the
pair second order. A single source term can ignore it.

Quokka's `enum class SourceOrder { forward, reverse }`.
"""
@enum SourceOrder SourceForward SourceReverse

"""
    SourceForward

The [`SourceOrder`](@ref) of the source half-step before the advance: a `strang_sources`
function that applies several terms applies them in their order.
"""
SourceForward

"""
    SourceReverse

The [`SourceOrder`](@ref) of the source half-step after the advance: a `strang_sources`
function that applies several terms applies them in the reverse of their order, which
keeps the pair of half-steps second order in time.
"""
SourceReverse

"""
    CellSource(f)

A user source that changes each cell from its own state alone, given as the
`strang_sources` of [`Simulation`](@ref): `f(u, x, y, z, t, dt, order) -> u_new`,
where `u` is the cell's conserved gas state as a tuple, `(rho, mx, my, mz, E, rho X_1,
...)`, `NHYDRO + nscalars` numbers (with MHD `E` holds the field's energy too),
`(x, y, z)` the cell's centre, `t` the time of the half step's end that touches the
advance (`sim.t` before the advance, `sim.t + dt_step` after it: the two half steps
together are the trapezoid rule), `dt` the half step's length and `order` its
[`SourceOrder`](@ref), as a function `strang_sources` receives them. It returns the
new state, a tuple of the same length, whose type inference can tell. The simulation
applies it to every interior cell, for half a step before the advance and half after
it, as it calls a function `strang_sources`.

`f` must be pure: it may read the numbers it captures, but must not change anything,
because the cells are called in any order and at the same time, on many threads and,
on the CPU, several cells to a vector instruction.

It is the form a device can run: `f` is called inside a cell kernel
([`launch!`](@ref)), so it runs wherever the simulation runs, a GPU after
[`on_backend`](@ref) included. A function `f(sim, t, dt, order)` instead loops over
the cells itself, on the host, so a simulation on a device refuses it. On a device `f`
must be isbits (a function, or a callable struct or closure holding only numbers and
tuples: an array it needs goes to the device by other means) and compile for the
device (no allocation, no strings, no exceptions). A transcendental function (`exp`,
`sin`) is the device's own there and may differ from the CPU's by an ulp.

```julia
# a uniform field along -z, as a momentum and energy kick (gz = 1)
kick(u, x, y, z, t, dt, order) = (u[1], u[2], u[3], u[4] - u[1] * dt,
                                  u[5] - u[4] * dt + u[1] * dt^2 / 2)
Simulation(n = (64, 64, 64), strang_sources = CellSource(kick))
```

What a cell needs beyond its own state (a gradient, a sum over the box) does not fit
this form; that is the function form's job, on the CPU.
"""
struct CellSource{F}
    f::F
end

# The rows `f` returns, checked once when the simulation is built, by inference, or, where
# inference does not give the length, by calling it once on a state of ones: a kernel
# cannot report the mismatch. A `Union` of return types is refused, since its length can
# depend on the cell.
function _check_cell_source(src::CellSource, nvar::Int, ::Type{T}) where {T}
    R = Base.promote_op(src.f, NTuple{nvar,T}, T, T, T, T, T, SourceOrder)
    R isa Union && throw(ArgumentError(
        "CellSource: f returns a Union of types ($R), whose length may depend on the cell; " *
        "return one tuple type"))
    m = _returned_rows(R)
    if m === nothing
        v = try
            src.f(ntuple(_ -> one(T), nvar), zero(T), zero(T), zero(T), zero(T), zero(T),
                  SourceForward)
        catch err
            throw(ArgumentError("CellSource: the length of what f returns could not be checked: " *
                                "inference does not give it, and f threw $(typeof(err)) on a " *
                                "state of ones; return a tuple whose type inference can tell"))
        end
        m = length(v)
    end
    m == nvar ||
        throw(DimensionMismatch("CellSource returns $m components but the state has $nvar"))
    return nothing
end

_returned_rows(R) = !(R isa DataType) ? nothing :
                    R <: Tuple && !Base.isvatuple(R) ? fieldcount(R) :
                    R <: SVec ? R.parameters[1] : nothing

# The user's source on one cell, a kernel for `launch!`: the state loaded, the function
# called, the result stored.
@inline function _cell_source!(i, j, k, U::AbstractArray{T,4}, f::F, g, t, dt, order,
                               nv::Val{N}) where {T,F,N}
    u = _load_rows(U, nv, i, j, k)
    x, y, z = cellcenter(g, i, j, k)
    v = f(u, x, y, z, t, dt, order)
    _store_rows!(U, ntuple(n -> T(v[n]), nv), i, j, k)    # checked: a short `v` throws
    return nothing
end

# The user's sources: a function of the simulation is called, a `CellSource` launched
# over the interior on the simulation's backend.
@inline _user_source!(f, sim, t, dt, order) = (f(sim, t, dt, order); nothing)
@inline function _user_source!(src::CellSource, sim, t, dt, order)
    launch!(sim.hw.backend, interior_box(sim.grid), _cell_source!, sim.U, src.f, sim.grid, t,
            dt, order, Val(NHYDRO + sim.nscalars))
    return nothing
end

"""
    HydroWorkspace{T}

Scratch arrays for the hydrodynamic sweeps. Allocated once per simulation.

`backend` is the [`AbstractBackend`](@ref) the sweeps launch their cell kernels
on, [`CPUThreads`](@ref) unless the constructor's `backend` keyword says
otherwise; it is the one field that may be changed after construction, which is
how the tests run a whole simulation's hydrodynamic passes through
[`KABackend`](@ref). Any backend but `CPUThreads` runs the sweep as one whole-grid
box, never tiled. The arrays are of type `A`: `Array` on the CPU, a device array
after [`on_backend`](@ref). `C` and `CD` are the types of the shock-flattening
coefficients `chi` and `chid`: `Nothing` without flattening, arrays on the same device as `A` with it.
"""
mutable struct HydroWorkspace{T<:AbstractFloat,A<:AbstractArray{T,4},K<:AbstractFloat,W<:AbstractArray{K,4},
                              C<:Union{Nothing,AbstractArray{K,3}},CD<:Union{Nothing,AbstractArray{K,4}},
                              DW<:Union{Nothing,DualWorkspace}}
    const prim::W
    const qL::W
    const qR::W
    const flux::W
    const dU::A
    const U0::A                                  # the stages before the last (`advance_hydro!`)
    const tiling::Union{Nothing,HydroTiles{K}}   # `nothing`: one whole-grid box
    backend::AbstractBackend
    const chi::C                                 # shock flattening: the coefficient of each cell
    const chid::CD                               # ... and along each direction
    const dual::DW                               # the entropy of a `DualEnergy`
end

function HydroWorkspace(g::CartesianGrid{T}, nvar::Integer=NHYDRO;
                        tile::Union{Nothing,NTuple{3,Int}}=nothing,
                        backend::AbstractBackend=CPUThreads(), flattening::Bool=false,
                        dual::Union{Nothing,DualWorkspace}=nothing,
                        flux_precision::Type{K}=T) where {T,K<:AbstractFloat}
    sweep() = zeros(K, nvar, g.dims...)
    HydroWorkspace(sweep(), sweep(), sweep(), sweep(), allocate(g, nvar), allocate(g, nvar),
                   tile === nothing ? nothing : HydroTiles(g, nvar, tile, K), backend,
                   flattening ? ones(K, g.dims...) : nothing, flattening ? ones(K, 3, g.dims...) : nothing, dual)
end

# The precision of the sweeps, that of the primitive state (`Simulation(flux_precision)`).
_flux_precision(::HydroWorkspace{T,A,K}) where {T,A,K} = K

# Whether this workspace's sweeps run tiled with `reconstruction`.
_uses_tiles(hw::HydroWorkspace, recon::AbstractReconstruction) =
    _uses_tiles(hw.tiling, recon, hw.backend)

"""
    RadiationWorkspace{T,A}

Scratch arrays for the radiation sweeps and the IMEX stages.

`chat` is the odd one out: it is `(ngroups, i, j, k)` rather than
`(nradvars, i, j, k)`, and it holds the local reduced speed of light rather than
a state (see [`update_chat!`](@ref)). It is filled with the constant
`phys.chat` when the simulation is built, so a run with the default
[`ConstantChat`](@ref) limiter reads exactly the number it always did and never
writes to it again.
"""
struct RadiationWorkspace{T<:AbstractFloat,A<:AbstractArray{T,4}}
    prim::A
    qL::A
    qR::A
    flux::A
    dR::A
    Rtmp::A
    Utmp::A
    chat::A
    chiF::A
end

# The scratch where `backend` runs.
_workspace_to(backend::AbstractBackend, rw::RadiationWorkspace) =
    RadiationWorkspace(ntuple(i -> to_backend(backend, getfield(rw, i)),
                              Val(fieldcount(RadiationWorkspace)))...)

function RadiationWorkspace(g::CartesianGrid{T}, nrad::Integer=NRAD,
                            ng::Integer=nrad ÷ NRAD, nvar_gas::Integer=NHYDRO) where {T}
    RadiationWorkspace(allocate(g, nrad), allocate(g, nrad), allocate(g, nrad),
                       allocate(g, nrad), allocate(g, nrad), allocate(g, nrad),
                       allocate(g, nvar_gas), allocate(g, ng), allocate(g, ng))
end

"""
    Simulation(; n, xlo = (0,0,0), xhi = (1,1,1), kwargs...)

A three-dimensional (radiation-)hydrodynamics simulation.

# Grid
  - `n`   : interior cell counts, `(nx, ny, nz)` or a single integer. A
    direction with `n[d] == 1` is degenerate and is skipped entirely, so a 1D
    problem is `n = (256, 1, 1)`.
  - `xlo`, `xhi` : domain corners.

# Physics
  - `eos = IdealGas()`  : equation of state.
  - `radiation = nothing` : a [`RadiationPhysics`](@ref) to enable the
    two-moment radiation module.
  - `hydro = true` : evolve the Euler equations. Set to `false` for static
    radiation tests; this also freezes the gas momentum in the coupling. With
    `gravity` the frozen gas still gravitates (it is in the Poisson source) but is
    not kicked; a pure N-body run is `hydro = false` with zero gas density, which
    no floor raises (the gas floors act only with `hydro = true`).
  - `source = nothing` : callable `source(x, y, z, t)` returning a *radiation*
    energy source density (energy per volume per time), applied inside the
    implicit coupling. For anything else -- a non-uniform external field --
    use `strang_sources`; the gas's own gravity is `gravity`, a uniform field
    `external_gravity`, radiative cooling `cooling`, and turbulence driving
    `turbulence`.
  - `strang_sources = nothing` : callable `f(sim, t, dt, order)` applied at
    `dt/2` before the advance and `dt/2` after it, mutating `sim.U` and `sim.R`
    in place. See [`SourceOrder`](@ref). Or a [`CellSource`](@ref), a function of
    one cell's state that the simulation applies to every cell, which runs on a
    device too.
  - `cooling = nothing` : a [`Cooling`](@ref) to cool and heat the gas, for half a
    step before the advance and half after it, around the user's `strang_sources`
    (before them on the way out, after them on the way back). Needs `hydro = true`
    and `T = Float64`, and is refused with `chemistry`, whose network carries its own
    heating and cooling.
  - `turbulence = nothing` : a [`TurbulentDriving`](@ref) to stir the gas with a
    stochastic acceleration field towards a velocity dispersion, for half a step
    before the advance and half after it, after the `cooling` on the way out and
    before it on the way back (Quokka's order). Needs `hydro = true`, and the active
    directions to be the leading ones. Its state is `sim.turbulence`, a
    [`TurbulenceDriver`](@ref).
  - `gravity = nothing` : a [`SelfGravity`](@ref) to add the gas's own gravity:
    the potential of `lap phi = 4 pi G rho`, solved on this grid with boundaries
    chosen from `boundaries`, and half-step kicks of `-rho grad phi` before and
    after the advance, outside `strang_sources`. Needs `hydro = true`, or
    particles.
  - `external_gravity = nothing` : a uniform gravitational acceleration
    `(gx, gy, gz)`, kicked with the same half steps and the same momentum and
    energy update as `gravity`, and added to its `-grad phi` when both are set;
    gravitating particles feel it too. A component along an inactive direction
    must be zero. Needs `hydro = true`, or `gravity` and particles.
  - `particles = ()` : a tuple of particle types ([`AbstractParticleType`](@ref)),
    such as `(Gravitating(),)`. Each becomes a [`ParticleSet`](@ref),
    `sim.particles.<name>`, empty until [`add_particles!`](@ref). A
    [`Gravitating`](@ref) or [`Sink`](@ref) type needs `gravity`;
    its particles add their mass to the Poisson source, are kicked with the gas
    and drift over the advance (kick-drift-kick), and follow the hydrodynamic
    boundaries, which must then be [`Periodic`](@ref), [`Outflow`](@ref) or
    [`Reflecting`](@ref) (see [`apply_particle_boundaries!`](@ref)). The step is
    limited by `cfl_particles` (below). Sinks also accrete the gas and form
    from it after the drift; they need a 3D simulation with `hydro = true`, and
    at most one type may have them.
  - `floors = Floors()` : positivity floors.
  - `nscalars = 0` : number of passive mass scalars, stored as the conserved
    `rho * X_s` in rows `NHYDRO + 1 : NHYDRO + nscalars` of `sim.U` (see
    [`scalar_index`](@ref)) and set from the key `X` of
    [`set_initial_conditions!`](@ref). With the default, the state is exactly
    the five hydro variables.
  - `mhd = false` : evolve the magnetic field, with constrained transport. The
    field is `sim.B`, a [`MagneticField`](@ref) of face-centred components, set
    by the keys `bx`, `by`, `bz` or the `vector_potential` of
    [`set_initial_conditions!`](@ref), and its energy is part of the total
    energy in `sim.U`. Only [`Periodic`](@ref) and [`Outflow`](@ref) boundaries
    are supported with it; any other is an `ArgumentError`.
  - `boris = nothing` : with `mhd = true`, a Boris correction, [`GlobalBoris`](@ref),
    [`AdaptiveBoris`](@ref) or [`RempelBoris`](@ref): an extra inertia `rho_A`, frozen
    within each step, that slows the waves where the field is strong and the gas
    light; the step then comes from the scalar bound of the correction. Gravity, self
    or external, `strang_sources` and the radiation force act on the gas through its
    extra inertia: their momentum goes to `(rho + rho_A) u`, so a corrected cell is
    accelerated by `1/gamma_A` of the force per mass, as by the pressure and the
    Lorentz force. Chemistry runs too; it moves no momentum.
  - `dual_energy = nothing` : a [`DualEnergy`](@ref) to evolve a modified entropy beside
    the total energy, and take the internal energy from it where the total energy cannot
    give it: cold gas in highly supersonic motion or a strong field. Needs
    `hydro = true`, and works with everything else but a `flux_precision` narrower
    than `T`. The rows of `sim.U`, boundary states
    and `CellSource`s are as without it.
  - `reconstruct_eint = false` : with `mhd = true`, reconstruct the specific internal
    energy instead of the pressure and take the face pressure from it, as Quokka does
    by default. It damps a grid-scale checkerboard at a strong unresolved contact that
    the pressure reconstruction leaves undamped, at the price of not keeping a
    perturbed contact at rest.
  - `flattening = false` : shock flattening of the reconstructed gas states (Miller &
    Colella 2002), as Quokka always applies it; see [`flattening_coefficients!`](@ref).
    A cell in a converging flow across a strong, steep pressure jump falls back toward
    first order. It keeps PPM and PLM positive where a light, corrected gas meets a dense
    one across a cell, and makes them agree with Quokka. No effect with PCM.
  - `chemistry = nothing` : a [`Photochemistry`](@ref) to evolve a chemical
    network, with its ionizing photons, inside every radiation substep. It sets
    `nscalars` to the number of species (an explicit `nscalars` must equal it)
    and needs radiation with the default [`ConstantChat`](@ref) limiter,
    `beta_order = 0` and zero thermal opacity in every group (the coupling would
    take the gas temperature from the constant-mu equation of state, which
    ignores the species), and an `eos` with
    `adiabatic_index(eos) == 5/3`, or the constructor throws an `ArgumentError`.
    One chemistry workspace is built per row of cells, `n[2] * n[3]` of them.
    The species scalars are renormalised to add up to `rho` at the start of
    every radiation advance, in every hydrodynamic right-hand side and at the end
    of every step (see [`enforce_scalar_floors!`](@ref)).

# Numerics
  - `reconstruction = PPM()` : [`PCM`](@ref), [`PLM`](@ref) or [`PPM`](@ref).
  - `radiation_reconstruction = reconstruction` : reconstruction for the
    radiation moments. "PPM hydro with PLM radiation" is a standard pairing:
    the M1 system is stiffer and the extra order buys less there. The
    ghost-cell width is taken from whichever needs more.
  - `riemann = HLLC()` : interface flux solver, [`HLLC`](@ref) or [`LLF`](@ref);
    with `mhd = true` an MHD solver, [`HLLD`](@ref) (the default), [`HLLMHD`](@ref) or [`LLFMHD`](@ref).
  - `integrator = SSPRK2()`  : explicit integrator for the hydro subsystem.
  - `boundaries = Boundaries(Outflow())`, `radiation_boundaries = boundaries`.
  - `cfl = 0.3D` on cubic cells, `D` the number of active directions (0.9 in 3D, 0.6 in 2D,
    0.3 in 1D), and `0.3 sum(1/dx_d) / max(1/dx_d)` on others,
    `cfl_radiation = 0.3`, `cfl_particles = 0.5` (Quokka's `particle_cfl`: no moving
    particle crosses more than that fraction of the smallest cell in a step). `cfl` bounds
    the sum over directions of `(|v_d| + c_s) dt / dx_d` ([`Honghu.hydro_timestep`](@ref)),
    so the default is 0.3 in the direction of the smallest cells for slow gas; PPM with
    SSP-RK2 is unstable in gas at rest where one direction carries 0.9. The step is chosen
    before the first half-kick of `gravity`, `external_gravity` or `strang_sources`, which
    can raise the speeds: where a kick in one step is not small against the signal speed,
    pass a smaller `cfl`.
    With a Boris correction `cfl` defaults to `0.9/D`, `D` the
    number of active directions: its step is the scalar bound `C h / max S`, whose directional
    Courant sum reaches `D C`, and HLLD with SSP-RK2 grows a grid checkerboard above a sum of 1.
  - `max_radiation_substeps = 10` : if the hydro step would need more radiation
    substeps than this, the hydro step is shortened instead.

# Precision
  - `T = Float64` : the precision of the whole run. `T = Float32` runs the hydrodynamics in
    single precision, 13 times as fast on an NVIDIA RTX PRO 6000 Blackwell, which has few
    double-precision units. The state then holds seven digits: a perturbation well above
    `1e-6` of the background, and a conservation of mass and energy to about `1e-7` with
    SSP-RK2, and to `3e-9` per step with SSP-RK3.
  - `flux_precision = T` : the precision of the primitive state, the reconstruction and the
    Riemann solves. `flux_precision = Float32` with `T = Float64` keeps the conserved
    state, its update, the time and the sources in double precision, so mass, momentum and
    energy are conserved as in a run in `Float64`, at 5 times its speed on that GPU. For
    hydrodynamics without `mhd` and `dual_energy`. The Hydrodynamics page, "Precision",
    says what each costs in accuracy.

# Parallel performance
  - `tile = :auto` : a tuple `(b1, b2, b3)` makes the hydrodynamic sweeps run
    one box of cells at a time, with the interface states and fluxes of a box in
    a per-task scratch array that stays in cache, instead of three passes over
    whole-grid arrays. A sweep along `d` takes the whole interior along `d` and
    blocks of `b_e` cells along each other direction `e`. `nothing` gives the
    untiled sweep, which is also what a reconstruction other than `PCM`, `PLM`
    or `PPM` always gets. `:auto` is [`DEFAULT_TILE`](@ref) with
    [`TILE_MIN_THREADS`](@ref) threads or more, if the sweep along every active
    direction has at least one box per thread, and `nothing` otherwise; on Apple
    Silicon, where tiling was measured slower at every thread count, it is
    always `nothing`. The answer
    is the same to the bit whatever `tile` is: it changes speed only. On a
    machine with different caches another tile may be faster, and
    `test/benchmarks_parallel.jl --tile=a,b,c` measures one.
  - `flush_subnormals = true` : [`step!`](@ref) runs with subnormal numbers
    flushed to zero, on the calling thread and on every task it spawns, and
    restores the caller's mode on return. A blast or a shock spreads values
    such as `1e-200` ahead of itself, physically zero, and their products in
    the Riemann solvers underflow into the subnormal range, which x86 CPUs
    handle in microcode: a 64^3 MHD blast ran 1.4 times slower without the
    flush. The answer changes only where a result would have been subnormal.

# Example
```julia
sim = Simulation(n = (128, 128, 1), xhi = (1.0, 1.0, 1.0),
                 eos = IdealGas(gamma = 1.4),
                 boundaries = Boundaries(Periodic()))
set_initial_conditions!(sim) do x, y, z
    (rho = 1.0, vx = 0.0, p = 1.0)
end
run!(sim, tmax = 0.5)
```
"""
mutable struct Simulation{T,E<:AbstractEOS,RP,RC<:AbstractReconstruction,
                          RR<:AbstractReconstruction,RS<:AbstractRiemannSolver,
                          IN<:AbstractIntegrator,BH,BR,SRC,SS,CO,TU,CH,DE,RW,CW,MB,MW,BO,GW,GE,PS<:NamedTuple,SW,
                          A<:AbstractArray{T,4},HW<:HydroWorkspace{T,A}}
    const grid::CartesianGrid{T}
    const eos::E
    const radiation::RP
    const reconstruction::RC
    const radiation_reconstruction::RR
    const riemann::RS
    const integrator::IN
    const boundaries::BH
    const radiation_boundaries::BR
    const source::SRC
    const strang_sources::SS
    const cooling::CO
    const turbulence::TU
    const chemistry::CH
    const dual_energy::DE
    const floors::Floors{T}
    const cfl::T
    const cfl_radiation::T
    const cfl_particles::T
    const max_radiation_substeps::Int
    const hydro_enabled::Bool
    const nscalars::Int
    const U::A
    const R::A
    const B::MB
    const hw::HW
    const rw::RW
    const cw::CW
    const mw::MW
    const boris::BO
    const gw::GW
    const external_gravity::GE
    const particles::PS
    const sw::SW
    const diag::Diagnostics
    const flush_subnormals::Bool
    const run::RunRecord
    t::T
    dt::T
    step::Int
end

function Simulation(; n, xlo=(0.0, 0.0, 0.0), xhi=(1.0, 1.0, 1.0),
                    eos::AbstractEOS=IdealGas(),
                    radiation=nothing,
                    hydro::Bool=true,
                    source=nothing,
                    strang_sources=nothing,
                    cooling=nothing,
                    turbulence=nothing,
                    floors::Floors=Floors(),
                    reconstruction::AbstractReconstruction=PPM(),
                    radiation_reconstruction::AbstractReconstruction=reconstruction,
                    mhd::Bool=false,
                    riemann::AbstractRiemannSolver=mhd ? HLLD() : HLLC(),
                    integrator::AbstractIntegrator=SSPRK2(),
                    boundaries::Boundaries=Boundaries(Outflow()),
                    radiation_boundaries::Boundaries=boundaries,
                    cfl=nothing, cfl_radiation=0.3, cfl_particles=0.5,
                    max_radiation_substeps::Integer=10,
                    nscalars::Integer=0,
                    chemistry=nothing,
                    dual_energy::Union{Nothing,DualEnergy}=nothing,
                    boris::Union{Nothing,AbstractBorisCorrection}=nothing,
                    reconstruct_eint::Bool=false,
                    flattening::Bool=false,
                    gravity=nothing,
                    external_gravity=nothing,
                    particles::Tuple=(),
                    tile::Union{Symbol,Nothing,NTuple{3,Int}}=:auto,
                    flush_subnormals::Bool=true,
                    T::Type{<:AbstractFloat}=Float64,
                    flux_precision::Type{<:AbstractFloat}=T)
    for pt in particles
        pt isa AbstractParticleType ||
            throw(ArgumentError("`particles` must be a tuple of particle types, such as " *
                                "(Gravitating(),), got $(typeof(pt))"))
    end
    pnames = map(pt -> pt.name, particles)
    allunique(pnames) || throw(ArgumentError("two particle types share a name: $pnames"))
    hydro || radiation !== nothing || !isempty(particles) ||
        throw(ArgumentError("nothing to evolve: enable hydro, radiation, particles, or a combination"))
    nscalars >= 0 || throw(ArgumentError("nscalars must be non-negative, got $nscalars"))
    chemistry === nothing || _check_chemistry(chemistry, radiation, eos, nscalars, T)
    cooling === nothing || _check_cooling(cooling, hydro, chemistry, T)
    turbulence === nothing || turbulence isa TurbulentDriving ||
        throw(ArgumentError("`turbulence` must be a TurbulentDriving, got $(typeof(turbulence))"))
    turbulence === nothing || hydro ||
        throw(ArgumentError("turbulence driving acts on the gas: it needs hydro = true"))
    radiation === nothing || has_constant_heat_capacity(eos) ||
        throw(ArgumentError("$(nameof(typeof(eos))) does not run with radiation: the matter-radiation " *
                            "coupling assumes a heat capacity independent of the temperature " *
                            "(has_constant_heat_capacity); use an IdealGas"))
    T === Float64 || !(eos isa TabulatedEOS) ||
        throw(ArgumentError("TabulatedEOS holds its table in Float64 and does not run with T = $T: " *
                            "use flux_precision = $T, which keeps the state in Float64"))
    eos = _eos_in(T, eos)
    mhd && check_mhd_boundaries(boundaries)
    gravity === nothing || gravity isa SelfGravity ||
        throw(ArgumentError("`gravity` must be a SelfGravity, got $(typeof(gravity))"))
    gravity !== nothing && !hydro && isempty(particles) &&
        throw(ArgumentError("self-gravity acts on the gas or on particles: it needs hydro = true or particles"))
    for pt in particles
        gravity === nothing && any(m -> m isa CICGravity, particle_physics(pt)) &&
            throw(ArgumentError("particle type $(nameof(typeof(pt))) (:$(pt.name)) gravitates, " *
                                "which needs `gravity`"))
    end
    mhd && !(reconstruction isa Union{PCM,PLM,PPM}) &&
        throw(ArgumentError("MHD needs PCM, PLM or PPM reconstruction, got " *
                            "$(nameof(typeof(reconstruction)))"))
    mhd == (riemann isa AbstractMHDRiemannSolver) ||
        throw(ArgumentError(mhd ? "mhd = true needs an MHD Riemann solver (HLLD, HLLMHD or LLFMHD), got " *
                                  "$(nameof(typeof(riemann)))" :
                            "$(nameof(typeof(riemann))) is an MHD Riemann solver: pass mhd = true"))
    boris === nothing ||
        _check_boris(boris, mhd)
    reconstruct_eint && !mhd &&
        throw(ArgumentError("reconstruct_eint is implemented for the MHD sweep only: pass mhd = true"))
    flux_precision === T || _check_flux_precision(flux_precision, T, hydro, mhd, dual_energy)
    dual_energy === nothing || hydro ||
        throw(ArgumentError("the dual energy formalism is a part of the hydrodynamic step: it " *
                            "needs hydro = true"))
    nscalars = chemistry === nothing ? Int(nscalars) : nspecies(chemistry.network)
    # MHD solves Riemann problems `mhd_riemann_ghosts` rows into the ghosts, and the
    # carbuncle input of the outermost reads one cell further.
    # Flattening reads the pressure two cells beyond the coefficients it uses, which reach one cell
    # beyond the reconstructed ones; with PCM it changes nothing and is skipped.
    flattening = flattening && !(reconstruction isa PCM)
    ng = max(required_ghosts(reconstruction),
             radiation === nothing ? 0 : required_ghosts(radiation_reconstruction),
             mhd ? mhd_riemann_ghosts(reconstruction) + 1 : 0,
             !flattening ? 0 : mhd ? mhd_riemann_ghosts(reconstruction) + 3 : 4)
    grid = CartesianGrid(; n, xlo, xhi, nghost=ng, T)
    nvar = NHYDRO + nscalars
    strang_sources isa CellSource && _check_cell_source(strang_sources, nvar, T)
    U = allocate(grid, nvar)
    nrad = radiation === nothing ? 0 : nradvars(radiation)
    Rarr = radiation === nothing ? Array{T,4}(undef, 0, 0, 0, 0) : allocate(grid, nrad)
    rw = radiation === nothing ? nothing :
         RadiationWorkspace(grid, nrad, ngroups(radiation), nvar)
    # The limiter only ever raises `chat` above this floor, and `ConstantChat`
    # leaves it here for the whole run.
    rw === nothing || fill!(rw.chat, T(radiation.chat))
    fl = Floors(T(floors.rho), T(floors.pressure), T(floors.erad))
    # One chemistry workspace per interior row, so that each row of the threaded
    # loop in `chemistry_step!` has one to itself.
    cw = chemistry === nothing ? nothing :
         chem_row_workspaces(chemistry, T, grid.n[2] * grid.n[3])
    # The ideal step sums the signal speeds over the directions (`hydro_timestep`). The default
    # gives 0.3 to the direction of the smallest cells in gas at rest, which on cubic cells is
    # a sum of 0.3D: PPM with SSP-RK2 is unstable where one direction carries 0.9. The Boris
    # step takes one speed (`boris_timestep`), so a directional sum of 0.9 is 0.9/D.
    if cfl === nothing
        inv_dx = map((a, dx) -> a ? 1 / dx : zero(1 / dx), grid.active, grid.dx)
        cfl = boris === nothing ? 0.3 * sum(inv_dx) / maximum(inv_dx) : 0.9 / count(grid.active)
    end
    B = mhd ? MagneticField(grid) : nothing
    mw = mhd ? MHDWorkspace(grid, B, boris; eint=reconstruct_eint) : nothing
    # the MHD sweep is untiled: its faces reach into the ghost rows across it
    mhd && (tile = nothing)
    psets = NamedTuple{pnames}(map(pt -> ParticleSet(pt, T, radiation === nothing ? 0 :
                                                              ngroups(radiation)), particles))
    any(_moves, values(psets)) && _check_particle_boundaries(boundaries, grid)
    _check_sinks(particles, grid, hydro, boundaries)
    _check_supernovae(particles, grid, hydro, boris, T)
    sw = any(_has_sinks, particles) ? SinkWorkspace(grid, boundaries) : nothing
    gext = external_gravity === nothing ? nothing :
           _check_external_gravity(external_gravity, hydro || (gravity !== nothing && !isempty(particles)), grid)
    gw = gravity === nothing ? nothing :
         GravityWorkspace(gravity, grid, boundaries; gas=hydro,
                          particles=any(_deposits, values(psets)))
    Simulation(grid, eos, radiation, reconstruction, radiation_reconstruction,
               riemann, integrator, boundaries,
               radiation_boundaries, source, strang_sources, cooling,
               turbulence === nothing ? nothing : TurbulenceDriver(turbulence, grid), chemistry,
               dual_energy === nothing ? nothing : DualEnergy{T}(dual_energy.eta), fl, T(cfl),
               T(cfl_radiation), T(cfl_particles), Int(max_radiation_substeps), hydro, Int(nscalars), U, Rarr, B,
               HydroWorkspace(grid, nvar; tile=hydro ? _resolve_tile(tile, grid) : nothing, flattening, flux_precision,
                              dual=dual_energy === nothing ? nothing : DualWorkspace(grid, boundaries, nstages(integrator))), rw, cw, mw, boris, gw, gext, psets, sw, Diagnostics(), flush_subnormals, RunRecord(), zero(T), zero(T), 0)
end

# What sweeps in a lower precision than the state need: hydrodynamics alone, whose fluxes are
# the only thing the state takes from them.
function _check_flux_precision(K, T, hydro, mhd, dual_energy)
    precision(K) < precision(T) ||
        throw(ArgumentError("flux_precision must not be wider than the state's T = $T, got $K"))
    hydro || throw(ArgumentError("flux_precision = $K is the precision of the hydrodynamic sweeps: it needs hydro = true"))
    mhd && throw(ArgumentError("flux_precision = $K is implemented for hydrodynamics, not for MHD: " *
                               "use T = $K for the whole run, or leave flux_precision out"))
    dual_energy === nothing ||
        throw(ArgumentError("flux_precision = $K does not run with DualEnergy, whose entropy is " *
                            "advected in the precision of the state: the internal energy is already " *
                            "taken from a state in $T"))
    return nothing
end

# A uniform external field as an `NTuple{3,T}`: three finite numbers, zero along an
# inactive direction, where no pressure gradient can balance it and the gas would only
# fall forever without a cell to fall into.
function _check_external_gravity(g, kicks::Bool, grid::CartesianGrid{T}) where {T}
    kicks || throw(ArgumentError("external_gravity acts on the gas, or on particles with " *
                                 "`gravity`: it needs hydro = true, or both"))
    (g isa Union{Tuple,AbstractVector} && length(g) == 3 && all(x -> x isa Real && isfinite(x), g)) ||
        throw(ArgumentError("external_gravity must be three finite numbers (gx, gy, gz), got $g"))
    for d in 1:3
        grid.active[d] || g[d] == 0 ||
            throw(ArgumentError("external_gravity has a component $(g[d]) along direction $d, " *
                                "which is inactive"))
    end
    return ntuple(d -> T(g[d]), 3)
end

# What the Boris correction needs: a magnetic field. Every momentum source is allowed, because
# each gives its impulse to (rho + rho_A) u: gravity and `strang_sources` (`_kick_cell!`,
# `_boris_source_cell!`) and the radiation force (`radiation_source_step!` with `rhoA`).
# Chemistry is allowed too: it moves no momentum (`Photochemistry` refuses `beta_order > 0`
# and a thermal opacity, so neither the burn nor the coupling pushes the gas), and it changes
# only the internal energy and the species, which the correction does not touch.
# `c_B0 = Inf` is allowed: it gives rho_A = 0, ideal MHD with the step of the correction.
function _check_boris(boris::AbstractBorisCorrection, mhd)
    mhd || throw(ArgumentError("the Boris correction needs mhd = true"))
    boris.c > 0 || throw(ArgumentError("the Boris correction needs c_B0 > 0, got $(boris.c)"))
    return nothing
end

# What cooling needs of the rest of the simulation: gas to cool, in double precision (the
# fast-log coordinates are Float64), and no chemistry, whose network carries its own
# heating and cooling, as Quokka refuses resampled cooling with photochemistry.
function _check_cooling(cooling, hydro, chemistry, ::Type{T}) where {T}
    cooling isa Cooling ||
        throw(ArgumentError("`cooling` must be a Cooling, got $(typeof(cooling))"))
    hydro || throw(ArgumentError("cooling acts on the gas: it needs hydro = true"))
    T === Float64 || throw(ArgumentError("cooling needs T = Float64, got $T"))
    chemistry === nothing ||
        throw(ArgumentError("cooling and chemistry together would count the heating and cooling " *
                            "of the gas twice: the network carries its own"))
    return nothing
end

# What a chemistry run needs of the rest of the simulation (see `Photochemistry`): the
# radiation to carry the photons, a limiter and a coupling that leave the band alone, and a
# mass scalar per species. Each is an error rather than a quiet wrong answer, because a
# run that breaks one of them is not slightly off, it is another problem.
function _check_chemistry(chem, radiation, eos, nscalars, ::Type{T}) where {T}
    chem isa Photochemistry ||
        throw(ArgumentError("`chemistry` must be a Photochemistry, got $(typeof(chem))"))
    net = chem.network
    nscalars in (0, nspecies(net)) ||
        throw(ArgumentError("chemistry carries one mass scalar per species ($(nspecies(net))), " *
                            "but nscalars = $nscalars"))
    # The network's temperature is `e / (3/2 k_B n)`, a monatomic gas. A different gamma
    # makes the hydro pressure `(gamma - 1) e` inconsistent with it.
    isapprox(adiabatic_index(eos), 5 / 3; rtol=1e-6) ||
        throw(ArgumentError("chemistry assumes a monatomic gas, adiabatic_index(eos) = 5/3, " *
                            "got $(adiabatic_index(eos))"))
    radiation === nothing &&
        throw(ArgumentError("chemistry needs radiation: pass `radiation = RadiationPhysics(...)`"))
    radiation.chat_limiter isa ConstantChat ||
        throw(ArgumentError("chemistry needs the standard reduced speed of light " *
                            "(chat_limiter = ConstantChat()): the stability bound of the " *
                            "other limiters has no photoabsorption term"))
    radiation.beta_order == 0 ||
        throw(ArgumentError("chemistry needs beta_order = 0: the momentum the absorbed " *
                            "photons deposit is not modelled"))
    for b in 1:nbands(net)
        gr = band_group(net, b)
        1 <= gr <= ngroups(radiation) ||
            throw(ArgumentError("band $b of the network reads radiation group $gr, but the " *
                                "simulation has $(ngroups(radiation))"))
    end
    # Every group, not only the band's: the matter-radiation coupling of any group with
    # opacity reads the gas temperature from the equation of state, `temperature(eos, ...)`,
    # at a constant mean molecular weight, which ignores the species. In ionized gas that
    # differs from the network's temperature by a factor of 2, so the coupling would heat
    # and cool the gas to the wrong temperature.
    kappa = group_opacities(radiation.opacity, radiation.groups, one(T), T(1e4))
    for gr in 1:ngroups(radiation)
        kappa[gr] == 0 ||
            throw(ArgumentError("the thermal opacity of group $gr must be zero while chemistry is " *
                                "on: the matter-radiation coupling takes the gas temperature from " *
                                "the constant-mu equation of state, which ignores the species and " *
                                "differs from the network's temperature by up to a factor of 2 in " *
                                "ionized gas, so only the network may change the gas energy"))
    end
    return nothing
end

"""
    has_radiation(sim)

Whether the radiation module is enabled (a compile-time property of the type).
"""
@inline has_radiation(::Simulation{T,E,RP}) where {T,E,RP} = RP !== Nothing

"""
    has_mhd(sim)

Whether the simulation evolves a magnetic field (a compile-time property of the
type): `sim.B` is then a [`MagneticField`](@ref), and `nothing` otherwise.
"""
@inline has_mhd(sim::Simulation) = sim.B !== nothing

"Whether the simulation runs with a Boris correction (`boris` set)."
@inline has_boris(sim::Simulation) = sim.boris !== nothing

"""
    nhydrovars(sim) -> Int

Length of the gas state vector, `NHYDRO + sim.nscalars`: the five hydro
variables followed by one conserved density `rho * X_s` per mass scalar. It is
the first dimension of `sim.U` and of the hydro scratch arrays.
"""
@inline nhydrovars(sim::Simulation) = NHYDRO + sim.nscalars

"Whether the simulation runs the dual energy formalism (`dual_energy` set)."
@inline has_dual_energy(sim::Simulation) = sim.dual_energy !== nothing

Base.eltype(::Simulation{T}) where {T} = T

function Base.show(io::IO, sim::Simulation{T}) where {T}
    g = sim.grid
    println(io, "Simulation{", T, "}")
    println(io, "  grid           : ", g.n, "  (", ndim(g), "D, ", g.ng, " ghost cells)")
    println(io, "  domain         : ", ntuple(d -> (g.xlo[d], g.xhi[d]), 3))
    println(io, "  eos            : ", sim.eos)
    println(io, "  reconstruction : ", sim.reconstruction,
            has_radiation(sim) && sim.radiation_reconstruction !== sim.reconstruction ?
            " (gas), $(sim.radiation_reconstruction) (radiation)" : "")
    println(io, "  riemann        : ", nameof(typeof(sim.riemann)))
    println(io, "  integrator     : ", sim.integrator)
    println(io, "  hydro          : ", sim.hydro_enabled, has_mhd(sim) ? " (MHD)" : "")
    if has_radiation(sim)
        r = sim.radiation
        println(io, "  radiation      : ", nameof(typeof(r.closure)), ", c = ", r.c,
                ", chat/c = ", r.chat / r.c, ", beta_order = ", r.beta_order)
        println(io, "  opacity        : ", r.opacity)
    else
        println(io, "  radiation      : disabled")
    end
    sim.cooling === nothing || println(io, "  cooling        : ", sim.cooling)
    sim.chemistry === nothing ||
        println(io, "  chemistry      : ", nameof(typeof(sim.chemistry.network)), ", ",
                nameof(typeof(sim.chemistry.solver)))
    sim.gw === nothing ||
        println(io, "  gravity        : G = ", sim.gw.params.G, ", ", sim.gw.kind, " boundaries, solver :",
                sim.gw.params.solver)
    sim.external_gravity === nothing ||
        println(io, "  external field : g = ", sim.external_gravity)
    for ps in values(sim.particles)
        println(io, "  particles      : ", ps)
    end
    print(io, "  t = ", sim.t, ", step = ", sim.step)
end

# --- initial conditions ------------------------------------------------------

@inline _field(nt::NamedTuple, ::Val{K}, default) where {K} =
    haskey(nt, K) ? getfield(nt, K) : default

# The conserved scalar densities `rho * X_s` of one cell. `X === nothing` is the
# key left out of the initial condition. The zeros are written rather than assumed
# so that setting the initial conditions a second time resets the scalars too.
function _set_scalars!(U::Array{T,4}, ns::Int, ::Nothing, rho, i, j, k) where {T}
    for s in 1:ns
        U[scalar_index(s), i, j, k] = zero(T)
    end
    return nothing
end

function _set_scalars!(U::Array{T,4}, ns::Int, X, rho, i, j, k) where {T}
    length(X) == ns ||
        throw(ArgumentError("initial condition gave $(length(X)) mass fractions `X` " *
                            "but the simulation has nscalars = $ns"))
    for s in 1:ns
        U[scalar_index(s), i, j, k] = rho * T(X[s])
    end
    return nothing
end

"""
    set_initial_conditions!(f, sim; vector_potential = nothing)

Fill the interior state from a callable `f(x, y, z)` that returns a `NamedTuple`
of primitive variables at the cell centre.

Recognised keys:

| key                | meaning                                | default |
|:-------------------|:---------------------------------------|:--------|
| `rho`              | mass density                           | required |
| `p` or `T`         | pressure, or gas temperature           | required (one of) |
| `vx`, `vy`, `vz`   | velocity                               | `0` |
| `Erad` or `Trad`   | radiation energy density, or radiation temperature | gas temperature |
| `Fx`, `Fy`, `Fz`   | radiation flux                         | `0` |
| `X`                | mass fractions of the passive scalars: a tuple or vector of `sim.nscalars` numbers | all `0`; with `chemistry`, [`initial_mass_fractions`](@ref) of the network |
| `bx`, `by`, `bz`   | magnetic field (`mhd = true` only)     | `0` |

With `mhd = true` the field is face-centred ([`MagneticField`](@ref)), and is set
before the cells: `f` is called at the centre of every face as well, and the face
normal to `d` takes `f`'s component `d` there. Its discrete divergence is then
exactly zero for any field whose component `b_d` does not vary along `d`, a
uniform field among them. Any other field should come from
`vector_potential = (x, y, z) -> (Ax, Ay, Az)`, whose discrete curl, from `A`
evaluated at the edge centres, is added to the faces: its divergence is zero to
round-off. The total energy of each cell then includes the magnetic energy of
the cell-centred field ([`magnetic_energy`](@ref)), so `p` is the gas pressure. A
field key or a `vector_potential` given to a simulation without MHD is an
`ArgumentError`.

Ghost cells are filled from the boundary conditions afterwards, so `f` is only
called on interior cells. `f` runs on the host, also for a simulation on a device
([`on_backend`](@ref)), whose state is then copied there.

The radiation keys are *totals*, whatever the group structure: `Erad` and the
fluxes are split over the frequency groups by the Planck spectrum at the
radiation temperature `Erad` implies, so a multigroup run starts in equilibrium
rather than with everything piled into group 1. A multigroup problem therefore
needs no group-aware initial condition of its own; a [`Fixed`](@ref) radiation
boundary still does, since nothing splits a boundary state.

`X` holds mass *fractions*, as the problem is posed; the state stores the
conserved density `rho * X_s`. Its length must be `sim.nscalars`, and a
different length is an `ArgumentError` rather than a scalar quietly left at
zero. Leaving `X` out sets every fraction to zero, which is also what a
`Simulation` without scalars wants.

With `chemistry`, `X` gives one mass fraction per species of the network, electrons
included, in the order of [`species_names`](@ref); leaving it out is an error
([`initial_mass_fractions`](@ref)). A `T` key then goes through the network's equation of
state, [`network_eint`](@ref) of the species the cell starts with, and not the
constant-`mu` one of `eos`, so the same `T` means the same energy that
[`gas_temperature`](@ref) reports back.

`Erad` defaults to `a_r T^4`, the radiation in equilibrium with the gas, which is
wrong for a photoionization problem: it puts a blackbody's energy in the band of
ionizing photons, where there should be none. A chemistry run must pass `Erad`
(usually a tiny value, or the radiation field it starts with) instead.

```julia
set_initial_conditions!(sim) do x, y, z
    x < 0.5 ? (rho = 1.0, p = 1.0) : (rho = 0.125, p = 0.1)
end
```
"""
function set_initial_conditions!(f::F, sim::Simulation{T};
                                 vector_potential=nothing) where {F,T}
    g = sim.grid
    # `f` is the user's and runs on the host: for a simulation on a device the state is
    # set in host arrays, which are then copied there.
    eos = _map_tables(_host_array, sim.eos)
    U = _host_array(sim.U)
    R = _host_array(sim.R)
    B = _host_field(sim.B)
    z0 = zero(T)
    ch = sim.chemistry
    if has_mhd(sim)
        # the faces first: the energy of each cell includes the field's
        _set_face_field!(f, B, vector_potential, g, sim.boundaries)
    elseif vector_potential !== nothing
        throw(ArgumentError("a vector_potential needs a simulation with mhd = true"))
    end
    # The species of one cell, for the network's equation of state under a `T` key.
    nsp = ch === nothing ? T[] : Vector{T}(undef, nspecies(ch.network))
    for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]
        x, y, z = cellcenter(g, i, j, k)
        s = f(x, y, z)
        has_mhd(sim) || !(haskey(s, :bx) || haskey(s, :by) || haskey(s, :bz)) ||
            throw(ArgumentError("the initial condition sets a magnetic field, but the " *
                                "simulation has mhd = false"))
        rho = T(_field(s, Val(:rho), NaN))
        isfinite(rho) || throw(ArgumentError("initial condition must provide `rho`"))
        X = _field(s, Val(:X), nothing)
        ch !== nothing && X === nothing && (X = initial_mass_fractions(ch.network, s))
        _set_scalars!(U, sim.nscalars, X, rho, i, j, k)
        p = T(_field(s, Val(:p), NaN))
        if !isfinite(p)
            tg = T(_field(s, Val(:T), NaN))
            isfinite(tg) || throw(ArgumentError("initial condition must provide `p` or `T`"))
            if ch === nothing
                p = pressure(eos, rho, eint_from_temperature(eos, rho, tg))
            else
                for q in 1:nspecies(ch.network)
                    nsp[q] = U[scalar_index(q), i, j, k] / species_mass(ch.network, q)
                end
                p = pressure(eos, rho, T(network_eint(ch.network, nsp, tg)))
            end
        end
        w = SVec(rho, T(_field(s, Val(:vx), z0)), T(_field(s, Val(:vy), z0)),
                 T(_field(s, Val(:vz), z0)), p)
        setstate!(U, prim2cons(eos, w), i, j, k)
        has_mhd(sim) && (U[IEGAS, i, j, k] += magnetic_energy(B, i, j, k))

        if has_radiation(sim)
            phys = sim.radiation
            er = T(_field(s, Val(:Erad), NaN))
            if !isfinite(er)
                tr = T(_field(s, Val(:Trad), NaN))
                if !isfinite(tr)
                    tr = temperature(eos, rho, internal_energy(eos, rho, p))
                end
                er = phys.a_rad * tr^4
            end
            er = max(er, sim.floors.erad)
            fx = T(_field(s, Val(:Fx), z0))
            fy = T(_field(s, Val(:Fy), z0))
            fz = T(_field(s, Val(:Fz), z0))
            # A scalar `Erad` in an initial condition is a *total*. Split it over
            # the groups by the Planck spectrum at the radiation temperature it
            # implies -- the only spectrum a single number carries -- so that a
            # multigroup run starts in equilibrium rather than with everything
            # piled into group 1 and the rest empty. Exact at one group.
            frac = planck_fractions(phys.groups, sqrt(sqrt(er / phys.a_rad)), phys.k_B)
            for gr in 1:ngroups(phys)
                b = gbase(gr)
                R[b+IERAD, i, j, k] = er * frac[gr]
                R[b+IFRX, i, j, k] = fx * frac[gr]
                R[b+IFRY, i, j, k] = fy * frac[gr]
                R[b+IFRZ, i, j, k] = fz * frac[gr]
            end
        end
    end
    if U !== sim.U
        copyto!(sim.U, U)
        has_radiation(sim) && copyto!(sim.R, R)
        has_mhd(sim) && foreach(copyto!, sim.B.b, B.b)
    end
    # Ghosts first: `enforce_state!` sweeps the whole array, and until the
    # boundary conditions have run the ghost cells hold uninitialised memory.
    _fill_gas_ghosts!(sim, sim.U, sim.t)
    has_radiation(sim) && fill_ghosts!(sim.R, sim.radiation_boundaries, g, sim.t;
                                       backend=sim.hw.backend)
    enforce_state!(sim)
    return sim
end

# --- right-hand sides --------------------------------------------------------

# The ghost cells of the gas state `U`. With MHD the ghost faces of `sim.B` must be
# current: an outflow ghost cell keeps the internal energy of the cell it copies,
# which depends on its faces (`mhd_ghost_energy!`).
function _fill_gas_ghosts!(sim::Simulation, U, t)
    fill_ghosts!(U, sim.boundaries, sim.grid, t; momentum_blocks=1, backend=sim.hw.backend)
    has_mhd(sim) && mhd_ghost_energy!(U, sim.B, sim.boundaries, sim.grid; backend=sim.hw.backend)
    return U
end

# `ent` is what the entropy of a `DualEnergy` needs of each sweep (`_entropy_sweep!`).
function _hydro_sweep!(dU, sim::Simulation, ::Val{D}, overwrite::Bool=false,
                       update=nothing, ent=nothing) where {D}
    hw = sim.hw
    hydro_sweep!(dU, hw.prim, (hw.qL, hw.qR, hw.flux), sim.reconstruction, _sweep_eos(sim),
                 sim.riemann, Val(D), sim.grid, nhydrovars(sim), sim.nscalars, overwrite,
                 update, hw.backend, hw.tiling, hw.chi, ent)
    return nothing
end

# The equation of state in the precision of the sweeps.
_sweep_eos(sim::Simulation{T}) where {T} = _sweep_eos(_flux_precision(sim.hw), T, sim.eos)

# Whether `hydro_rhs!` floors and converts in one kernel (`_floor_cons2prim!`), and
# whether hydrodynamics runs the device form of the sweeps, `_fused_hydro_rhs!`: off the
# CPU, for a reconstruction with a cell kernel. (MHD has one form on every backend,
# `_fused_mhd_rhs!`.)
_fuses_floors(sim::Simulation) = _fuses_faces(sim.hw.backend) && has_tiled_method(sim.reconstruction)
_fuses_rhs(sim::Simulation) = _fuses_floors(sim) && !has_mhd(sim)

# Whether a stage reads the conserved state alone (`_state_hydro_stage!`): gas without mass
# scalars or flattening, whose coefficients need the pressure of every cell first, in a run
# that is in single precision throughout. A state in double precision keeps the pass that
# converts it once per cell, which the stage would repeat for every cell of its stencil.
_stages_from_state(sim::Simulation{T}) where {T} =
    T === Float32 && _fuses_rhs(sim) && _recomputes_fluxes(sim.hw.backend, sim.hw.prim, T) &&
    sim.nscalars == 0 && sim.hw.chi === nothing && !has_dual_energy(sim) && any(sim.grid.active)

"""
    hydro_rhs!(dU, U, sim; update = nothing)

Method-of-lines right-hand side of the Euler equations: fill ghost cells,
convert to primitives (applying floors), then accumulate `-div F` from a
directional sweep per active dimension.

With `update = (a, U0, b, c)` it takes the Runge-Kutta stage as well,
`target = a U0 + b U + c dU` over the interior, in the last sweep (see
[`flux_divergence!`](@ref); `target` is `U` unless given), and leaves `dU` incomplete: what `combine!` would
then do, without the pass over four whole arrays.

With MHD the stage also fills the ghost faces of `sim.B`, takes the EMFs after the
sweeps, and, with `update`, the same stage of the field from `sim.mw.B0`
([`constrained_transport!`](@ref)). With a [`DualEnergy`](@ref) it takes the stage of the
entropy, for which `stage` is the number of the stage in the step and `last_stage` whether it
is the last.
"""
function hydro_rhs!(dU::AbstractArray{T,4}, U::AbstractArray{T,4}, sim::Simulation{T};
                    update=nothing, target=U, stage::Int=1, last_stage::Bool=false) where {T}
    g = sim.grid
    backend = sim.hw.backend
    dw = sim.hw.dual
    S = dw === nothing ? nothing : _entropy_source(dw, stage)          # the entropy, before and
    S1 = dw === nothing ? nothing : _entropy_target(dw, stage, last_stage)     # after the stage
    has_mhd(sim) && fill_ghosts!(sim.B, sim.boundaries, g; backend)    # first: U's ghosts read them
    _fill_gas_ghosts!(sim, U, sim.t)
    # not where the stage is stored over the state it reads (forward Euler, and the second stage of
    # SSP-RK3): a cell would find neighbours that are already updated
    if update !== nothing && target !== U && _stages_from_state(sim)
        # single precision on a device: the whole stage in one kernel (`PrimitiveView`)
        sim.diag.floors_hydro += _state_hydro_stage!(U, sim.reconstruction, sim.eos, sim.riemann, g,
                                                     sim.floors, (update[1:3]..., U, update[4], target), backend)
        return dU
    end
    dw === nothing || fill_ghosts!(S, dw.boundaries, g; momentum_blocks=0, backend)
    if _fuses_floors(sim)
        # a device: the three passes in one (`_floor_cons2prim!`)
        nh, ns = dw === nothing ?
                 _floor_cons2prim!(sim.hw.prim, U, sim.eos, g, sim.floors, sim.B, backend,
                                   sim.nscalars, sim.chemistry !== nothing) :
                 _floor_cons2prim_entropy!(S, sim.hw.prim, U, sim.eos, g, sim.floors, sim.B, backend,
                                           sim.nscalars, sim.chemistry !== nothing, stage == 1)
        sim.diag.floors_hydro += nh
        sim.diag.floors_scalar += ns
    else
        nh = enforce_floors!(U, sim.eos, g, sim.floors, sim.nscalars; bfield=sim.B, backend,
                             sweep=_flux_precision(sim.hw))
        sim.diag.floors_hydro += nh
        sim.diag.floors_scalar += enforce_scalar_floors!(U, g, sim.nscalars, sim.chemistry !== nothing;
                                                         backend)
        cons2prim!(sim.hw.prim, U, sim.eos, g, sim.nscalars; bfield=sim.B, backend)
        dw === nothing ||
            refresh_entropy!(S, sim.hw.prim, U, sim.eos, g, (stage == 1) | (nh > 0), backend)
    end
    has_mhd(sim) && sim.mw.eint && pressure_to_eint!(sim.hw.prim, sim.eos, g; backend)
    sim.hw.chi === nothing ||
        flattening_coefficients!(sim.hw.chi, sim.hw.chid, sim.hw.prim, _sweep_eos(sim), g,
                                 Val(has_mhd(sim) && sim.mw.eint); backend)
    has_mhd(sim) && mhd_prepare!(sim)
    # The first active direction overwrites `dU` rather than adding to it, which
    # saves zeroing it first. Only the interior of `dU` is written or read.
    dfirst = findfirst(g.active)
    dlast = findlast(g.active)
    upd = update === nothing ? nothing : (update[1], update[2], update[3], U, update[4], target)
    ent = dw === nothing || update === nothing ? nothing :
          (dw.rhoK, S, dw.K, sim.hw.prim, update[2], _entropy_recon(sim.reconstruction),
           (update[1], update[3], update[4]))
    if dfirst === nothing                                 # a single cell: no sweep at all
        fill!(dU, zero(T))                                # no ghosts: the arrays are the cell
        ent === nothing || launch!(backend, interior_box(g), _entropy_stage_cell!, ent[1:5]..., update[1],
                                   update[3], zero(T), Val(true))
        upd === nothing || (target .= upd[1] .* upd[2] .+ upd[3] .* U .+ upd[5] .* dU)
    end
    fused = dfirst !== nothing && (has_mhd(sim) || _fuses_rhs(sim))
    if fused && dw !== nothing && upd !== nothing
        # MHD, or a device: every direction's fluxes, the field's stage, whose energy the choice needs,
        # then one update of the gas and the entropy
        fluxes = (sim.hw.flux, sim.hw.qL, sim.hw.qR)
        _fused_fluxes!(fluxes, sim)
        has_mhd(sim) && constrained_transport!(sim, update)
        sim.diag.dual_energy_cells +=
            _launch_dual_update!(backend, g, fluxes, ntuple(d -> one(T) / g.dx[d], Val(3)),
                                 Val(nhydrovars(sim)), upd, has_mhd(sim) ? sim.mw.rhoA : nothing, S1, S, dw.K,
                                 sim.reconstruction, sim.eos, sim.dual_energy, sim.B)
        return dU
    end
    if dfirst !== nothing && _fuses_rhs(sim)
        # a device: every direction's fluxes, then one update (`_fused_hydro_rhs!`)
        hw = sim.hw
        _fused_hydro_rhs!(dU, hw.prim, (hw.flux, hw.qL, hw.qR), sim.reconstruction, _sweep_eos(sim),
                          sim.riemann, g, nhydrovars(sim), sim.nscalars, upd, hw.backend, hw.chi)
    elseif dfirst !== nothing && has_mhd(sim)
        # MHD, on every backend: the face arrays of every direction too, then one update
        _fused_mhd_rhs!(dU, sim, (sim.hw.flux, sim.hw.qL, sim.hw.qR), upd)
    else
        g.active[1] && _hydro_sweep!(dU, sim, Val(1), dfirst == 1, dlast == 1 ? upd : nothing, ent)
        g.active[2] && _hydro_sweep!(dU, sim, Val(2), dfirst == 2, dlast == 2 ? upd : nothing, ent)
        g.active[3] && _hydro_sweep!(dU, sim, Val(3), dfirst == 3, dlast == 3 ? upd : nothing, ent)
    end
    has_mhd(sim) && constrained_transport!(sim, update)
    ent === nothing || (sim.diag.dual_energy_cells +=
        choose_energy!(S1, S, dw, target, sim.eos, sim.dual_energy, g, sim.B, backend))
    return dU
end

function _rad_sweep!(dR, R, sim::Simulation, ::Val{D}, overwrite::Bool=false) where {D}
    rw = sim.rw
    g = sim.grid
    nrad = nradvars(sim.radiation)
    reconstruct!(rw.qL, rw.qR, rw.prim, sim.radiation_reconstruction, Val(D), g, nrad)
    rad_fluxes!(rw.flux, rw.qL, rw.qR, R, _sweep_chat(sim), sim.radiation, Val(D), g,
                sim.radiation.wavespeed_correction ? rw.chiF : nothing)
    flux_divergence!(dR, rw.flux, Val(D), g, nrad, overwrite)
    return nothing
end

"""
    rad_rhs!(dR, R, sim, t)

Method-of-lines right-hand side of the M1 transport operator (the explicit part
of the IMEX scheme). Repairs `R` in place first, so the state handed to the HLL
solver always satisfies `E > 0` and `|F| < cE`.
"""
function rad_rhs!(dR::AbstractArray{T,4}, R::AbstractArray{T,4}, sim::Simulation{T}, t::T) where {T}
    g = sim.grid
    rw = sim.rw
    backend = sim.hw.backend
    fill_ghosts!(R, sim.radiation_boundaries, g, t; backend)
    sim.diag.floors_rad += enforce_rad_floors!(R, sim.radiation, g, sim.floors; backend)
    rad_cons2prim!(rw.prim, R, sim.radiation, g; backend)
    dfirst = findfirst(g.active)       # overwrites `dR`, as in `hydro_rhs!`
    if dfirst === nothing
        fill!(dR, zero(T))             # a single cell, no ghosts
    elseif _fuses_faces(backend)
        # a device: every direction's fluxes, then one divergence (`_check_device` has
        # made sure that the reconstruction has a cell kernel)
        _fused_rad_rhs!(dR, rw.prim, (rw.flux, rw.qL, rw.qR), R, _sweep_chat(sim), sim.radiation,
                        sim.radiation_reconstruction, g,
                        sim.radiation.wavespeed_correction ? rw.chiF : nothing, backend)
    else
        g.active[1] && _rad_sweep!(dR, R, sim, Val(1), dfirst == 1)
        g.active[2] && _rad_sweep!(dR, R, sim, Val(2), dfirst == 2)
        g.active[3] && _rad_sweep!(dR, R, sim, Val(3), dfirst == 3)
    end
    _sweep_chat(sim) === nothing && scale_by_phi!(dR, rw.chat, sim.radiation, g; backend)
    return dR
end

# The `chat` the flux sweep uses: the per-cell array under the standard RSLA or
# the flux form of a local limiter; `nothing` -- the unreduced flux, each cell
# scaled by its own `phi` afterwards -- under the default time-derivative form.
@inline _sweep_chat(sim::Simulation) = _sweep_chat(sim.radiation.chat_limiter, sim.rw.chat)
@inline _sweep_chat(::ConstantChat, chat) = chat
@inline _sweep_chat(lim::AbstractChatLimiter, chat) = flux_form(lim) ? chat : nothing

# --- stage drivers -----------------------------------------------------------

"""
    advance_hydro!(sim, dt)

One explicit SSP-RK step of the Euler equations. With a Boris correction it uses the
inertia in `sim.mw.rhoA`, which [`step!`](@ref) sets at the start of the step
([`Honghu.boris_inertia!`](@ref)).

No stage copies the gas state. Every stage needs the state of the start of the step, so that
one stays in `sim.U`, and the stages before the last are written to the spare array
`sim.hw.U0`. The last stage reads both and writes `sim.U`. The arithmetic is that of a step
that saves a copy of `sim.U` first and then overwrites it, without the pass over two arrays,
which a GPU, bound by memory traffic, pays for. Until the last stage `sim.U` is therefore the
old state, and after it the ghost cells of `sim.U` are those of the start of the step (with
MHD they are filled again). The magnetic field is still copied, to `sim.mw.B0`.
"""
function advance_hydro!(sim::Simulation{T}, dt::T) where {T}
    g = sim.grid
    hw = sim.hw
    if has_mhd(sim)
        for d in 1:3
            _copyto!(hw.backend, sim.mw.B0[d], sim.B.b[d])
        end
    end
    # The stage `target = a U0 + b U + c dt dU` is formed in the last sweep; `U0` is `sim.U`.
    stages = _tableau_in(T, sim.integrator)
    U = sim.U
    for (s, (a, b, c)) in enumerate(stages)
        last_stage = s == length(stages)
        target = last_stage ? sim.U : hw.U0
        hydro_rhs!(hw.dU, U, sim; update=(a, sim.U, b, c * dt), target, stage=s, last_stage)
        U = target
    end
    has_dual_energy(sim) && length(stages) == 1 && _copyto!(hw.backend, hw.dual.K, hw.dual.K1)
    # The ghosts of the new field and of the new gas state together: the magnetic
    # energy of a ghost cell comes from its faces, so ghost cells left from the last
    # stage beside new ghost faces would read as unphysical to enforce_state!, which
    # sweeps the ghosts too, and be counted as repairs.
    if has_mhd(sim)
        fill_ghosts!(sim.B, sim.boundaries, g; backend=hw.backend)
        _fill_gas_ghosts!(sim, sim.U, sim.t)
    end
    return sim
end

# The extra inertia the radiation's impulse on the gas respects: the frozen `rho_A` of the
# step with a Boris correction, `nothing` without one or when hydrodynamics is off (the
# coupling then moves no momentum, and `step!` sets no `rho_A`).
@inline _rad_inertia(sim::Simulation) = sim.hydro_enabled ? _kick_inertia(sim) : nothing

# Compute the local reduced speed of light for one IMEX substep from the state at
# its start; both stages then use it. A no-op under `ConstantChat`, down to the
# ghost fills -- which is what makes the default path bit-for-bit unchanged.
@inline _stage_chat!(sim::Simulation, U, R, dt, t) =
    _stage_chat!(sim, sim.radiation.chat_limiter, U, R, dt, t)

function _stage_chat!(sim::Simulation{T}, ::ConstantChat, U::AbstractArray{T,4},
                      R::AbstractArray{T,4}, dt::T, t::T) where {T}
    sim.radiation.wavespeed_correction || return nothing
    _fill_gas_ghosts!(sim, U, t)
    update_chiF!(sim.rw.chiF, U, sim.eos, sim.radiation, sim.grid, sim.floors; bfield=sim.B,
                 backend=sim.hw.backend)
    return nothing
end

# The flux absorption coefficient of the wave-speed correction for one stage,
# from the state that stage transports.
function _stage_chiF!(sim::Simulation{T}, U::AbstractArray{T,4}, t::T) where {T}
    sim.radiation.wavespeed_correction || return nothing
    _fill_gas_ghosts!(sim, U, t)
    update_chiF!(sim.rw.chiF, U, sim.eos, sim.radiation, sim.grid, sim.floors; bfield=sim.B,
                 backend=sim.hw.backend)
    return nothing
end

function _stage_chat!(sim::Simulation{T}, ::AbstractChatLimiter, U::AbstractArray{T,4},
                      R::AbstractArray{T,4}, dt::T, t::T) where {T}
    g = sim.grid
    # The limiter is evaluated in ghost cells as well, so that the transport
    # step has a value on both sides of every interface bounding the domain.
    # `rad_rhs!` fills `R`'s ghosts again a moment later, which costs one
    # boundary sweep and keeps the ordering here independent of what it does.
    _fill_gas_ghosts!(sim, U, t)
    fill_ghosts!(R, sim.radiation_boundaries, g, t; backend=sim.hw.backend)
    update_chat!(sim.rw.chat, U, R, sim.eos, sim.radiation, g, sim.floors, dt;
                 update_momentum=sim.hydro_enabled, bfield=sim.B, rhoA=_rad_inertia(sim),
                 backend=sim.hw.backend)
    return nothing
end

"""
    imex_substep!(sim, dt, t)

One IMEX PD-ARS substep of the radiation subsystem.

Stage 1 is the identity and is skipped. Stage 2 takes a forward-Euler transport
step into scratch storage and applies the implicit coupling there; stage 3
forms the Shu-Osher combination of the two stages, adds the transport of the
stage-2 state, and applies the implicit coupling again.

The local reduced speed of light is computed once, from the state at the start
of the substep, and both stages use it. That is the scheme the stability bound
is derived for -- one `phi` per cell held fixed through the whole PD-ARS step --
and it keeps `e + sum_g E_g/phi_g` exactly conserved over the substep: each stage
conserves it for its own `phi`, so a `phi` that changed between the stages would
leave a residual `(E(2) - E^n)(1/phi_b - 1/phi_a)`. With the default
[`ConstantChat`](@ref) limiter the [`update_chat!`](@ref) call is a no-op. The
flux absorption coefficient of the optional wave-speed correction, which only
the standard RSLA may use, is a property of the flux and is refreshed for each
stage.
"""
function imex_substep!(sim::Simulation{T}, dt::T, t::T) where {T}
    g = sim.grid
    rw = sim.rw
    phys = sim.radiation
    fl = sim.floors
    upd = sim.hydro_enabled
    backend = sim.hw.backend

    # --- stage 2: U(2) = U^n + dt Aex21 s(U^n), then implicit coupling -------
    _stage_chat!(sim, sim.U, sim.R, dt, t)
    rad_rhs!(rw.dR, sim.R, sim, t)
    combine!(rw.Rtmp, one(T), sim.R, zero(T), sim.R, T(IMEX_AEX_21) * dt, rw.dR, g,
             nradvars(sim.radiation); backend)
    _copyto!(backend, rw.Utmp, sim.U)
    # The transport stage's state goes to the solve as it is: the flux of a thick
    # cell at a large local CFL number is turned into the diffusion flux by the
    # solve, and a negative energy is absorbed by it (see floor_rad_energy!).
    d = sim.diag
    d.floors_presolve += floor_rad_energy!(rw.Rtmp, rw.Utmp, rw.chat, phys, g, fl;
                                           bfield=sim.B, backend)
    s1 = radiation_source_step!(rw.Utmp, rw.Rtmp, rw.chat, sim.eos, phys, g,
                                T(IMEX_AIM_22) * dt,
                                sim.source, t + dt, fl; update_momentum=upd, bfield=sim.B,
                                rhoA=_rad_inertia(sim), backend)
    d.repairs_postsolve += amend_rad_state!(rw.Rtmp, phys, g, fl; backend)

    # --- stage 3: Shu-Osher combination + implicit coupling ------------------
    # Same `chat` as stage 2; only the wave-speed correction's `chiF` follows
    # the stage state.
    _stage_chiF!(sim, rw.Utmp, t + dt)
    rad_rhs!(rw.dR, rw.Rtmp, sim, t + dt)
    combine!(sim.R, T(1 - IMEX_ALPHA), sim.R, T(IMEX_ALPHA), rw.Rtmp,
             T(IMEX_AEX_32) * dt, rw.dR, g, nradvars(sim.radiation); backend)
    combine_gas!(sim.U, T(IMEX_ALPHA), rw.Utmp, g; bfield=sim.B, backend)
    d.floors_presolve += floor_rad_energy!(sim.R, sim.U, rw.chat, phys, g, fl; bfield=sim.B,
                                           backend)
    s2 = radiation_source_step!(sim.U, sim.R, rw.chat, sim.eos, phys, g,
                                T(IMEX_AIM_33) * dt,
                                sim.source, t + dt, fl; update_momentum=upd, bfield=sim.B,
                                rhoA=_rad_inertia(sim), backend)
    d.repairs_postsolve += amend_rad_state!(sim.R, phys, g, fl; backend)
    return s1 + s2
end

"""
    advance_radiation!(sim, dt)

Subcycle the radiation subsystem over one hydro step, using as many IMEX
substeps as the radiation CFL condition requires.

With chemistry and hydrodynamics both on, the species scalars are clipped and
renormalised to add up to `rho` once before the first substep, and the clip is
counted in `Diagnostics.floors_scalar`. The last Runge-Kutta combine of the hydro
step is neither floored nor renormalised, so without this the chemistry would read
species whose masses add up to `rho` only to about a percent, or are negative, and
its write-back (which clamps a negative species to zero) would create mass. The
substeps leave `rho` and the scalars alone and the burn conserves the species
total, so one call covers all of them.
"""
function advance_radiation!(sim::Simulation{T}, dt::T) where {T}
    if sim.chemistry !== nothing && sim.hydro_enabled
        sim.diag.floors_scalar += enforce_scalar_floors!(sim.U, sim.grid, sim.nscalars, true;
                                                         backend=sim.hw.backend)
    end
    dtr = _rad_dt(sim)
    nsub = max(1, ceil(Int, dt / dtr))
    dts = dt / nsub
    stats = SourceStats()
    tt = sim.t
    for _ in 1:nsub
        stats += imex_substep!(sim, dts, tt)
        if sim.chemistry !== nothing
            # After the IMEX step, as Quokka does: the band's transport is done, and the
            # chemistry burns what is in the cell over the substep. The burn rescales the
            # band's energy and flux, so the state is repaired once more afterwards.
            _record!(sim.diag, chemistry_step!(sim, dts, tt))
            sim.diag.repairs_postsolve += amend_rad_state!(sim.R, sim.radiation, sim.grid,
                                                           sim.floors; backend=sim.hw.backend)
        end
        tt += dts
    end
    sim.diag.rad_substeps += nsub
    _record!(sim.diag, stats)
    return stats
end

# --- driver ------------------------------------------------------------------

# The radiation transport step: the RSLA CFL condition -- which the standard
# RSLA and the stability-bound limiter are both stable at, whatever the ratio of
# radiation to gas pressure -- plus, only when asked for, the shorter step at
# which the limiter can reach `phi = 1` in thick, radiation-rich cells (see
# `energy_exchange_dt`).
@inline _rad_dt(sim::Simulation) = _rad_dt(sim, sim.radiation.chat_limiter)

@inline _rad_dt(sim::Simulation, ::AbstractChatLimiter) =
    radiation_timestep(sim.radiation, sim.grid, sim.cfl_radiation)

function _rad_dt(sim::Simulation, lim::StabilityBound)
    dt = radiation_timestep(sim.radiation, sim.grid, sim.cfl_radiation)
    lim.energy_step || return dt
    dtE = energy_exchange_dt(sim.U, sim.R, sim.eos, sim.radiation, sim.grid, lim.xi,
                             sim.floors; bfield=sim.B, backend=sim.hw.backend)
    # Never below the step of the unreduced scheme: there `phi = 1` is stable in
    # every cell, so a shorter step would cost more than not reducing at all --
    # which a strongly radiation-dominated cell would otherwise ask for.
    dtc = dt * sim.radiation.chat / sim.radiation.c
    return min(dt, max(dtE, dtc))
end

"""
    timestep(sim)

The step size allowed by the CFL conditions of the enabled physics. With turbulence
driving, the hydro condition counts the speed the driving adds within the step.

With radiation enabled the hydro step is additionally capped so that it needs no
more than `sim.max_radiation_substeps` radiation substeps.
"""
function timestep(sim::Simulation{T}) where {T}
    dt = T(Inf)
    if sim.hydro_enabled
        # `sim.U` is admissible here: `step!` and `set_initial_conditions!` both
        # leave it that way, so this conversion needs no floors of its own.
        backend = sim.hw.backend
        if has_boris(sim)
            cons2prim!(sim.hw.prim, sim.U, sim.eos, sim.grid; bfield=sim.B, backend)
            dt = boris_timestep(sim.hw.prim, sim.eos, sim.grid, sim.cfl, sim.B, sim.boris; backend)
        else
            dt = _hydro_timestep_cons(sim.U, sim.eos, sim.grid, sim.cfl; bfield=sim.B, backend,
                                      sweep=_flux_precision(sim.hw))
        end
        dt = _turbulence_timestep(sim.turbulence, sim, dt)
    end
    if has_radiation(sim)
        dtr = _rad_dt(sim)
        if !sim.hydro_enabled
            dt = dtr
        elseif dt > sim.max_radiation_substeps * dtr
            dt = sim.max_radiation_substeps * dtr
        end
    end
    if has_particles(sim)
        dt = min(dt, particle_timestep(sim, dt))
        isfinite(dt) || throw(ErrorException("timestep is not finite: no physics limits the " *
                                             "step (are all particles at rest?); pass dt to step!"))
    end
    isfinite(dt) || throw(ErrorException("timestep is not finite; the state may be corrupt"))
    return dt
end

"""
    step!(sim, dt = timestep(sim))

Advance the simulation by one step. Returns the step size taken.

A step is a palindrome: the gravity half-kick (self-gravity and the uniform
`external_gravity` together), the `cooling` and then the user's `strang_sources`
for half a step, the advance (hydrodynamics, then the radiation substeps with the
chemistry after each, then the particle drift, then the sinks' accretion and
formation, [`Sink`](@ref)), the user's sources and then the cooling again, and the
second gravity half-kick; then the particles' feedback (the supernovae of
[`MassiveStar`](@ref) particles whose death times fall in the step). Hydrodynamics and radiation are therefore
Lie-split, which is first order in time, and the rest Strang-split, which is
second order; the limitations on the site's "Overview of the methods" page say
what that costs. The step ends by projecting the state back onto the admissible set, so
that between steps `sim.U` and `sim.R` are always physical and every diagnostic
can read them without repairing anything.
"""
function step!(sim::Simulation{T}, dt::Real=timestep(sim)) where {T}
    sim.flush_subnormals || return _step!(sim, T(dt))
    old = get_zero_subnormals()
    set_zero_subnormals(true)
    try
        return _step!(sim, T(dt))
    finally
        set_zero_subnormals(old)
    end
end

function _step!(sim::Simulation{T}, dtT::T) where {T}
    half = dtT / 2
    # The Boris inertia of this step, from the state at its start, before the first kick:
    # the two half-kicks, the user's sources and the advance all act on the time-weighted
    # system of this one rho_A, so the palindrome is a Strang splitting of it, and a kick
    # never reads the inertia of another step (or the NaN of a checkpoint just read).
    has_boris(sim) && sim.hydro_enabled && boris_inertia!(sim, dtT)
    # Gravity outside the user's sources, so the sequence is a palindrome
    # (second order whether or not the two commute), and the closing solve sees any
    # density a user source changed. A kick changes no density, so the opening kick
    # reuses the potential of the last step's closing one.
    _has_kick(sim) && apply_gravity!(sim, half)
    apply_strang_sources!(sim, sim.t, half, SourceForward)
    sim.hydro_enabled && advance_hydro!(sim, dtT)
    has_radiation(sim) && advance_radiation!(sim, dtT)
    # The drift belongs to the advance: nothing in it reads the particles, so it
    # commutes with the rest, and the closing kick sees the moved particles.
    has_particles(sim) && drift_particles!(sim, dtT)
    # Accretion and formation, at the end of the advance, so that the closing kick sees
    # the density after them and a step keeps its one Poisson solve (Quokka puts them
    # after its second kick, `_step_quokka_order!`).
    # floored first: the last stage leaves the state unrepaired, and the sinks read
    # its pressure and divide by its density
    has_sinks(sim) && (enforce_state!(sim); sink_step!(sim, dtT))
    apply_strang_sources!(sim, sim.t + dtT, half, SourceReverse)
    _has_kick(sim) && apply_gravity!(sim, half)
    # Feedback last, so that the next step's time step is sized by the remnant and the
    # cooling acts on it only over that step; the next opening kick then solves for the
    # ejecta's density, one more Poisson solve on a step with a supernova.
    has_particles(sim) && particle_feedback!(sim, sim.t, dtT)
    enforce_state!(sim)
    _advance_clock!(sim, dtT)
    sim.dt = dtT
    sim.step += 1
    sim.diag.steps += 1
    return dtT
end

# `sim.t += dt`. In single precision a plain sum loses up to half an ulp of `t` per step, 1e-4 of
# the time after some thousand steps, by which a wave would be out of phase with the exact
# solution at `sim.t`. So what each sum rounds off is carried into the next (Kahan). The carry
# belongs to one value of the clock: a time set by hand or read from a checkpoint starts without.
function _advance_clock!(sim::Simulation{T}, dt::T) where {T}
    if T === Float64
        sim.t += dt
        return sim
    end
    return _set_clock!(sim, _clock(sim) + Float64(dt))
end

# The time with what `sim.t` cannot hold of it, which a checkpoint keeps, and its inverse.
_clock(sim::Simulation) = Float64(sim.t) + (sim.run.clock == sim.t ? sim.run.clock_low : 0.0)
function _set_clock!(sim::Simulation{T}, now::Float64) where {T}
    sim.t = T(now)
    sim.run.clock, sim.run.clock_low = Float64(sim.t), now - Float64(sim.t)
    return sim
end

"""
    apply_strang_sources!(sim, t, dt, order) -> sim

Apply the user's operator-split source terms over `dt`, which is *half* the
step: [`step!`](@ref) calls this once before the advance with `SourceForward`
and once after with `SourceReverse`, which is what makes the pair second order.

The Julia counterpart of Quokka's `addStrangSplitSources`, called from the same
two places in the driver and with the same halved step.

The hook mutates `sim.U` and `sim.R` directly, so it has the grid, the equation
of state and the radiation parameters to hand. It is called once per half-step,
not once per cell, so it need not be allocation-free -- but a loop *inside* it
is in the hot path, and the boxing trap described in src/CLAUDE.md applies there.

```julia
# a gravitational field that points to the axis x = 0.5, as a momentum and energy kick
function gravity!(sim, t, dt, order)
    g = sim.grid
    for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]
        x = Honghu.cellcenter(g, i, j, k)[1]
        rho = sim.U[Honghu.IRHO, i, j, k]
        dp = -sign(x - 0.5) * rho * dt
        sim.U[Honghu.IEGAS, i, j, k] +=
            dp * (sim.U[Honghu.IMX, i, j, k] + dp / 2) / rho
        sim.U[Honghu.IMX, i, j, k] += dp
    end
end
Simulation(n = (64, 64, 1), strang_sources = gravity!)
```

The built-in operator-split sources run in the same two calls, around the user's:
before them with `SourceForward` and after them with `SourceReverse`, as Quokka's
`addStrangSplitSourcesWithBuiltin` orders them: the `cooling`
([`cooling_step!`](@ref)) and then the `turbulence` ([`turbulence_step!`](@ref)),
reversed on the way back. Self-gravity ([`SelfGravity`](@ref)) and a uniform
`external_gravity` are not among them: their kicks come before the forward call and
after the reverse one.

With a Boris correction the hook still acts on the physical state, as without one,
and its momentum change is then taken as an impulse on `(rho + rho_A) u`: the
velocity changes by `1/gamma_A` of what the hook gave, the kinetic energy follows the
new momentum, and the hook's changes to the density and to the rest of the energy are
kept.
"""
@inline function apply_strang_sources!(sim::Simulation{T}, t::T, dt::T,
                                       order::SourceOrder) where {T}
    f = sim.strang_sources
    order === SourceForward && _builtin_sources!(sim, t, dt, order)
    if f !== nothing
        rhoA = _kick_inertia(sim)
        backend = sim.hw.backend
        rhoA === nothing || _copyto!(backend, sim.hw.U0, sim.U)   # free outside the advance
        _user_source!(f, sim, t, dt, order)
        rhoA === nothing ||
            launch!(backend, interior_box(sim.grid), _boris_source_cell!, sim.U, sim.hw.U0, rhoA)
    end
    order === SourceReverse && _builtin_sources!(sim, t, dt, order)
    # A source can push a cell out of the admissible set, and the radiation coupling
    # reads `U` before any right-hand side would floor it.
    (f !== nothing || _has_builtin_sources(sim)) && enforce_state!(sim)
    return sim
end

# The built-in operator-split sources, which run around the user's `strang_sources` in
# Quokka's order (`callInOrder(dust, cooling, ..., user)`): before the user's on the way
# out, after them on the way back. A new built-in source is a field of `Simulation`, a
# method of `_builtin_source!` for its type (and one for `nothing`), and a call here, in
# reverse order for `SourceReverse` so that the step stays a palindrome.
@inline _builtin_source!(::Nothing, sim, t, dt) = nothing
@inline _builtin_source!(::Cooling, sim, t, dt) = (cooling_step!(sim, dt); nothing)
@inline _builtin_source!(::TurbulenceDriver, sim, t, dt) = (turbulence_step!(sim, t, dt); nothing)
@inline function _builtin_sources!(sim, t, dt, order::SourceOrder)
    if order === SourceForward
        _builtin_source!(sim.cooling, sim, t, dt)
        _builtin_source!(sim.turbulence, sim, t, dt)
    else
        _builtin_source!(sim.turbulence, sim, t, dt)
        _builtin_source!(sim.cooling, sim, t, dt)
    end
    return nothing
end
@inline _has_builtin_sources(sim) = sim.cooling !== nothing || sim.turbulence !== nothing

# A user's source with a Boris correction: the source acted on the physical state, as on
# ideal MHD; its momentum change is an impulse, and it goes to m_B = (rho + rho_A) u as a
# gravity kick's does (`_kick_cell!`), so the velocity changes by 1/gamma_A of what the
# source gave. The kinetic energy is then that of the new momentum, and everything else the
# source did to the energy (internal, magnetic) and to the density is kept. `U0` is the state
# before the source. With rho_A = 0, or where the source changed neither the density nor the
# momentum, the cell is the source's own, to the bit.
@inline function _boris_source_cell!(i, j, k, U::AbstractArray{T,4}, U0::AbstractArray{T,4},
                                     rhoA::AbstractArray{T,4}) where {T}
    @inbounds begin
        rA = rhoA[1, i, j, k]
        iszero(rA) && return nothing
        r0, rho = U0[IRHO, i, j, k], U[IRHO, i, j, k]
        px, py, pz = U[IMX, i, j, k], U[IMY, i, j, k], U[IMZ, i, j, k]
        dmx, dmy, dmz = px - U0[IMX, i, j, k], py - U0[IMY, i, j, k], pz - U0[IMZ, i, j, k]
        rho == r0 && iszero(dmx) && iszero(dmy) && iszero(dmz) && return nothing
        ke_src = (px * px + py * py + pz * pz) / (2rho)
        px = rho * _boris_velocity(U0[IMX, i, j, k] / r0, r0, rho, dmx, rA)
        py = rho * _boris_velocity(U0[IMY, i, j, k] / r0, r0, rho, dmy, rA)
        pz = rho * _boris_velocity(U0[IMZ, i, j, k] / r0, r0, rho, dmz, rA)
        U[IMX, i, j, k] = px
        U[IMY, i, j, k] = py
        U[IMZ, i, j, k] = pz
        U[IEGAS, i, j, k] += (px * px + py * py + pz * pz) / (2rho) - ke_src
    end
    return nothing
end

"""
    nrepaired(sim) -> Int

Total cell updates that hit a positivity floor: gas, radiation and mass scalars
together.
Zero is the invariant worth asserting in a test: a scheme that needs no help
from the floors is one whose positivity you have actually verified.
"""
nrepaired(sim::Simulation) = sim.diag.floors_hydro + sim.diag.floors_rad + sim.diag.floors_scalar

"""
    enforce_state!(sim) -> Int

Project both subsystems, and the mass scalars if there are any, onto their
admissible sets and accumulate the repair count. Called at the end of every step and after the initial conditions, which
is what lets the conversion kernels and every diagnostic path stay read-only.

The analogue of Quokka's `EnforceLimits`, called from the same place in the
driver.
"""
function enforce_state!(sim::Simulation)
    n = 0
    if sim.hydro_enabled
        # with the division of `cons2prim!` and `timestep`, in the state's own precision: gas at
        # the floor would read a pressure below zero with another
        m = enforce_floors!(sim.U, sim.eos, sim.grid, sim.floors, sim.nscalars; bfield=sim.B,
                            backend=sim.hw.backend)
        sim.diag.floors_hydro += m
        n += m
    end
    # Also with hydro off: a Strang source or the initial conditions can still
    # leave a scalar negative, and the scalars are not the gas's to repair.
    if sim.nscalars > 0
        m = enforce_scalar_floors!(sim.U, sim.grid, sim.nscalars, sim.chemistry !== nothing;
                                   backend=sim.hw.backend)
        sim.diag.floors_scalar += m
        n += m
    end
    if has_radiation(sim)
        m = amend_rad_state!(sim.R, sim.radiation, sim.grid, sim.floors; backend=sim.hw.backend)
        sim.diag.floors_rad += m
        n += m
    end
    return n
end

"""
    on_backend(sim, backend) -> Simulation

A copy of `sim` whose state and scratch live where `backend` runs:
`on_backend(sim, KABackend(ROCBackend()))` puts them on an AMD GPU as
`ROCArray`s (with `using AMDGPU, KernelAbstractions`), `KABackend(CUDABackend())` on an
NVIDIA GPU as `CuArray`s (with `using CUDA, KernelAbstractions`), and
`on_backend(sim, CPUThreads())` brings them back to host `Array`s, to index the
state itself. Everything else is shared with `sim`, and the copy
continues it: the same time, step count and (copied) diagnostics.

Build a simulation and set its initial conditions on the CPU, then move it:

```julia
using Honghu, AMDGPU, KernelAbstractions
sim, tend = Honghu.Problems.sedov_blast(n = 256, reconstruction = PLM())
gpu = Honghu.on_backend(sim, Honghu.KABackend(ROCBackend()))
while gpu.t < tend
    step!(gpu)
end
write_vtk(gpu, "blast")                             # output and diagnostics take either
sim = Honghu.on_backend(gpu, Honghu.CPUThreads())   # to index the state, sim.U
```

The output ([`run!`](@ref) with `outdir`, [`write_vtk`](@ref), [`save_checkpoint`](@ref),
...), [`load_checkpoint!`](@ref), [`set_initial_conditions!`](@ref) and the diagnostics
([`field`](@ref), [`primitives`](@ref), [`conserved_totals`](@ref), ...) take a simulation
on a device as they take one on the host: they copy what they need, and return host arrays.

A step on the device runs every pass as a kernel through [`launch!`](@ref) and
[`launch_reduce`](@ref), and copies to the host only what the step decides on (the time
step, the counts of [`Diagnostics`](@ref), a residual norm). Every module runs there: the
hydrodynamics with or without a [`DualEnergy`](@ref), ideal MHD and its Boris corrections,
M1 radiation (grey or multigroup, with dust), photochemistry, radiative cooling,
self-gravity and an external field, turbulence driving, gravitating particles, sinks and
supernova feedback. A table (of a [`TabulatedEOS`](@ref), a [`ResampledCooling`](@ref), an
opacity or a boundary) moves with the state.

The kernels are the CPU's. On an AMD GPU a hydrodynamic or MHD state is that of a CPU run
with `flush_subnormals = false` to the bit. Where the device's own `exp`, `log` or `^`,
reductions or atomic adds enter (`DualEnergy`, cooling, radiation, chemistry, turbulence driving, particles, sinks) it
agrees to round-off, and where round-off decides when an iteration stops or how long a substep is
(self-gravity, [`HeunEulerCooling`](@ref), [`RosenbrockChem`](@ref)) to the solver's tolerance.
On an NVIDIA GPU no state is the CPU's to the bit, since CUDA.jl fuses a multiply and an add into
one operation, which rounds once: it agrees as well as that, except where the flow or the solver
amplifies round-off, as it does between two CPU runs that differ in the last bit. The FFT solver
of self-gravity takes the device's own transforms.

What a kernel cannot run is refused, by name: a user source given as a function of the
simulation (pass a [`CellSource`](@ref)), a boundary condition of the user's own without a
kernel, a function that is not `isbits` ([`FunctionBC`](@ref) says which are),
[`AdaptiveCoupling`](@ref) and the other coupling options that call a library's solver, and
[`OrdinaryDiffEqChem`](@ref).

On the CPU, the tile of `tile = :auto` is chosen again.
"""
function on_backend(sim::Simulation{T}, backend::AbstractBackend) where {T}
    backend isa CPUThreads || _check_device(sim)
    g = sim.grid
    hw = sim.hw
    host = backend isa CPUThreads
    nvar = nhydrovars(sim)
    tiles = host && sim.hydro_enabled && !has_mhd(sim) ? _resolve_tile(:auto, g) : nothing
    # the face-centred field and the MHD scratch move with the gas
    B = has_mhd(sim) ? _field_to(backend, sim.B) : nothing
    mw = has_mhd(sim) ? _workspace_to(backend, sim.mw) : nothing
    # self-gravity's solver and cache move with the gas
    gw = sim.gw === nothing ? nothing : _gravity_to(backend, sim.gw)
    # the particles move with the gas, their mesh with self-gravity's
    particles = map(ps -> _particle_set_to(backend, ps), sim.particles)
    mv(A) = to_backend(backend, A)
    # the radiation's state and scratch; the chemistry's workspaces are one per row of cells
    # on the CPU, and none on a device, whose kernels hold their own
    rw = sim.rw === nothing ? nothing : _workspace_to(backend, sim.rw)
    cw = host && sim.chemistry !== nothing ?
         chem_row_workspaces(sim.chemistry, T, g.n[2] * g.n[3]) : nothing
    nhw = HydroWorkspace(mv(hw.prim), mv(hw.qL), mv(hw.qR), mv(hw.flux), mv(hw.dU), mv(hw.U0),
                         tiles === nothing ? nothing : HydroTiles(g, nvar, tiles, _flux_precision(hw)), backend,
                         hw.chi === nothing ? nothing : mv(hw.chi), hw.chid === nothing ? nothing : mv(hw.chid),
                         _dual_to(backend, hw.dual))
    moved = Simulation(g, _tables_to(backend, sim.eos), _tables_to(backend, sim.radiation), sim.reconstruction,
                      sim.radiation_reconstruction, sim.riemann, sim.integrator,
                      _tables_to(backend, sim.boundaries), _tables_to(backend, sim.radiation_boundaries), sim.source, sim.strang_sources,
                      _tables_to(backend, sim.cooling), _turbulence_to(backend, sim.turbulence, g), sim.chemistry, sim.dual_energy, sim.floors, sim.cfl, sim.cfl_radiation, sim.cfl_particles,
                      sim.max_radiation_substeps, sim.hydro_enabled, sim.nscalars, mv(sim.U),
                      mv(sim.R), B, nhw, rw, cw, mw, sim.boris, gw,
                      sim.external_gravity, particles, _sink_workspace_to(backend, sim.sw),
                      deepcopy(sim.diag),
                      sim.flush_subnormals, deepcopy(sim.run), sim.t, sim.dt, sim.step)
    return _admit_state!(moved)
end

# A gas state that another processor may have written (`on_backend`, `load_checkpoint!`), made
# admissible to this one. A cell at the pressure floor whose internal energy is below the
# round-off of its kinetic energy holds the kinetic energy as the writer rounds it. An NVIDIA GPU,
# which fuses a multiply into the add that follows, rounds it otherwise, would read a pressure
# below zero and find no time step. Such a cell gets the kinetic energy of this processor, which is
# the floors at zero; every other keeps its bits, whatever the floors of `sim`. Not counted as a
# repair: the state was admissible where it was written.
function _admit_state!(sim::Simulation{T}) where {T}
    sim.hydro_enabled || return sim
    none = Floors{T}(ntuple(_ -> zero(T), fieldcount(Floors{T}))...)
    enforce_floors!(sim.U, sim.eos, sim.grid, none, sim.nscalars; bfield=sim.B,
                    backend=sim.hw.backend, eint_min=zero(T))
    return sim
end

# What a device step does not run, refused by name.
function _check_device(sim::Simulation)
    no(what) = throw(ArgumentError("on_backend: a device runs hydrodynamics, MHD (with or without a Boris correction), radiation, photochemistry, gravity, gravitating particles, sinks, radiative cooling, turbulence driving and supernova feedback; " *
                                   "this simulation has $what"))
    has_radiation(sim) && _check_radiation_device(no, sim)
    for ps in values(sim.particles), m in _physics(ps)
        _runs_on_device(m) ||
            no("particles :$(ps.name) of $(nameof(typeof(ps.type))), whose $(_device_name(m)) " *
               "runs on the CPU only")
    end
    sim.chemistry === nothing || _check_chemistry_device(no, sim.chemistry)
    # a user source runs in a cell kernel only as a `CellSource`
    src = sim.strang_sources
    src === nothing || src isa CellSource ||
        no("user sources (strang_sources) given as a function of the simulation, which loops " *
           "over the cells on the host; a device takes a CellSource")
    src isa CellSource && !isbits(src) &&
        no("a CellSource whose function is not isbits, which a device kernel cannot take")
    # cooling runs on a device, its table moved there with it (`_map_tables`)
    sim.cooling === nothing || _device_ready(sim.cooling) ||
        no("the cooling $(nameof(typeof(sim.cooling.f))) with $(nameof(typeof(sim.cooling.solver))), " *
           "which a device kernel cannot take: it is not isbits once its tables are moved " *
           "(`_map_tables`, `_kernel_form`)")
    # a kernel argument must be isbits on a device; `TabulatedEOS` moves its table there
    _device_ready(sim.eos) ||
        no("the equation of state $(nameof(typeof(sim.eos))), which a device kernel cannot take: " *
           "it is not isbits once its tables are moved (`_map_tables`, `_kernel_form`)")
    has_tiled_method(sim.reconstruction) ||
        no("the reconstruction $(nameof(typeof(sim.reconstruction))), which has no cell kernel")
    _check_device_boundaries(no, sim, sim.boundaries, nhydrovars(sim))
    return nothing
end

# The boundary conditions of a state of `nrows` rows, the gas or the radiation.
function _check_device_boundaries(no, sim::Simulation, boundaries::Boundaries, nrows::Int)
    for d in 1:3, side in 1:2
        sim.grid.active[d] || continue
        bc = facebc(boundaries, d, side)
        bc isa Union{Periodic,Outflow,Reflecting,Fixed,FunctionBC} ||
            no("a $(nameof(typeof(bc))) boundary, which has no cell kernel (a FunctionBC does)")
        bc isa FunctionBC || continue
        _device_ready(bc) ||
            no("a FunctionBC whose function a device kernel cannot take: it is not isbits " *
               "once its tables are moved (`_map_tables`, `_kernel_form`)")
        # A fill checks the function's rows by calling it on the host, which it cannot once
        # the table is on the device: check here, at the cell of this face the fill would take.
        # A function may be defined at its own face only.
        isbits(bc) && continue
        g = sim.grid
        cell = ntuple(e -> e != d ? 1 : side == 1 ? g.lo[d] - g.ng[d] : g.hi[d] + 1, 3)
        _check_rows(_tables_to(CPUThreads(), bc), nrows, g, cell, sim.t)
    end
    return nothing
end

# The group vectors (`SVec`) of the coupling are built from their entries as arguments, and
# past 32 of those Julia collects them in an array, which a kernel cannot.
const _MAX_DEVICE_GROUPS = 32

# What the radiation module reads in a kernel: its physics, its source and its boundaries.
function _check_radiation_device(no, sim::Simulation)
    phys = sim.radiation
    ngroups(phys) <= _MAX_DEVICE_GROUPS ||
        no("$(ngroups(phys)) radiation groups; a device kernel takes at most $_MAX_DEVICE_GROUPS")
    # the coupling solver of a multigroup or a dusty run; the grey driver has its own
    if !(ngroups(phys) == 1 && phys.dust isa NoDust)
        c = phys.coupling
        _runs_on_device(c) ||
            no("the matter-radiation coupling $(nameof(typeof(c)))$(_coupling_detail(c)), which " *
               "runs on the CPU only; a device takes BracketedCoupling with its default " *
               "root-finder, Brent(), or QuokkaCoupling with ArrowheadSolve()")
    end
    _device_ready(phys) ||
        no("the opacity $(nameof(typeof(phys.opacity))) or another part of its radiation physics " *
           "that a device kernel cannot take: it is not isbits once its tables are moved " *
           "(`_map_tables`, `_kernel_form`)")
    isbits(sim.source) ||
        no("a radiation source (`source`) whose function is not isbits, which a device kernel " *
           "cannot take")
    has_tiled_method(sim.radiation_reconstruction) ||
        no("the radiation reconstruction $(nameof(typeof(sim.radiation_reconstruction))), which " *
           "has no cell kernel")
    _check_device_boundaries(no, sim, sim.radiation_boundaries, nradvars(phys))
    return nothing
end
_coupling_detail(c::BracketedCoupling) = " with the root-finder $(nameof(typeof(c.root_finder)))"
_coupling_detail(c::QuokkaCoupling) = " with $(nameof(typeof(c.linsolve)))"
_coupling_detail(::AbstractCoupling) = ""

function _check_chemistry_device(no, ch::Photochemistry)
    _runs_on_device(ch.solver) ||
        no("the chemistry solver $(nameof(typeof(ch.solver))), which runs on the CPU only; a device " *
           "takes RosenbrockChem, the default, or BackwardEulerChem")
    isbits(ch.network) ||
        no("the network $(nameof(typeof(ch.network))), which is not isbits: a device kernel cannot take it")
    isbits(ch.emission) ||
        no("a photon source (`emission`) whose function is not isbits, which a device kernel " *
           "cannot take")
    return nothing
end
"""
    run!(sim; tmax, dtout = nothing, maxsteps = typemax(Int),
         outdir = nothing, basename = "data", output_precision = eltype(sim),
         verbose = true, callback = nothing)

Integrate to `tmax`.

  - `maxsteps` : stop once the simulation has taken this many steps in all (`sim.step`), those
    of earlier calls and of the run before a checkpoint included.
  - `dtout`    : if given (together with `outdir`), write a snapshot every
    `dtout` of simulation time; the step size is trimmed to land exactly on the
    output times.
  - `outdir`   : directory for VTK output (and the particle tables of
    [`write_particles`](@ref)); created if needed. The files are
    `<basename>_00000.vti`, `<basename>_00001.vti`, ... and go on after the snapshots that
    are part of this run: its own, and for a simulation restored by
    [`load_checkpoint!`](@ref) those up to the checkpoint. The opening state is written only
    if the last of them does not hold it already.
    No file of another run is replaced, such as those of an earlier execution of the same
    script, or of a copy of `sim` that went further: they are renamed with the ID of their
    run ([`run_id`](@ref)) to `<basename>_old<run ID>_00000.vti`, ..., so that `*_old*`
    matches all of them.
  - `output_precision` : `Float32` writes the VTK snapshots in single
    precision (see [`write_vtk`](@ref)); the state itself is unaffected.
  - `callback` : called as `callback(sim)` after each step. Return `false` to
    stop early.

Returns `sim`.
"""
function run!(sim::Simulation{T}; tmax, dtout=nothing, maxsteps::Integer=typemax(Int),
              outdir=nothing, basename::AbstractString="data",
              output_precision::Type{<:Union{Float32,Float64}}=T,
              verbose::Bool=true, callback=nothing) where {T}
    tend = T(tmax)
    sim.t < tend || throw(ArgumentError("tmax = $tmax is not after the current time $(sim.t)"))
    # `dtout` must move the clock at either end, or the loop would never end
    dtout === nothing || (sim.t + T(dtout) > sim.t && tend - T(dtout) < tend) ||
        throw(ArgumentError("dtout must be positive and above the round-off of the time, got $dtout"))
    writing = outdir !== nothing && dtout !== nothing
    step0 = sim.step
    nout = 0
    if outdir !== nothing
        mkpath(outdir)
        opening, aside = _open_series(sim, joinpath(outdir, basename))
        verbose && aside > 0 &&
            println("kept $aside file(s) of earlier runs in $outdir as $(basename)_old*")
        path(n) = joinpath(outdir, @sprintf("%s_%05d", basename, n))
        files = _write_snapshot(sim, path(opening), output_precision)
        # A continued run opens on the state its last snapshot holds: drop the second copy.
        # The files are compared, not their time and step, which a state edited in between
        # and a file cut off while it was written share with it.
        repeated = opening > 0 && all(files) do f
            _same_snapshot(f, path(opening - 1) * chopprefix(f, path(opening)))
        end
        repeated && foreach(rm, files)
        nout = repeated ? opening : opening + 1
    end
    # The output times are a running sum of `dtout`, in double precision so that a long series in
    # single precision does not drift. The one that should be `tend`, number `nlast`, is set to
    # it: otherwise a step of the round-off follows the last snapshot, or that snapshot is
    # missing. The tolerance on the number of intervals is the round-off of the two ends.
    kout, nlast, tsum = 1, 0.0, Float64(sim.t)
    if writing
        intervals = (Float64(tend) - tsum) / Float64(dtout)
        tol = max(sqrt(eps(T)), 4 * eps(tend) / Float64(dtout))
        abs(intervals - round(intervals)) <= tol && (nlast = round(intervals))
        tsum += Float64(dtout)
    end
    tout = !writing || kout == nlast ? tend : T(tsum)

    verbose && _print_header(sim, tend)
    t0 = time()
    while sim.t < tend && sim.step < maxsteps
        dt = timestep(sim)
        dt = min(dt, tend - sim.t)
        writing && (dt = min(dt, tout - sim.t))
        step!(sim, dt)
        # t + (tend - t) can round to an ulp off tend
        abs(tend - sim.t) <= 8 * eps(tend) && (sim.t = tend)

        if verbose && (sim.step % 10 == 0 || sim.t >= tend)
            @printf("  step %6d   t = %-12.6g dt = %-12.6g\n", sim.step, sim.t, sim.dt)
        end
        if writing && sim.t >= tout - 8 * eps(tout)
            _write_snapshot(sim, joinpath(outdir, @sprintf("%s_%05d", basename, nout)), output_precision)
            nout += 1
            kout += 1
            tsum += Float64(dtout)
            tout = kout == nlast ? tend : T(tsum)
        end
        if callback !== nothing && callback(sim) === false
            verbose && println("  stopped by callback")
            break
        end
    end
    if outdir !== nothing && !writing && sim.step > step0      # else the opening state is the last
        _write_snapshot(sim, joinpath(outdir, @sprintf("%s_%05d", basename, nout)), output_precision)
    end
    verbose && _print_summary(sim, sim.step - step0, time() - t0)
    return sim
end

# A snapshot of `run!`: the grid as VTK, and the particles, if any, as text tables. Returns
# the paths written.
function _write_snapshot(sim::Simulation, path, precision)
    sim.run.written += 1
    files = [write_vtk(sim, path; precision)]
    has_particles(sim) && append!(files, write_particles(sim, path))
    return files
end

# The summary of a call of `run!` that took `nsteps` steps in `elapsed` seconds. The counts of
# `sim.diag` below the first line are those of the simulation, earlier calls included.
function _print_summary(sim::Simulation, nsteps::Integer, elapsed)
    d = sim.diag
    ncell = prod(sim.grid.n)
    # The grid loops are threaded over (j, k) rows, so a run uses at most one
    # thread per row: a 1D run is serial whatever `julia -t` asked for.
    nthr = min(Threads.nthreads(), sim.grid.n[2] * sim.grid.n[3])
    total = nsteps == sim.step ? "" : " ($(sim.step) in total)"
    @printf("done: %d steps%s, t = %.6g, %.2f s (%.3g cell-updates/s) on %d thread%s\n",
            nsteps, total, sim.t, elapsed, elapsed > 0 ? ncell * nsteps / elapsed : 0.0,
            nthr, nthr == 1 ? "" : "s")
    # A handful of floor hits is normal wherever the solution genuinely reaches
    # vacuum (deep shadows, the interior of a blast). A count comparable to the
    # number of cell updates means the run is unphysical.
    d.dual_energy_cells > 0 &&
        @printf("note: %d cell stages took the internal energy from the entropy (dual energy)\n",
                d.dual_energy_cells)
    nfl = d.floors_hydro + d.floors_rad
    nfl > 0 && @printf("note: %d cell updates hit a positivity floor (%d gas, %d radiation)\n",
                       nfl, d.floors_hydro, d.floors_rad)
    d.floors_scalar > 0 &&
        @printf("note: %d cell updates clipped a negative mass scalar to zero\n", d.floors_scalar)
    if d.newton_cells > 0
        @printf("      implicit coupling: %.2f Newton iterations per cell, %d worst case, %d substeps\n",
                d.newton_iterations / d.newton_cells, d.newton_max, d.rad_substeps)
        # Not a note. A cell that exhausted `max_iterations` did not solve the
        # coupling, so the energy exchange in it is whatever the last iterate
        # happened to be.
        d.newton_failures > 0 &&
            @printf("WARNING: the implicit solve failed to converge in %d cell updates\n",
                    d.newton_failures)
    end
    if d.chem_cells > 0
        @printf("      photochemistry: %.2f solver steps per cell, %d worst case\n",
                d.chem_steps / d.chem_cells, d.chem_max)
        # As for the implicit coupling: the state of a cell that did not converge is
        # whatever the solver's last iterate was.
        d.chem_failures > 0 &&
            @printf("WARNING: the chemistry solve failed to converge in %d cell updates\n",
                    d.chem_failures)
    end
    if d.cool_cells > 0
        @printf("      cooling: %.2f solver steps per cell, %d worst case\n",
                d.cool_steps / d.cool_cells, d.cool_max)
        d.cool_failures > 0 &&
            @printf("WARNING: the cooling integration did not reach the end of its step in %d cell updates\n",
                    d.cool_failures)
    end
    return nothing
end

function _print_header(sim::Simulation, tend)
    g = sim.grid
    phys = has_radiation(sim) ? "radiation-hydrodynamics" :
           sim.hydro_enabled ? "hydrodynamics" : "radiation transport"
    println("Honghu: 3D ", phys)
    @printf("  grid %d x %d x %d (%dD), %s + %s, %d thread(s)\n",
            g.n[1], g.n[2], g.n[3], ndim(g),
            nameof(typeof(sim.reconstruction)), nameof(typeof(sim.integrator)),
            Threads.nthreads())
    @printf("  integrating from t = %g to t = %g\n", sim.t, tend)
end

# --- diagnostics -------------------------------------------------------------

"""
    conserved_totals(sim)

Volume integrals of the conserved quantities over the interior, returned as a
`NamedTuple` `(mass, momentum, energy_gas, energy_rad, energy_total, scalars)`.
`scalars` is a vector with the mass of each passive scalar, `sum(rho X_s) dV`,
and is empty without scalars. With MHD, `energy_gas` is the cells' total energy,
which then includes the magnetic energy. Useful as a conservation check; note that the
total energy is only conserved exactly when every boundary is periodic or
reflecting and there are no sources. On a device ([`on_backend`](@ref)) the sums are
its own reductions, equal to the host's to round-off.
"""
function conserved_totals(sim::Simulation)
    sim.U isa Array || return _conserved_totals_device(sim)
    g = sim.grid
    # in double precision: a running sum of 10^6 single-precision cells is wrong by 1e-4, and the
    # volume of a cell in cm^3 is out of the range of Float32
    dV = prod(Float64, g.dx)
    mass = px = py = pz = egas = erad = 0.0
    scalars = zeros(sim.nscalars)
    @inbounds for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]
        mass += sim.U[IRHO, i, j, k]
        px += sim.U[IMX, i, j, k]
        py += sim.U[IMY, i, j, k]
        pz += sim.U[IMZ, i, j, k]
        egas += sim.U[IEGAS, i, j, k]
        for s in 1:sim.nscalars
            scalars[s] += sim.U[scalar_index(s), i, j, k]
        end
        if has_radiation(sim)
            for gr in 1:ngroups(sim.radiation)
                erad += sim.R[gbase(gr)+IERAD, i, j, k]
            end
        end
    end
    (mass=mass * dV, momentum=(px * dV, py * dV, pz * dV),
     energy_gas=egas * dV, energy_rad=erad * dV,
     energy_total=(egas + erad) * dV, scalars=scalars .* dV)
end

# The same as one reduction on the device for the gas, and one for the radiation.
function _conserved_totals_device(sim::Simulation)
    N = nhydrovars(sim)
    dV = prod(Float64, sim.grid.dx)
    box = interior_box(sim.grid)
    s = launch_reduce(_tadd, ntuple(_ -> 0.0, N), sim.hw.backend, box, _state_rows, sim.U,
                      Val(N)) .* dV
    erad = has_radiation(sim) ?
           launch_reduce(+, 0.0, sim.hw.backend, box, _erad_total, sim.R,
                         Val(ngroups(sim.radiation))) * dV : 0.0
    return (mass=s[IRHO], momentum=(s[IMX], s[IMY], s[IMZ]), energy_gas=s[IEGAS],
            energy_rad=erad, energy_total=s[IEGAS] + erad,
            scalars=[s[scalar_index(q)] for q in 1:sim.nscalars])
end
@inline _state_rows(i, j, k, U, nv) = map(Float64, _load_rows(U, nv, i, j, k))
@inline _erad_total(i, j, k, R, nv) = Float64(_erad_cell(i, j, k, R, nv))

# The radiation energy density of a cell, summed over its groups.
@inline function _erad_cell(i, j, k, R::AbstractArray{T}, ::Val{NG}) where {T,NG}
    er = zero(T)
    @inbounds for gr in 1:NG
        er += R[gbase(gr)+IERAD, i, j, k]
    end
    return er
end

"""
    primitives(sim)

A fresh `(NHYDRO + sim.nscalars, nx, ny, nz)` array of interior primitive variables
`(rho, vx, vy, vz, p)`, followed by one row per mass scalar. Those rows hold the
conserved density `rho X_s`, not the mass fraction `X_s`, exactly as the
reconstruction sees them. Convenience for analysis and plotting. A host `Array`,
also for a simulation on a device.

Does not modify `sim`. This is load-bearing, not incidental: it used to apply
the positivity floors to `sim.U` as a side effect, so a run that was plotted
every ten steps and one that was not could quietly disagree.
"""
function primitives(sim::Simulation{T}) where {T}
    g = sim.grid
    # in the precision of the state, which the sweeps' own array may not have
    prim = _flux_precision(sim.hw) === T ? sim.hw.prim : similar(sim.U)
    cons2prim!(prim, sim.U, sim.eos, g, sim.nscalars; bfield=sim.B, backend=sim.hw.backend)
    _host_array(prim[:, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]])
end

"""
    gas_temperature(sim)

A fresh `(nx, ny, nz)` array of gas temperatures over the interior. With
`chemistry` it is the network's temperature, [`network_temperature`](@ref) of the
cell's species and internal energy, because the constant-`mu` equation of state
is wrong in partially ionized gas; otherwise it is the equation of state's.
"""
function gas_temperature(sim::Simulation{T}) where {T}
    g = sim.grid
    ch = sim.chemistry
    dst = similar(sim.U, T, g.n...)
    if ch === nothing
        launch!(sim.hw.backend, interior_box(g), _temperature_cell!, dst, sim.U, sim.eos, sim.B, g.ng)
    else
        launch!(sim.hw.backend, interior_box(g), _network_temperature_cell!, dst, sim.U, ch.network,
                sim.B, g.ng)
    end
    return _host_array(dst)
end

@inline function _network_temperature_cell!(i, j, k, out, U, net, B, ng)
    u = getstate(U, Val(NHYDRO), i, j, k)
    n = ntuple(s -> @inbounds(U[scalar_index(s), i, j, k]) / species_mass(net, s), Val(nspecies(net)))
    @inbounds out[i-ng[1], j-ng[2], k-ng[3]] =
        network_temperature(net, n, internal_energy(u) - magnetic_energy(B, i, j, k))
    return nothing
end

@inline function _temperature_cell!(i, j, k, out, U, eos, B, ng)
    u = getstate(U, Val(NHYDRO), i, j, k)
    @inbounds out[i-ng[1], j-ng[2], k-ng[3]] =
        temperature(eos, u[IRHO], internal_energy(u) - magnetic_energy(B, i, j, k))
    return nothing
end

"""
    radiation_temperature(sim)

A fresh `(nx, ny, nz)` array of radiation temperatures `(E_rad / a_rad)^(1/4)`, with
`E_rad` the sum over the frequency groups.
"""
function radiation_temperature(sim::Simulation{T}) where {T}
    has_radiation(sim) || throw(ArgumentError("radiation is not enabled"))
    g = sim.grid
    dst = similar(sim.R, T, g.n...)
    launch!(sim.hw.backend, interior_box(g), _rad_temperature_cell!, dst, sim.R, sim.radiation.a_rad,
            g.ng, Val(ngroups(sim.radiation)))
    return _host_array(dst)
end

# The radiation temperature is set by the *total* energy density: the Planck fractions sum
# to one, so a_rad T^4 is the sum over groups. Reading group 1 alone would report the
# temperature of one bin.
@inline function _rad_temperature_cell!(i, j, k, out, R::AbstractArray{T}, arad, ng, nv::Val) where {T}
    er = _erad_cell(i, j, k, R, nv)
    @inbounds out[i-ng[1], j-ng[2], k-ng[3]] = sqrt(sqrt(max(er, zero(T)) / arad))
    return nothing
end
