# How to set up a simulation

This guide shows how to build a [`Simulation`](reference/simulation.qmd#Simulation): from a built-in problem, or from your own grid, initial conditions and boundaries, and then how to add each piece of physics. Every block runs as written after `using Honghu`. The equations and methods behind each option are on the Physics pages, starting from the [Overview of the methods](overview.md).

## Run a built-in problem or an example

Every function in `Honghu.Problems` returns `(sim, tmax)`: a simulation with its initial conditions set, and the end time of the test. Keywords other than the problem's own go to `Simulation`, so any numerical option can be changed:

```julia
using Honghu
sim, tmax = Honghu.Problems.sod_shock_tube(n = 512, riemann = LLF(), reconstruction = PLM())
run!(sim; tmax)
```

[Test problems](verification.md) lists every problem with what it tests. The scripts in [`examples/`](https://github.com/chongchonghe/Honghu.jl/tree/main/examples) run these problems and post-process them. From a clone of the repository:

```bash
julia --project=. -t auto examples/sod_1d.jl              # writes sod.png, sod.txt and sod_exact.txt
julia --project=. -t auto examples/sod_1d.jl 1024         # positional arguments, here the resolution
julia --project=. -t auto examples/sod_1d.jl --no-plot    # data only, for batch jobs
julia --project=. -t auto examples/sod_1d.jl --outdir=run # write everything into run/
```

An example writes a figure when Plots can be loaded, and its data files in any case.

## Set up your own problem

### The grid and the numerical method

`n` is the number of cells along each direction, and a direction with one cell is inactive, so a 2D problem is `n = (nx, ny, 1)`. The box runs from `xlo` to `xhi`. The numerical method is chosen by keywords, each with a default:

```julia
using Honghu
sim = Simulation(n = (128, 64, 1), xlo = (0.0, 0.0, 0.0), xhi = (2.0, 1.0, 1.0),
                 eos = IdealGas(gamma = 1.4),
                 boundaries = Boundaries(Periodic()),
                 reconstruction = PLM(VanLeer()),   # PCM(), PLM(limiter) or PPM() (the default)
                 riemann = HLLC(),                  # HLLC() (the default) or LLF()
                 integrator = SSPRK2(),             # ForwardEuler(), SSPRK2() (the default) or SSPRK3()
                 flattening = false,                # true: Quokka's shock flattening (PLM and PPM)
                 cfl = 0.6)                         # the default in 2D (0.3 per active direction)
```

`flattening = true` drops a cell's reconstruction toward first order where it sits in a strong, steep, converging pressure jump, as Quokka always does. It is off by default so that earlier results stay the same; turn it on for strong shocks with PLM or PPM, and to compare with Quokka. It runs on a GPU too (`Honghu.on_backend`), where the Riemann kernel flattens the interface states as it reads them.

### Single precision, for speed on a GPU

A run in single precision is several times as fast on a GPU with few double-precision units, such as an NVIDIA RTX or GeForce card. `T = Float32` puts the whole hydrodynamic run in single precision; `flux_precision = Float32` keeps the conserved state in double precision and computes only the fluxes in single, which conserves mass and energy as `Float64` does:

```julia
using Honghu
fast, tmax = Honghu.Problems.sedov_blast(n = 64, T = Float32)                  # single precision
safe, tmax = Honghu.Problems.sedov_blast(n = 64, flux_precision = Float32)     # mixed precision
run!(fast; tmax)
```

Take single precision for shocks, instabilities and turbulence at moderate Mach numbers; mixed precision for long runs and where the energy budget matters; and `Float64` for waves weaker than about $10^{-4}$ of the background, for the temperature of gas above about Mach 100 (mixed precision gets its pressure to 0.03% at Mach 100 and 2.5% at Mach 1000), and with MHD, radiation or chemistry. Choose units in which the density, the velocity and the box are of order one, since `Float32` ends at $10^{\pm38}$. [Precision](hydrodynamics.md#precision) has the reasons and [the results](tests-hydrodynamics.md#single-and-mixed-precision) of both. On a CPU neither is meant to be faster.

### Cold gas in fast motion

Where the kinetic or the magnetic energy is far above the internal energy (a Mach number above about 100, or a plasma $\beta$ below about $10^{-4}$, an estimate from the same ratio of energies), turn on the [dual energy formalism](hydrodynamics.md#dual-energy), for hydrodynamics or MHD:

```julia
using Honghu
sim = Simulation(n = (128, 1, 1), boundaries = Boundaries(Periodic()),
                 reconstruction = PLM(), dual_energy = DualEnergy())
set_initial_conditions!(sim) do x, y, z
    (rho = 1.0, vx = sinpi(2x), p = 6e-7)       # Mach 1000
end
run!(sim; tmax = 0.1)
```

It keeps the temperature and gives up exact conservation of energy, so compare `conserved_totals(sim).energy_gas` before and after. If strong shocks into cold gas lose too much, pass a smaller threshold, `DualEnergy(eta = 3e-3)`. At Mach 100 the default still leaves a few cells wrong, and at Mach 30 it changes little ([the range](hydrodynamics.md#dual-energy)); a larger `eta` helps there if the flow has no strong shocks. A `Fixed` or `FunctionBC` state and a `CellSource` are written as without it; so is a boundary condition of your own. `sim.diag.dual_energy_cells` counts the cell updates that used the entropy. A step at $64^3$ on one CPU thread costs about 1.6 times as much with hydrodynamics and 1.2 times with MHD (`docs/make_figures.jl dual_energy`), and on a GPU about 1.1 times with either ([Speed against AthenaK](performance.md#speed-against-athenak)).

### The initial conditions

[`set_initial_conditions!`](reference/simulation.qmd#set_initial_conditions-bang) calls a function of the cell centre that returns the primitive variables as a `NamedTuple`. `rho` and one of `p` or `T` are required; the velocity defaults to zero:

```julia
set_initial_conditions!(sim) do x, y, z
    r2 = (x - 0.5)^2 + (y - 0.5)^2
    (rho = r2 < 0.01 ? 10.0 : 1.0, p = 1.0, vx = 1.0)
end
run!(sim; tmax = 0.5)
```

The other keys are `Erad` or `Trad` and `Fx`, `Fy`, `Fz` for radiation, `X` for passive scalars, and `bx`, `by`, `bz` for a magnetic field; the reference entry lists them with their defaults.

### Boundary conditions

`Boundaries(bc)` puts one condition on all six faces; `Boundaries(x, y, z)` takes a `(low, high)` pair per direction. The conditions are `Periodic()`, `Outflow()` (a copy of the adjacent cell), `Reflecting()`, `Fixed(state)` and `FunctionBC(f)`. `Fixed` and `FunctionBC` take the *conserved* state, $(\rho, \rho v_x, \rho v_y, \rho v_z, E)$ for the gas. A supersonic inflow from the left:

```julia
rho, v, p, gamma = 1.0, 3.0, 1.0, 1.4
inflow = Fixed((rho, rho * v, 0.0, 0.0, p / (gamma - 1) + rho * v^2 / 2))
sim = Simulation(n = (128, 64, 1), xhi = (2.0, 1.0, 1.0), eos = IdealGas(; gamma),
                 boundaries = Boundaries((inflow, Outflow()), (Reflecting(), Reflecting()),
                                         (Outflow(), Outflow())))
set_initial_conditions!(sim) do x, y, z
    (rho = 1.0, p = 1.0)
end
run!(sim; tmax = 0.2)
```

The radiation has its own conditions, `radiation_boundaries`, which default to `boundaries`.

On a GPU ([`on_backend`](reference/simulation.qmd#on_backend)) every built-in condition runs as a cell kernel. A `FunctionBC` is then called inside the kernel, once per ghost cell, so its function must be one a device can compile and take as an argument: it allocates nothing and holds only numbers and tuples (`isbits`), not an array. A callable struct that reads a table can run too: see [`FunctionBC`](reference/simulation.qmd#FunctionBC). `on_backend` refuses any other function that holds an array, and a condition of your own (a `BoundaryCondition` with a `fill_face!` method), which fills whole slabs on the host; write it as a `FunctionBC`. A transcendental function (`exp`, `sin`) is the device's own there and may differ from the CPU's in the last bit. The functions of radiation and photochemistry are called inside kernels too, and the same rules hold for them: a `UserOpacity`, a radiation `source` and the `emission` of `Photochemistry`.

### Units

Honghu has no built-in units: every constant is given by you. Work in code units, as most built-in problems do, or in CGS with the constants of `Honghu.CGS`. In CGS, the specific heat of an ideal gas of mean molecular weight $\mu$ is `cv_from_mu`:

```julia
const CGS = Honghu.CGS
eos = IdealGas(gamma = 5/3, cv = cv_from_mu(0.6, 5/3))   # erg g^-1 K^-1, for mu = 0.6
CGS.c_light, CGS.a_rad, CGS.k_B, CGS.G_grav              # the constants are in CGS.*
```

## Add radiation

### A grey run

Pass a [`RadiationPhysics`](reference/radiation.qmd#RadiationPhysics) with the speed of light `c`, the reduced speed of light `chat`, the radiation constant `a_rad` and an opacity law. The initial radiation energy defaults to $a_r T^4$, in equilibrium with the gas. A 3D run in CGS that writes snapshots for ParaView:

```julia
using Honghu
const CGS = Honghu.CGS
rad = RadiationPhysics(c = CGS.c_light, chat = 1e-2 * CGS.c_light, a_rad = CGS.a_rad,
                       opacity = ConstantOpacity(0.4))
sim = Simulation(n = (32, 32, 32), xhi = (1e15, 1e15, 1e15),
                 eos = IdealGas(gamma = 5/3, cv = cv_from_mu(0.6, 5/3)),
                 radiation = rad, boundaries = Boundaries(Outflow()))
set_initial_conditions!(sim) do x, y, z
    (rho = 1e-20, T = 10.0)
end
run!(sim; tmax = 1e5, outdir = "out", dtout = 2e4)
```

The opacity laws are `ConstantOpacity`, `PowerLawOpacity` ($\kappa \propto \rho^m T^n$), `UserOpacity` (any function of $\rho$ and $T$) and, for groups, `FrequencyOpacity`. `ConstantOpacity(planck = ..., energy = ..., flux = ...)` sets the three means separately; a pure scatterer has zero Planck and energy means.

### Frequency groups

Pass `groups`, a [`RadiationGroups`](reference/radiation.qmd#RadiationGroups) of $N_g + 1$ increasing edges, and `k_B` in the units of the problem. `energy_unit` turns an edge into an energy: `CGS.h_planck` for edges in Hz, or `1` for edges in units of $k_B T$, as in the unit-free problems.

```julia
RadiationGroups([0.1, 1.0, 5.0, 20.0])                                # three groups, edges in units of k_B T
RadiationGroups(6e10, 6e14, 4; energy_unit = Honghu.CGS.h_planck)     # four log-spaced groups, edges in Hz
RadiationGroups(6e10, 6e14, 4; spacing = :linear)                     # linear spacing; :log is the default
```

The outermost edges are integration limits: the first group takes everything below `edges[1]` and the last everything above `edges[end]`. A frequency-dependent opacity is a `FrequencyOpacity` of $(\nu, \rho, T)$, evaluated at the geometric mean of each group's edges:

```julia
using Honghu
const CGS = Honghu.CGS
groups = RadiationGroups(6e10, 6e14, 4; energy_unit = CGS.h_planck)
rad = RadiationPhysics(c = CGS.c_light, a_rad = CGS.a_rad, k_B = CGS.k_B,
                       groups = groups, beta_order = 0,
                       opacity = FrequencyOpacity((nu, rho, T) -> 2000.0 * (nu / 4e13)^-2))
sim = Simulation(n = (64, 1, 1), xhi = (20.0, 1.0, 1.0), radiation = rad, hydro = false,
                 eos = IdealGas(gamma = 5/3, cv = 1.0), boundaries = Boundaries(Outflow()))
set_initial_conditions!(sim) do x, y, z
    (rho = 1e-3, T = 300.0, Erad = CGS.a_rad * 300.0^4)
end
run!(sim; tmax = 1e-8)
field(sim, :Erad_2)    # the second group; field(sim, :Erad) is the sum over the groups
```

A scalar `Erad` in the initial conditions is the total, split over the groups by a Planck spectrum at $T_\mathrm{rad} = (E/a_r)^{1/4}$. A `Fixed` radiation boundary is the one place where all $4N_g$ components are written out, $(E_1, F_{x,1}, F_{y,1}, F_{z,1}, E_2, \dots)$; [`marshak_vaytet`](reference/problems.qmd#marshak_vaytet) builds one with `planck_fractions`.

### Choose the reduced speed of light

Two ratios say whether a setup is in the regime the equations describe ([Radiation transport](radiation.md#the-reduced-speed-of-light)):

- $\hat c/\max(|v| + c_s)$: the reduced speed of light must still outrun every fluid signal, by a factor of about 20. A lower $\hat c$ allows a longer radiation step, but it slows dynamic diffusion by $\hat c/c$. Use $\hat c = c$ where a diffusion time matters.
- $a_r T^4/(\rho c_v T)$, radiation energy over gas energy: the equations are first order in $v/c$, and a radiation field that dominates the gas by many orders of magnitude accelerates it beyond what they describe. The ratio grows as $T^3/\rho$: at $10^5$ K the gas dominates only above $\rho \approx 4\times10^{-8}$ g cm$^{-3}$.

A hydrodynamic step takes at most `max_radiation_substeps` radiation substeps (10 by default) and is shortened if it would need more. [`examples/radiating_blast_3d.jl`](https://github.com/chongchonghe/Honghu.jl/blob/main/examples/radiating_blast_3d.jl) checks both ratios at start-up.

### Use the adaptive reduced speed of light

Give `chat` as the global reduction $\phi_0 c$ and add `chat_limiter = StabilityBound()`. Each cell and group then runs at the largest $\phi$ that is stable, and the time step stays that of $\phi_0$:

```julia
using Honghu
sim, tmax = Honghu.Problems.radhydro_shock(n = 128, chat_limiter = StabilityBound())
run!(sim; tmax)
```

`StabilityBound(energy_step = true)` also shortens the step where the heat capacity of the radiation caps $\phi$, never below the Courant step at $\hat c = c$; it improves accuracy, while stability does not require it. The limiter does not combine with `wavespeed_correction = true` or with photochemistry.

### Choose a coupling solver

With $N_g \ge 2$ groups, `coupling` selects the solver of the implicit exchange ([Matter-radiation coupling](radiation.md#matter-radiation-coupling)). The default, `BracketedCoupling()`, is the one to use. `QuokkaCoupling()` is Quokka's Newton iteration, and `AdaptiveCoupling()` is an error-controlled reference that is 12 to several hundred times slower:

```julia
using Honghu
groups = RadiationGroups([0.1, 1.0, 5.0, 20.0])
rad = RadiationPhysics(c = 1.0, a_rad = 1.0, opacity = ConstantOpacity(1e3),
                       groups = groups, coupling = QuokkaCoupling())
```

A cell whose solve reaches `max_iterations` is counted as a Newton failure in the summary `run!` prints, and in `sim.diag`, and the run goes on. A grey run without dust uses its own $2\times2$ Newton iteration and ignores `coupling`.

### Couple the radiation to dust

`dust = BateKetoDust(coefficient = ...)` couples the radiation to dust at its own temperature, and the dust to the gas by collisions. The opacity is then the dust's, the gas has none, and the coupling solver must be the default. [`rad_dust`](reference/problems.qmd#rad_dust) is Quokka's test, in CGS:

```julia
using Honghu
sim, tmax = Honghu.Problems.rad_dust()
run!(sim; tmax)
```

## Add a magnetic field

`mhd = true` evolves ideal MHD with constrained transport. The boundaries must be periodic or outflow, and the reconstruction PCM, PLM or PPM. The field is in units in which the magnetic pressure is $|\mathbf{b}|^2/2$. Set it with the keys `bx`, `by`, `bz`, which are exactly divergence-free when each component is constant along its own direction (a uniform field, for example). Any other field should come from a vector potential, whose discrete curl is divergence-free to round-off. A field loop advected across a periodic box:

```julia
using Honghu
sim = Simulation(n = (64, 64, 1), xlo = (-1.0, -0.5, 0.0), xhi = (1.0, 0.5, 1.0),
                 eos = IdealGas(gamma = 5/3), mhd = true, boundaries = Boundaries(Periodic()))
A(x, y, z) = (0.0, 0.0, 1e-3 * max(0.3 - sqrt(x^2 + y^2), 0.0))
set_initial_conditions!(sim; vector_potential = A) do x, y, z
    (rho = 1.0, p = 1.0, vx = 2.0, vy = 1.0)
end
run!(sim; tmax = 0.5)
maximum(abs, Honghu.divergence_b(sim))   # stays at round-off
```

The Riemann solver is `HLLD()` by default; `LLFMHD()` and `HLLMHD()` are the alternatives. `field(sim, :bx)` and `field(sim, :magnetic_pressure)` read the field.

`reconstruct_eint = true` reconstructs the specific internal energy instead of the pressure, as Quokka does by default. Together with `flattening = true` it makes PLM and PPM agree with Quokka to round-off, and it damps a grid-scale checkerboard that the pressure reconstruction lets grow at a strong, unresolved contact.

### Use the Boris correction

Where a strong field threads light gas, the Alfvén speed there sets the step of the whole grid. `boris = AdaptiveBoris(c_B0)` adds an extra inertia only in the cells whose signal speed does not fit the step that a global correction with speed $c_{B0}$ would allow, so the step grows to that of the global correction and the rest of the grid still evolves by ideal MHD. `GlobalBoris(c_B0)`, the classical correction in every cell, and `RempelBoris(c_B0)` are there for comparison, and `GlobalBoris(Inf)` is ideal MHD with the same rule for the step. A dense gas beside a light, magnetised one, where ideal MHD at the same Courant number would need about fifty times more steps:

```julia
using Honghu
sim = Simulation(n = (512, 1, 1), xhi = (2.0, 1.0, 1.0), eos = IdealGas(gamma = 5/3),
                 mhd = true, boris = AdaptiveBoris(2.0),
                 reconstruct_eint = true, flattening = true,
                 boundaries = Boundaries(Outflow()))
set_initial_conditions!(sim) do x, y, z
    (rho = x < 1 ? 1.0 : 1e-4, p = 0.006, bx = 1.0, vy = 1e-3 * exp(-((x - 0.5) / 0.05)^2))
end
run!(sim; tmax = 0.3)
gA, _ = field(sim, :gamma_A)      # 1 in the dense gas, above 1 in the light gas
```

- With a correction `cfl` defaults to `0.9/D`, `D` the number of active directions: the step is one bound over all directions, and HLLD with SSP-RK2 grows a grid-scale checkerboard once the sum of the directional Courant numbers exceeds 1.
- Where a light, corrected gas meets a dense one across a cell, set `reconstruct_eint = true` and `flattening = true`, as in the example; without them PPM can grow a checkerboard at the contact and lose the pressure of a cell there.
- `field(sim, :gamma_A)` is $1 + \rho_A/\rho$, with the $\rho_A$ of the last step. A checkpoint does not hold $\rho_A$, so after `load_checkpoint!` the field is NaN until the next step sets it; the run continues as if it had not stopped.
- Gravity (self-gravity or `external_gravity`) and `strang_sources` act through the extra inertia: write a source as with no Boris, and its momentum change is divided by $\gamma_A$ ([Boris correction](boris.md#momentum-sources)).
- Radiation runs with the correction, and its force acts through the extra inertia too: the impulse of the matter-radiation coupling is divided by $\gamma_A$ in the velocity, so a corrected cell conserves $(\rho + \rho_A)\mathbf u + \sum_g\mathbf F_g/(c\hat c_g)$ rather than the physical momentum ([Boris correction](boris.md#the-radiation-force)). Nothing changes in the setup; a magnetised gas pushed by a radiation flux:

  ```julia
  using Honghu
  rad = RadiationPhysics(c = 10.0, chat = 2.0, a_rad = 1.0, opacity = ConstantOpacity(5.0),
                         beta_order = 1)
  sim = Simulation(n = (64, 1, 1), eos = IdealGas(gamma = 5/3), mhd = true,
                   boris = AdaptiveBoris(1.0), radiation = rad,
                   boundaries = Boundaries(Periodic()))
  set_initial_conditions!(sim) do x, y, z
      (rho = 1 + 0.9 * sinpi(2x), p = 0.1, bx = 2.0, Erad = 1.0, Fx = 3.0)
  end
  run!(sim; tmax = 0.2)
  ```

- Photoionization chemistry also runs with the correction; it moves no momentum, so it is unchanged by it.

The test problems of the Boris paper, each against ideal MHD on the same grid, run with

```bash
julia --project=. -t 8 examples/boris_paper.jl --outdir=DIR [section ...]
```

## Add self-gravity and particles

### Self-gravity

`gravity = SelfGravity(G = ...)` adds the gravity of the gas. The boundaries of the potential follow those of the gas: with any periodic direction the potential is periodic there and zero on the other faces, and with none it is the isolated potential. On the CPU the solver takes its transforms from FFTW, a package that you add to your environment and load; on a GPU the device's own package has them already. A cold sphere collapsing in an isolated box:

```julia
using Honghu, FFTW
FFTW.set_num_threads(Threads.nthreads())     # one unless told otherwise
sim = Simulation(n = 32, xlo = (-1.0, -1.0, -1.0), xhi = (1.0, 1.0, 1.0),
                 gravity = SelfGravity(G = 1.0), boundaries = Boundaries(Outflow()))
set_initial_conditions!(sim) do x, y, z
    (rho = sqrt(x^2 + y^2 + z^2) < 0.5 ? 1.0 : 1e-3, p = 1e-3)
end
run!(sim; tmax = 0.3)        # the free-fall time is 0.54
phi, _ = field(sim, :phi)   # also :gx, :gy, :gz
```

The default solver keeps a potential, and the multigrid stops, at `reltol = 1e-5`. A test that wants a tighter solve must lower `abstol` as well, because the stricter of the two decides. In CGS, `G = Honghu.CGS.G_grav`.

The default, `solver = :auto`, skips the solve while the previous potential still meets the tolerance, and otherwise solves by fast Fourier transform. `solver = :fft` never skips. `solver = :multigrid` needs no FFTW; it is slower where the density changes much in a step (times in [Performance](performance.md#on-a-gpu)), and in 3D an isolated potential needs every `n` to be a multiple of 8 with it.

[The FFT solver and the choice of solver](gravity.md#the-fft-solver-and-the-choice-of-solver) says what differs.

### A uniform gravitational field

`external_gravity = (gx, gy, gz)` adds a uniform acceleration, alone or with `gravity`. A component along an inactive direction must be zero. A gas held up by its pressure needs ghost cells that hold it up too: an `Outflow` boundary copies the last cell, the pressure gradient across the face is lost, and the gas drains out. Hold the ghost cells at the equilibrium with a `FunctionBC`, which returns the conserved state `(rho, rho vx, rho vy, rho vz, E)`. An isothermal atmosphere along $y$, with scale height $H = c_s^2/g = 1$:

```julia
using Honghu
gamma = 5 / 3
atmosphere(y) = exp(-y)                               # rho; p = rho c_s^2 with c_s = 1
hydrostatic = FunctionBC((x, y, z, t) -> (atmosphere(y), 0.0, 0.0, 0.0, atmosphere(y) / (gamma - 1)))
sim = Simulation(n = (64, 128, 1), xhi = (2.0, 4.0, 1.0), eos = IdealGas(; gamma),
                 external_gravity = (0.0, -1.0, 0.0), reconstruction = PLM(),
                 boundaries = Boundaries((Periodic(), Periodic()), (hydrostatic, hydrostatic),
                                         (Periodic(), Periodic())))
set_initial_conditions!(sim) do x, y, z
    (rho = atmosphere(y), p = atmosphere(y))
end
run!(sim; tmax = 5.0)
gy, _ = field(sim, :gy)                               # -1 everywhere
```

A gas at rest in a field keeps a small spurious flow, which converges at second order. Use `PLM()` or `integrator = SSPRK3()` for a stratified gas: with the default PPM and SSP-RK2 the flow grows to Mach numbers of 0.01 or more and does not converge. `Problems.isothermal_atmosphere` and `Problems.bonnor_ebert` are the two built-in equilibria.

### Particles

Particles are added by type. `Gravitating()` is a point mass that gravitates with the gas (Quokka's CIC particle); it needs self-gravity, and periodic, outflow or reflecting boundaries. Its components are `mass`, `vx`, `vy` and `vz`, and a keyword of [`add_particles!`](reference/particles.qmd#add_particles-bang) is one value for all the new particles or one per particle:

```julia
using Honghu, FFTW
sim = Simulation(n = 32, xlo = (-1.0, -1.0, -1.0), xhi = (1.0, 1.0, 1.0),
                 gravity = SelfGravity(G = 1.0), particles = (Gravitating(),),
                 boundaries = Boundaries(Outflow()))
set_initial_conditions!(sim) do x, y, z
    (rho = 1e-3, p = 1e-3)
end
add_particles!(sim, :gravitating; x = [-0.25, 0.25], y = 0.0, z = 0.0, mass = 1.0, vy = [-1.0, 1.0])
run!(sim; tmax = 0.2, outdir = "nbody", dtout = 0.1)   # a particle table next to each snapshot
sim.particles.gravitating.x
```

With `hydro = false` the gas does not move but still gravitates; with zero density as well, the run is pure N-body, as in [`binary_orbit`](reference/problems.qmd#binary_orbit). Two populations of one type need two names, `particles = (Gravitating(), Gravitating(name = :dark))`.

`Sink()` is a gravitating particle that also accretes the gas around it and forms where the gas is Jeans unstable (Quokka's sink particle, [Sink particles](particles.md#sink-particles)). It needs a 3D simulation with `hydro = true` and self-gravity. Sinks form on their own; here one forms at the peak of a Jeans-unstable clump, in the cell that holds the maximum, and then accretes:

```julia
using Honghu, FFTW
sim = Simulation(n = 32, xlo = (-1.0, -1.0, -1.0), xhi = (1.0, 1.0, 1.0),
                 gravity = SelfGravity(G = 1.0), particles = (Sink(),),
                 boundaries = Boundaries(Periodic()))
c = 1 / 32                                   # the centre of the cell above the origin
set_initial_conditions!(sim) do x, y, z
    r2 = (x - c)^2 + (y - c)^2 + (z - c)^2
    (rho = 0.01 + exp(-r2 / 0.02), p = 1e-2)
end
run!(sim; tmax = 0.5)
sinks = sim.particles.sink
sinks.mass, sinks.mdot, sim.diag.sinks_formed
```

`Sink(creation_start_time = Inf)` turns formation off, for sinks placed with `add_particles!` alone; `r_acc` is the accretion radius in cells (3, Quokka's), `kernel = :uniform` spreads the accretion equally over the cube of $(2r_{\rm acc}+1)^3$ cells, and with MHD `max_alfven_speed` keeps accretion from raising the Alfven speed above it. `sim.diag` counts the mass accreted and the sinks formed.

### Supernova feedback

`MassiveStar(; scheme)` is a star that explodes as a supernova at the end of the step in which its `death_time` falls ([Particles §4](particles.md#supernova-feedback)). The scheme is `SNThermalOrThermalMomentum()`, the default, or `SNThermalOnly()`; both take the supernova energy `E_sn` and the ejecta mass `M_ej`, and the first also the terminal momentum `p_term`, in CGS. The run must be 3D, have gas, use `T = Float64` and cubic cells, and hold one particle type with supernova feedback, and a remnant should cool, so it goes with [radiative cooling](#add-radiative-cooling). A star of 20 $M_\odot$ that explodes after 0.1 Myr in gas of $n_{\rm H} = 1$ cm$^{-3}$, at 8 pc resolution:

```julia
using Honghu
const CGS = Honghu.CGS
table = read_cooling_table()
L = 128 * CGS.parsec
sim = Simulation(n = 16, xlo = (-L/2, -L/2, -L/2), xhi = (L/2, L/2, L/2),
                 eos = TabulatedEOS(table), cooling = Cooling(ResampledCooling(table)),
                 boundaries = Boundaries(Periodic()), flattening = true,
                 cfl = 0.3,                # so that the first step ends before `tmax`
                 particles = (MassiveStar(scheme = SNThermalOrThermalMomentum()),))
rho = 1.0 * CGS.m_u / 0.716                                  # n_H = 1 with X_H = 0.716
set_initial_conditions!((x, y, z) -> (rho = rho, T = 1e3), sim)
add_particles!(sim, :star; x = 4 * CGS.parsec, y = 4 * CGS.parsec, z = 4 * CGS.parsec,
               mass = 20 * CGS.M_sun, death_time = 0.1e6 * CGS.year)
run!(sim; tmax = 0.3e6 * CGS.year)
sim.particles.star.stage, sim.diag.supernovae                # ([2], 1): SN_REMNANT, one supernova
radial_momentum(sim, (4, 4, 4) .* CGS.parsec) / (CGS.M_sun * 1e5)   # M_sun km/s
```

New stars start as `SN_PROGENITOR`; a star whose `death_time` has passed explodes at the end of the next step, and the step before it is not shortened to end there. In quiet gas the default step can be longer than the time to the explosion, or the whole run: take a smaller `cfl`, or pass `step!` its step. `sim.diag` counts the supernovae, and the ejecta and the energy lost across a non-periodic face. [`sn_remnant`](reference/problems.qmd#sn_remnant) builds the remnant test of the [particle test problems](tests-particles.md#supernova-remnants-in-a-uniform-medium), with the star exploding at $t = 0$.

## Add photoionization chemistry

`chemistry = Photochemistry(network; emission)` evolves a chemical network in every cell after each radiation substep, with the ionizing photons in the first radiation band. The species are passive scalars, set with the key `X` in the order of the network's species. The networks' rates are in CGS, and a simulation with chemistry needs the standard reduced speed of light, `beta_order = 0`, zero thermal opacity, and $\gamma = 5/3$; it refuses anything else. Set `Erad = 0` in the initial conditions, or the default $a_r T^4$ fills the box with ionizing photons. The emission is a function of position and time, in photons per cm$^3$ per second, and is called from several threads, so it must not change any shared state. An H II region around a point source in an octant, Test 1 of Iliev et al. (2006), at low resolution:

```julia
using Honghu
const CGS = Honghu.CGS
net = HydrogenIliev1(photon_energy = 13.6 * CGS.eV, isothermal = 1e4)
L, n, nH = 6.6e3 * CGS.parsec, 16, 1e-3
dx = L / n
s = 1.5 * dx                                                   # width of the source
q0 = 5e48 / (2pi * s^2)^1.5             # 5e48 photons/s at the origin; the octant holds an eighth
emission(x, y, z, t) = q0 * exp(-(x^2 + y^2 + z^2) / (2 * s^2))
rad = RadiationPhysics(c = CGS.c_light, chat = 1e-3 * CGS.c_light, a_rad = CGS.a_rad, k_B = CGS.k_B,
                       opacity = ConstantOpacity(0.0), beta_order = 0)
bc = Boundaries((Reflecting(), Outflow()), (Reflecting(), Outflow()), (Reflecting(), Outflow()))
sim = Simulation(n = n, xhi = (L, L, L), hydro = false, radiation = rad,
                 eos = IdealGas(gamma = 5/3, cv = cv_from_mu(1.0, 5/3)),
                 boundaries = bc, radiation_boundaries = bc,
                 chemistry = Photochemistry(net; emission))
m = Honghu.species_masses(net)                                 # H, H+, e-
x0 = 1.2e-3
set_initial_conditions!(sim) do x, y, z
    (rho = nH * m[1], T = 1e4, X = (1 - x0, x0 * m[2] / m[1], x0 * m[3] / m[1]), Erad = 0.0)
end
run!(sim; tmax = 30e6 * CGS.year)
Honghu.Problems.ionized_radius(sim, x0 = x0) / (1e3 * CGS.parsec)   # the radius of the H II region, in kpc
```

[`stromgren_iliev`](reference/problems.qmd#stromgren_iliev) builds this problem, and Test 2, with a source spread over a few cells.

### Spread a point source over the grid

A point source has to be spread over a few cells, and the kernel that spreads it sets the shape of the H II region. A source in a few cells makes a front up to 20% ahead along the grid axes, and the default of [`stromgren_iliev`](reference/problems.qmd#stromgren_iliev), Quokka's Gaussian of width $1.5\,\Delta x$ cut at 2.5 widths, a front with lobes of about 4%. A smooth kernel of width $3\,\Delta x$ gives a front round to 0.3%, at the cost of a radius a few per cent too large while the front is still within a few widths of the source. The built-in problems take the kernel as `kernel(x, y, z, dx)`, the relative weight of the cell centred at $(x, y, z)$, and normalise it so that the cells receive the source's photon rate:

```julia
P = Honghu.Problems
sim, tmax = P.stromgren_iliev(test = 1, n = 64, centered = true,
                              kernel = P.gaussian_kernel(width = 3.0, cut = 4.0))   # a round front
sim, tmax = P.dtype_front(kernel = P.wendland_kernel(support = 2))                  # Quokka's default
```

[`gaussian_kernel`](reference/problems.qmd#gaussian_kernel) and [`wendland_kernel`](reference/problems.qmd#wendland_kernel) make the two common shapes; any function of the same form works. In your own problem, normalise the kernel by its sum over the cells, as the built-in problems do, instead of by its integral as the example above does: then the cells receive exactly the source's photon rate, wherever the kernel's edge falls among them.

### A new network

Networks are generated by [JAFF](https://github.com/jaff-chemistry/jaff) with its `honghu` template, never written by hand. To add one:

1. Make a folder `networks/<name>/` with the reactions, `<name>.jet` (a photoreaction is marked `PHOTO` with its threshold in eV), the rest of the physics, `<name>.jet.jfunc` (cross-sections, the energy each reaction gives the gas, custom rates and cooling), and a `jaffgen.toml` that names the network and sets its bands. The folders of the built-in networks are the templates.
2. Add the line `"<name>:src/networks/<name>.jl"` to `TARGETS` in `networks/regenerate.sh`.
3. Generate the Julia code with a JAFF checkout that has the `honghu` template (until it is merged, the branch `feature/honghu-template`). The script regenerates every network, and the existing ones come out unchanged:

   ```bash
   networks/regenerate.sh --jaff-path path/to/jaff
   ```

4. Add `include("networks/<name>.jl")` after the other networks in `src/Honghu.jl`, and export the network's name.

The mean photon energy of a band is given when the network is built, `photon_energy`, and the heating per ionization in the `.jfunc` must agree with it by hand.

## Add radiative cooling

`cooling = Cooling(ResampledCooling(table))` cools and heats the gas by Quokka's resampled Grackle table, which comes with Honghu, for half a step before and after the advance; the table's rate is integrated exactly in every cell. Use [`TabulatedEOS`](reference/hydro.qmd#TabulatedEOS) of the same table as the `eos`, so that the temperature the run reports, and the one the initial conditions set with the key `T`, are the table's. Everything is in CGS. A uniform gas at $n_{\rm H} = 1$ cm$^{-3}$ that starts at $10^6$ K and cools for a million years:

```julia
using Honghu
const CGS = Honghu.CGS
table = read_cooling_table()                             # the table that comes with Honghu
cooling = Cooling(ResampledCooling(table); temperature_floor = 10.0)
rho = CGS.m_p / cooling.f.X_H                            # n_H = 1 cm^-3
L = 10 * CGS.parsec
sim = Simulation(n = (16, 16, 16), xhi = (L, L, L), eos = TabulatedEOS(table),
                 cooling = cooling, boundaries = Boundaries(Periodic()))
set_initial_conditions!((x, y, z) -> (rho = rho, T = 1e6), sim)
run!(sim; tmax = 1e6 * CGS.year)
maximum(gas_temperature(sim))                            # K
```

`Cooling(law; solver, temperature_floor, heating_rate)` sets the floor, which must be positive (2.7 K by default), and a uniform extra heating per H nucleus in erg s$^{-1}$, such as photoelectric heating for a table without it. The solver is [`ExactCooling`](reference/cooling.qmd#ExactCooling) for a table and [`HeunEulerCooling`](reference/cooling.qmd#HeunEulerCooling), Quokka's adaptive integrator, for any other law; `solver = HeunEulerCooling()` reproduces Quokka's runs with the table. The cooling does not shorten the step; `sim.diag` counts the solver's work and the cells where it failed ([`Diagnostics`](reference/simulation.qmd#Diagnostics)).

[`PowerLawCooling`](reference/cooling.qmd#PowerLawCooling) is an analytic law, and a law of your own is a type with two methods ([Radiative cooling](cooling.md#a-cooling-law-of-your-own)). Another of Quokka's resampled tables (`extern/cooling/*_resampled*.h5`) is read as it is, after `using HDF5`: `read_cooling_table(path)`, with `group` for a group other than `tab1`. For another metallicity, [make a table](#make-a-cooling-table).

### Make a cooling table

The table that comes with Honghu is for gas of Solar metallicity, without self-shielding and with photoelectric heating. `data/cooling/resample_grackle_table.jl` makes one for other gas: it downloads Grackle's Cloudy data (5 MB) and resamples them ([Radiative cooling](cooling.md#the-cooling-laws)). It needs HDF5, which is not a dependency of Honghu; add it once to your default environment:

```bash
julia -e 'using Pkg; Pkg.add("HDF5")'
```

A table of self-shielded gas at half the Solar metallicity, without photoelectric heating, from the root of the repository:

```bash
julia --project=. data/cooling/resample_grackle_table.jl --shield --zmet 0.5 --exclude_pe --output my_table.h5
```

| Option                | Meaning                                                                              | Default                       |
|:----------------------|:-------------------------------------------------------------------------------------|:------------------------------|
| `--shield`            | Grackle's table with self-shielding of the ultraviolet background                    | off                           |
| `--zmet Z`            | metallicity in Solar units                                                           | 1                             |
| `--exclude_pe`        | leave out the photoelectric heating by dust                                          | off                           |
| `--output FILE`       | the table to write, `.h5` or `.csv`                                                  | `resampled_cooling_tables.h5` |
| `--n_rho`, `--n_eint` | numbers of densities and of specific energies                                        | 30, 200                       |
| `--local`             | keep the downloaded file in the current directory, and use it if it is already there | off                           |

The options are those of Quokka's script, and a file name without an option is a Cloudy table of your own to resample. Where the machine that runs has no network, make the table on one that does. `read_cooling_table("my_table.h5")` reads the result after `using HDF5`; a table written as `.csv` needs no HDF5 to read. Use the same table in the `ResampledCooling` and in the `TabulatedEOS`. With `--exclude_pe` you can set the photoelectric heating yourself, with the `heating_rate` of `Cooling`.

## Drive turbulence

`turbulence = TurbulentDriving(velocity_dispersion = sigma)` stirs the gas with a stochastic acceleration field, Fourier modes between `wavenumbers = (k_min, k_max)` (in units of $2\pi/L$) whose amplitudes follow an Ornstein-Uhlenbeck process with the turnover time $L/(2\sigma)$, and adjusts its amplitude until the volume-weighted velocity dispersion reaches `sigma` ([Hydrodynamics](hydrodynamics.md#turbulence-driving)). Use it in a periodic box. A box at Mach 2 with compressive driving, run for three turnover times:

```julia
using Honghu
drive = TurbulentDriving(velocity_dispersion = 2.0, wavenumbers = (1, 3), solenoidal_weight = 0.0)
sim = Simulation(n = (32, 32, 32), eos = IdealGas(gamma = 1.001), turbulence = drive,
                 boundaries = Boundaries(Periodic()))
set_initial_conditions!((x, y, z) -> (rho = 1.0, p = 1 / 1.001), sim)   # sound speed 1
run!(sim; tmax = 3 * sim.turbulence.t_turb)
sqrt(sum(abs2, velocity_dispersion(sim)))      # near 2
```

`solenoidal_weight` is 1 for divergence-free driving, 0 for curl-free and 0.5, the default, for the natural mix; the first two hold exactly with `auto_amplitude = false`, since the automatic adjustment gives each direction its own amplitude. `spectrum` is `:paraboloid` (the default), `:band` or `:power_law`; `updates_per_turnover` sets how often the pattern changes; `stop_time` ends the driving; `dispersion_weighting = :mass` adjusts the amplitude to the mass-weighted dispersion instead. To drive with a fixed amplitude, pass `auto_amplitude = false` and set `amplitude`; the field scales as `amplitude^1.5`, TurbGen's convention. With the same `seed` and parameters the forcing pattern is the one Quokka's TurbGen makes (except that TurbGen drops some of the modes with $|k|$ exactly `k_min` or `k_max` at some box lengths, by round-off), so `seed`, `wavenumbers`, `driving_wavenumber`, `solenoidal_weight`, `spectrum` and `updates_per_turnover` translate Quokka's `turbulence.random_seed`, `k_min`/`k_max`, `k_driv`, `sol_weight`, `spect_form` and `nsteps_per_t_turb`; Quokka's `remove_mean_flow` is off by default and Honghu's on. The driving runs on a GPU too, and its state is in checkpoints, so a restart continues the same random sequence. `Honghu.Problems.turbulent_box` is Quokka's test box. Above Mach 2 pass `cfl = 0.4` and check `nrepaired(sim)`; from Mach 5 the solver is not robust ([limitations](hydrodynamics.md#limitations)).

## Add a source term

There are two hooks. `source = f(x, y, z, t)` is a radiation energy source, in energy per volume per time, such as the luminosity of a star spread over some cells. It is part of the implicit coupling, so a stiff emission stays stable:

```julia
using Honghu
rad = RadiationPhysics(c = 1.0, chat = 1.0, a_rad = 1.0, opacity = ConstantOpacity(1.0))
star(x, y, z, t) = (x - 0.5)^2 + (y - 0.5)^2 < 0.01 ? 10.0 : 0.0
sim = Simulation(n = (64, 64, 1), radiation = rad, hydro = false, source = star)
set_initial_conditions!(sim) do x, y, z
    (rho = 1.0, T = 0.1)
end
run!(sim; tmax = 0.2)
```

`strang_sources = f(sim, t, dt, order)` is any other source: a non-uniform external field, driving, or a cooling law that is not a cell's own ([built-in cooling](#add-radiative-cooling) runs around it, before it on the way out and after it on the way back). It is applied for $\Delta t/2$ before the step and $\Delta t/2$ after it, the trapezoid rule, so it is second order in time. It changes `sim.U` (and `sim.R`) in place, interior cells only. A field of strength 1 that points to the plane $y = 0.5$:

```julia
using Honghu
function midplane_gravity!(sim, t, dt, order)
    g = sim.grid
    for k in g.lo[3]:g.hi[3], j in g.lo[2]:g.hi[2], i in g.lo[1]:g.hi[1]
        y = Honghu.cellcenter(g, i, j, k)[2]
        rho = sim.U[Honghu.IRHO, i, j, k]
        dp = -sign(y - 0.5) * rho * dt
        sim.U[Honghu.IEGAS, i, j, k] += dp * (sim.U[Honghu.IMY, i, j, k] + dp / 2) / rho
        sim.U[Honghu.IMY, i, j, k] += dp
    end
end
sim = Simulation(n = (64, 64, 1), strang_sources = midplane_gravity!,
                 boundaries = Boundaries((Periodic(), Periodic()), (Reflecting(), Reflecting()),
                                         (Periodic(), Periodic())))
set_initial_conditions!(sim) do x, y, z
    (rho = 1.0, p = 1.0 - abs(y - 0.5))
end
run!(sim; tmax = 0.5)
```

With several operators that do not commute, use `order`: it is `SourceForward` before the step and `SourceReverse` after it, so the second half can apply them in the reverse order. Self-gravity and a uniform field are built in and need no hook.

### A source of one cell, on the CPU or a GPU

A source that changes each cell from its own state alone is a `CellSource(f)`: `f(u, x, y, z, t, dt, order)` takes the cell's conserved state `u`, the tuple `(rho, rho vx, rho vy, rho vz, E, rho X_1, ...)` of `5 + nscalars` numbers, its centre and the half step, and returns the new state. The simulation applies it to every interior cell, at the same two half steps, in a cell kernel: on the CPU it is threaded, and after [`on_backend`](reference/simulation.qmd#on_backend) it runs on the GPU, where a function `f(sim, t, dt, order)` is refused, because it loops over the cells on the host. `f` must be pure: it may read the numbers it captures but must not change anything, since the cells run in any order and at once. `order` is `SourceForward` or `SourceReverse`, as for the function form. On a GPU `f` must be `isbits` and allocate nothing, as a `FunctionBC` must. The field above, as a `CellSource`:

```julia
using Honghu
function midplane_kick(u, x, y, z, t, dt, order)
    dp = -sign(y - 0.5) * u[1] * dt
    return (u[1], u[2], u[3] + dp, u[4], u[5] + dp * (u[3] + dp / 2) / u[1])
end
sim = Simulation(n = (64, 64, 1), strang_sources = CellSource(midplane_kick),
                 boundaries = Boundaries((Periodic(), Periodic()), (Reflecting(), Reflecting()),
                                         (Periodic(), Periodic())))
set_initial_conditions!(sim) do x, y, z
    (rho = 1.0, p = 1.0 - abs(y - 0.5))
end
run!(sim; tmax = 0.5)
```

A source that needs more than its cell, such as a gradient or a sum over the box, stays a function of `sim`, on the CPU.

## Add your own physics

The physics is built on small interfaces: a new piece is a type and a few methods. An opacity law, for example, needs its three means:

```julia
using Honghu
struct KramersOpacity <: Honghu.AbstractOpacity end
Honghu.planck_opacity(::KramersOpacity, rho, T) = 4e25 * rho * T^-3.5
Honghu.flux_mean_opacity(op::KramersOpacity, rho, T) = Honghu.planck_opacity(op, rho, T)
Honghu.energy_mean_opacity(op::KramersOpacity, rho, T) = Honghu.planck_opacity(op, rho, T)
rad = RadiationPhysics(c = 1.0, a_rad = 1.0, opacity = KramersOpacity())
```

The same works for `AbstractEOS`, `AbstractLimiter`, `AbstractReconstruction`, `AbstractIntegrator`, `AbstractRiemannSolver`, `AbstractClosure` and `BoundaryCondition`. [`test/test_extensions.jl`](https://github.com/chongchonghe/Honghu.jl/blob/main/test/test_extensions.jl) defines a small subtype of each of them and runs a simulation with it, so it shows which methods each interface needs.

A particle type is a struct with a `name` and its parameters, a list of components, and the physics modules that act on it. A planet that gravitates like `Gravitating`, under its own name:

```julia
using Honghu, FFTW
struct Planet <: Honghu.AbstractParticleType
    name::Symbol
end
Planet(; name = :planet) = Planet(name)
Honghu.particle_components(::Type{<:Planet}) = (:mass, :vx, :vy, :vz)
Honghu.particle_physics(::Planet) = (Honghu.CICGravity(),)

sim = Simulation(n = 16, gravity = SelfGravity(G = 1.0), particles = (Planet(),),
                 boundaries = Boundaries(Periodic()))
set_initial_conditions!(sim) do x, y, z
    (rho = 1.0, p = 1.0)
end
add_particles!(sim, :planet; x = 0.3, y = 0.5, z = 0.5, mass = 0.1)
run!(sim; tmax = 0.1)
```

The components come from the fixed vocabulary `Honghu.PARTICLE_COMPONENTS`; a new quantity is a line there. [Particles](particles.md#particle-types-components-and-physics-modules) explains the design.
