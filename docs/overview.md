# Overview of the methods

Honghu solves hydrodynamics or ideal MHD, coupled to radiation transport, self-gravity, particles, photochemistry, radiative cooling and turbulence driving, on a uniform Cartesian grid in one, two or three dimensions. Each module has its own page; this page says what each solves and how a time step combines them.

## What is solved

| Module               | Equations                                                                                 | Method                                                                                                                         | Page                                                         |
|:---------------------|:------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------|
| Hydrodynamics        | the Euler equations of an ideal gas, with passive scalars                                 | finite volumes, PCM, PLM or PPM, HLLC or LLF, SSP Runge-Kutta                                                                  | [Hydrodynamics](hydrodynamics.md)                            |
| Magnetohydrodynamics | ideal MHD                                                                                 | HLLD, constrained transport with the Q26 EMF and LD04 averaging (Kriel et al. 2026); the global and adaptive Boris corrections | [Magnetohydrodynamics](mhd.md), [Boris correction](boris.md) |
| Radiation            | the M1 moment equations, grey or in $N_g$ groups, with a reduced speed of light           | HLL transport, implicit coupling, IMEX PD-ARS                                                                                  | [Radiation transport](radiation.md)                          |
| Self-gravity         | $\nabla^2\phi = 4\pi G\rho$                                                               | geometric multigrid, isolated boundaries by James's method, Strang half-kicks                                                  | [Self-gravity](gravity.md)                                   |
| Particles            | point masses that gravitate with the gas; sinks; massive stars that explode as supernovae | cloud-in-cell deposit and interpolation, kick-drift-kick; supernovae as heat plus the terminal momentum                        | [Particles](particles.md)                                    |
| Photochemistry       | a chemical network lit by ionizing photons                                                | operator splitting, an error-controlled Rosenbrock integrator per cell                                                         | [Photochemistry](photochemistry.md)                          |
| Radiative cooling    | optically thin cooling and heating, from a table resampled from Grackle or another law    | Strang splitting, exact integration of the table's rate per cell                                                               | [Radiative cooling](cooling.md)                              |
| Turbulence driving   | a stochastic acceleration that stirs the gas towards a velocity dispersion                | Fourier modes driven by an Ornstein-Uhlenbeck process (Federrath et al. 2010), Strang splitting                               | [Hydrodynamics](hydrodynamics.md#turbulence-driving)       |

## The structure of a step

The modules are combined by operator splitting. A step of length $\Delta t$ is

$$K_{\Delta t/2}\;C_{\Delta t/2}\;T_{\Delta t/2}\;S_{\Delta t/2}\;\big[H_{\Delta t}\;R_{\Delta t}\;D_{\Delta t}\big]\;S_{\Delta t/2}\;T_{\Delta t/2}\;C_{\Delta t/2}\;K_{\Delta t/2}\;F,$$

applied from left to right:

- $K$ is the gravity kick, $-\rho\nabla\phi$ on the gas and the particles, for half a step;
- $C$ is the radiative cooling, for half a step, when `cooling` is set;
- $T$ is the turbulence driving, for half a step, when `turbulence` is set, at the time of the step's start before the advance and of its end after it;
- $S$ is the user's source terms, for half a step, in forward order before the advance and in reverse order after it;
- $H$ is the hydrodynamic (or MHD) step, with its own Runge-Kutta stages;
- $R$ is the radiation, in $N_\mathrm{sub} = \lceil \Delta t/\Delta t_\mathrm{rad}\rceil$ substeps of IMEX PD-ARS, with the chemistry after each substep;
- $D$ is the drift of the particles, followed by the sinks' accretion and formation;
- $F$ is the feedback of the particles: the supernovae of the stars whose death times fall in the step.

The outer sequence is a palindrome, so gravity, the cooling and the user's sources are second order in time, and so is the driving while a forcing pattern lasts; a new pattern starts at the first call after its time, which is first order ([Hydrodynamics](hydrodynamics.md#in-the-step)). The split between hydrodynamics and radiation inside the brackets is a Lie split, first order, as in Quokka. A radiation energy source, such as a star, is not one of the $S$: it is part of the implicit coupling, so that a stiff emission term stays stable.

## The time step

The step is the smallest of the limits of the active physics:

- the hydrodynamic Courant condition, $\Delta t \le C/\max\sum_d(|v_d| + c_s)/\Delta x_d$ with $C = 0.4$, the fast magnetosonic speed taking the place of $c_s$ with MHD;
- with radiation, at most 10 radiation substeps per step: $\Delta t \le 10\,\Delta t_\mathrm{rad}$, with $\Delta t_\mathrm{rad} = C_\mathrm{rad}/(\hat c\sum_d 1/\Delta x_d)$ and $C_\mathrm{rad} = 0.3$;
- with turbulence driving, the Courant condition counts the speed the driving adds within the step ([Hydrodynamics](hydrodynamics.md#in-the-step));
- with particles, no particle may cross more than half of a cell.

Self-gravity adds no limit of its own. The Courant condition does not see the gravitational acceleration, but it keeps the step below the free-fall time wherever the grid resolves the Jeans length $\lambda_J$: with the sound speed alone, $\Delta t/t_\mathrm{ff} \lesssim 3.3\,C\,\Delta x/\lambda_J$. Only a gas whose Jeans length the grid does not resolve, such as a nearly pressureless one, can take a longer step; such a run passes its own step to `step!`. Without hydrodynamics, the step is the radiation step.

## The numerical methods

| Component                               | Choice                                                                                                                                                                                                                                                                       |
|:----------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Reconstruction                          | piecewise constant (PCM), piecewise linear (PLM, four limiters), piecewise parabolic (PPM, the default)                                                                                                                                                                      |
| Hydrodynamic Riemann solver             | HLLC (the default) with the wave speeds of Batten et al. (1997), the correction of Rider (1999), and the carbuncle cure and low-dissipation pressure of Minoshima & Miyoshi (2021); or LLF                                                                                   |
| MHD                                     | HLLD (the default; Miyoshi & Kusano 2005, with the corrections of Minoshima & Miyoshi 2021), LLF or HLL; constrained transport with the Q26 EMF and the averaging of Londrillo & Del Zanna (2004); the global and adaptive Boris corrections (`boris = AdaptiveBoris(c_B0)`) |
| Hydrodynamic time integration           | SSP Runge-Kutta, first to third order; SSPRK2 by default                                                                                                                                                                                                                     |
| Radiation Riemann solver                | HLL on the M1 system, with frozen-Eddington-tensor wave speeds (Skinner & Ostriker 2013; Balsara 1999)                                                                                                                                                                       |
| Radiation time integration              | IMEX PD-ARS: transport explicit, coupling implicit; second order and asymptotic-preserving                                                                                                                                                                                   |
| Matter-radiation coupling, grey         | a $2\times2$ Newton-Raphson iteration per cell in the gas energy and the energy transferred, then a closed-form flux and momentum update                                                                                                                                     |
| Matter-radiation coupling, $N_g$ groups | backward Euler reduced to one scalar equation per cell, solved by a bracketing root-finder                                                                                                                                                                                   |
| Reduced speed of light                  | uniform (the standard RSLA), or adaptive per cell and group from an exact stability bound (ARSA)                                                                                                                                                                             |
| Self-gravity                            | cell-centred geometric multigrid (V-cycles of red-black Gauss-Seidel, BiCGStab at the bottom); isolated boundaries by James (1977)                                                                                                                                           |
| Particles                               | cloud-in-cell deposit, the same weights for the interpolation, kick-drift-kick; supernovae deposited over a sphere of 3 cells, with the terminal momentum where the kernel does not resolve the remnant (He et al. 2026)                                                     |
| Photochemistry                          | networks generated by JAFF; a Rosenbrock integrator with error control, or one backward-Euler step                                                                                                                                                                           |
| Turbulence driving                      | TurbGen's Fourier modes and Ornstein-Uhlenbeck process (Federrath et al. 2010, 2022), the same pattern as Quokka's for the same seed; the field kept between patterns, the mean momentum it gives removed                                                     |
| Radiative cooling                       | Quokka's resampled Grackle table, bilinear in its fast logarithm; its rate integrated exactly per cell (Townsend 2009), or Quokka's Heun-Euler pair with error control for any law                                                                                           |

## Where Honghu departs from Quokka

Many of Honghu's methods are those of Quokka (Wibking & Krumholz 2022). Honghu does not aim to match Quokka: for each part of the scheme it takes the method that the evidence supports, and where that is not Quokka's, the page of the module shows why. The main departures:

- **Multigroup matter-radiation coupling.** Honghu reduces backward Euler to one scalar equation per cell and solves it with a bracketing root-finder; Quokka runs a Newton iteration in all $1 + N_g$ unknowns. Over 240 test cells with three opacity laws and optical depths from $10^{-4}$ to $10^{12}$ per cell, the bracketed solver fails on none and the Newton iteration on 75, so the reduced system is the robust choice ([Radiation transport](radiation.md#multigroup)). Quokka's iteration remains as `QuokkaCoupling`, an independent cross-check.
- **Order of the gravity kicks.** Honghu kicks for half a step before and after the advance, a palindrome; Quokka solves once after the advance and kicks a full step. Each Honghu step is symmetric and so second order; Quokka's sequence is the same Strang sequence shifted by a half-kick, so at an output time its state is a half-kick, $O(\Delta t)$, away from the second-order one ([Self-gravity](gravity.md#the-kick-and-the-time-step)).
- **Particles at a boundary.** Quokka drops the mass that a particle deposits into a non-periodic ghost cell and gives the particles a field computed with $\phi = 0$ in the ghosts, unlike the gas. Honghu does neither, so that the gas and the particles feel one field ([Particles](particles.md#deposit-and-interpolation)).
- **When a Poisson solve stops.** The multigrid solve stops at a residual relative to the source, $10^{-5}\|f\|_\infty$; AMReX's rule, which Quokka uses, takes the larger of the source and the initial residual, which with isolated boundaries grows as the grid is refined, and so did the solver's error, to 158% of the truncation error on a $128^3$ sphere, where it is at most 0.2% relative to the source ([Self-gravity](gravity.md#multigrid)).
- **Sink particles.** The accretion and formation are Quokka's, with four changes: an accretion zone stops at a non-periodic boundary, where Quokka takes gas from ghost cells, so the mass of gas plus sinks is exact on any boundary; a sink formed in a step excludes its zone at once, where Quokka forms a sink in every flagged cell, two in a tie; the passes over sinks are serial, so a run gives the same bits on any number of threads; and the sinks act before the closing kick, so a step keeps one Poisson solve ([Particles](particles.md#where-honghu-differs-from-quokka)).
- **Supernova feedback.** The composite scheme is the one Quokka runs, changed to conserve what Quokka's code does not: the radial momentum points from the kernel's centre, not from the star, which in Quokka gives the gas a net momentum of up to $0.16\,P_{\rm snr}$ when the star is off its cell's centre; the centre-of-mass velocity is that of the cells it is given to, where Quokka's makes a star running at 100 km/s add 2.2 times its ejecta's momentum; each cell receives the kinetic energy of its velocity reset, so the limiter does not cut momentum; and a light star gives up only what it holds above $1.4\,M_\odot$. The ejecta also take the mass fractions of the gas they join, and ejecta that fall outside a non-periodic box are counted ([Particles](particles.md#the-composite-scheme)).
- **Particle storage.** Components are fields of a `NamedTuple`, resolved when the code compiles, in place of Quokka's per-type tables of indices kept by hand ([Particles](particles.md#particle-types-components-and-physics-modules)).
- **Species fluxes with local Lax-Friedrichs.** The flux of a species is the mass flux times the upwind mass fraction, so a uniform $X_s$ is advected exactly; with LLF this is less diffusive than Quokka's flux ([Photochemistry](photochemistry.md#advection-of-the-species)).
- **Integration of the cooling table.** Honghu integrates the table's interpolated rate exactly, piece by piece in its fast-log coordinate; Quokka integrates it with an explicit adaptive Heun-Euler pair. Over 480 cells of the table the pair with Quokka's tolerances misses the exact energy by up to $6\times10^{-3}$ and runs out of substeps in 28, while the exact solver has no failures and costs 30 times less ([Radiative cooling](cooling.md#choice-of-the-solver)). Quokka's pair remains as `HeunEulerCooling`, which reproduces Quokka's run of its cooling test to $10^{-4}$.
- **Turbulence driving.** The forcing pattern is TurbGen's, as in Quokka, to round-off. Two changes: the net momentum that the density-weighted forcing gives the gas is removed in every call by default, where Quokka's default leaves it and warns; and the acceleration field is evaluated once per pattern and kept, where Quokka sums the modes in every call ([Hydrodynamics](hydrodynamics.md#in-the-step); the table in [Hydrodynamics test problems](tests-hydrodynamics.md#driven-turbulence)). `remove_mean_flow = false` gives Quokka's default back.
- **MHD in one and two dimensions.** Quokka runs MHD in 3D only. Here a 2D run equals the same problem in a periodic box four cells deep to the bit ([Magnetohydrodynamics](mhd.md#one-and-two-dimensions)).

Two methods were developed in Honghu first: the adaptive reduced speed of light ([Radiation transport](radiation.md#the-adaptive-rsla)) and the adaptive Boris correction ([Boris correction](boris.md)). What Quokka has and Honghu does not is listed below and under each module's limitations.

## Limitations

- A uniform Cartesian grid on one shared-memory node: no adaptive mesh refinement and no MPI. On a GPU run the hydrodynamics (with shock flattening), ideal MHD with its Boris corrections, self-gravity, radiative cooling, gravitating particles, sinks and supernova feedback so far; radiation and chemistry run on the CPU only ([On a GPU](performance.md#on-a-gpu)).
- The split between hydrodynamics and radiation is first order in time. Each part is second order on its own, and when the radiation subcycles many times per step the splitting error stays well below the spatial error. User sources and gravity are Strang-split, to second order.
- Radiation is first order in $v/c$, and a reduced speed of light slows dynamic diffusion by $\hat c/c$ ([Radiation transport](radiation.md#limitations)).
- Multigroup opacity is constant within each group, and groups exchange energy only through the gas.
