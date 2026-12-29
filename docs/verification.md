# Test problems

The built-in test problems, by area, with what each tests and its reference solution. The page of each area gives the setup of every problem, its reference solution and its results, then the properties the unit tests check. The equations and methods are on the Physics pages.

Every problem function in `Honghu.Problems` returns `(sim, tmax)`: a [`Simulation`](reference/simulation.qmd#Simulation) with its initial conditions set, and the end time of the test. Every problem takes `n` for the resolution (`nx` is accepted as an alias), and forwards its other keywords to `Simulation`. A problem marked "metrics" has a [`default_metrics`](reference/output.qmd#default_metrics) method, so [`compare`](reference/output.qmd#compare) scores it without further arguments. The full signatures and defaults are on the reference page [Test problems](reference/problems.qmd).

```julia
sim, tmax = Honghu.Problems.kelvin_helmholtz(n = 512)
run!(sim; tmax, outdir = "kh", dtout = 0.02)
```

The example scripts are in [`examples/`](https://github.com/chongchonghe/Honghu.jl/tree/main/examples).

## Hydrodynamics

| Problem | What it tests | Reference solution | Metrics | Results elsewhere |
|:---|:---|:---|:---:|:---|
| [`sod_shock_tube`](reference/problems.qmd#sod_shock_tube) | shocks, contacts, rarefactions in 1D | [`sod_exact`](reference/problems.qmd#sod_exact) | yes |  |
| [`smooth_advection`](reference/problems.qmd#smooth_advection) | order of accuracy of the reconstruction | the initial condition, after one crossing | yes |  |
| [`linear_wave`](reference/problems.qmd#linear_wave) | AthenaK's 3D oblique linear wave (sound wave): second-order convergence in 3D; also AthenaK's performance test | the initial condition, after one period | | [performance](performance.md#speed-against-athenak) |
| [`kelvin_helmholtz`](reference/problems.qmd#kelvin_helmholtz) | 2D shear instability, exact conservation | none | | |
| [`sedov_blast`](reference/problems.qmd#sedov_blast) | 3D strong explosion, spherical symmetry on a Cartesian grid | the Sedov-Taylor radius | yes |  |
| [`cold_compression`](reference/problems.qmd#cold_compression) | the dual energy formalism: gas that runs into itself at Mach 1000, with or without a strong field | uniform entropy, exact until the flow lines cross | yes | [with MHD](tests-mhd.md#cold-compression-in-a-strong-field) |
| [`turbulent_box`](reference/problems.qmd#turbulent_box) | turbulence driving: the dispersion it settles at, the momentum it adds, its pattern against Quokka's TurbGen | the target dispersion, within Quokka's 7.5%; Quokka's own run, within 2.1% after one turnover; TurbGen's pattern to round-off | | [Hydrodynamics test problems](tests-hydrodynamics.md#driven-turbulence) |

The setups and the results: [Hydrodynamics test problems](tests-hydrodynamics.md).

## Radiation

| Problem                                                               | What it tests                                                                                  | Reference solution                                                                             | Metrics | Results elsewhere                                                     |
|:----------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------|:-------:|:----------------------------------------------------------------------|
| [`radiation_streaming`](reference/problems.qmd#radiation_streaming)   | free-streaming limit: the front must move at exactly $\hat{c}$                                 | front at $\hat{c}t$                                                                            | yes     |                                                                       |
| [`radiation_diffusion`](reference/problems.qmd#radiation_diffusion)   | static diffusion limit                                                                         | [`diffusion_exact`](reference/problems.qmd#diffusion_exact), a Gaussian                        | yes     |                                                                       |
| [`matter_coupling`](reference/problems.qmd#matter_coupling)           | stiff energy exchange, equilibrium and exact energy conservation                               | radiative equilibrium                                                                          |         |                                                                       |
| [`marshak_wave`](reference/problems.qmd#marshak_wave)                 | non-equilibrium radiation-driven heat wave                                                     | none                                                                                           |         |                                                                       |
| [`marshak_vaytet`](reference/problems.qmd#marshak_vaytet)             | the same wave with a $\nu^{-2}$ opacity and $N_g$ groups, which a grey run cannot reproduce    | none; the metrics are the front position and the wall temperature                              | yes     |                                                                       |
| [`radhydro_shock`](reference/problems.qmd#radhydro_shock)             | Mach 3 radiative shock                                                                         | [`radhydro_shock_exact`](reference/problems.qmd#radhydro_shock_exact), Lowrie & Edwards (2008) | yes     |                                                                       |
| [`radhydro_shock_super`](reference/problems.qmd#radhydro_shock_super) | Mach 5 supercritical radiative shock, the problem most sensitive to the reduced speed of light | a $\hat{c} = c$ run                                                                            |         | [ARSA paper](https://scixplorer.org/abs/2026arXiv261121353H/abstract) |
| [`radhydro_pulse_dyn`](reference/problems.qmd#radhydro_pulse_dyn)     | advected radiation pulse in the dynamic diffusion limit                                        | a $\hat{c} = c$ run                                                                            |         | [ARSA paper](https://scixplorer.org/abs/2026arXiv261121353H/abstract) |
| [`radiation_shadow`](reference/problems.qmd#radiation_shadow)         | M1 casting a sharp shadow behind an opaque clump                                               | none                                                                                           |         |                                                                       |
| [`rad_dust`](reference/problems.qmd#rad_dust)                         | gas cooling through dust that radiates, grey or multigroup                                     | [`rad_dust_reference`](reference/problems.qmd#rad_dust_reference)                              |         |                                                                       |
| dust in a beam along or against the motion of the gas, a unit test    | without collisions the dust pays the work of the radiation force and the gas keeps its heat    | the initial temperature of the gas                                                             |         |                                                                       |
| dust in thick gas in fast motion, a unit test                         | the gas drags the radiation along where the opacity rises steeply with temperature             | the same run with ten times smaller steps; the dust-free solve, group by group                 |         |                                                                       |

The setups and the results: [Radiation test problems](tests-radiation.md).

## Magnetohydrodynamics

| Problem | What it tests | Reference solution | Metrics | Results elsewhere |
|:---|:---|:---|:---:|:---|
| [`brio_wu`](reference/problems.qmd#brio_wu) | MHD shock tube | Quokka's run, in `test/data/quokka` | |  |
| [`ryu_jones_2a`](reference/problems.qmd#ryu_jones_2a) | MHD shock tube with all seven waves | Quokka's run, in `test/data/quokka`, as a cross-check: Honghu has no exact MHD Riemann solver | |  |
| [`alfven_wave`](reference/problems.qmd#alfven_wave) | oblique circularly polarised Alfven wave: second-order convergence of MHD | the initial condition, after one period | |  |
| [`linear_wave`](reference/problems.qmd#linear_wave)`(mhd = true)` | AthenaK's 3D oblique linear wave (fast wave): second-order convergence of 3D MHD | the initial condition, after one period | | [performance](performance.md#speed-against-athenak) |
| [`orszag_tang`](reference/problems.qmd#orszag_tang) | 2D MHD vortex with interacting shocks, $\nabla\cdot\mathbf{b}$ at round-off | none | |  |
| [`boris_pulse`](reference/problems.qmd#boris_pulse) | Boris correction: a pulse crossing from dense gas into a magnetised low-density region | the linear solution, [`jump_exact`](reference/problems.qmd#jump_exact) | |  |
| [`boris_wave`](reference/problems.qmd#boris_wave) | Boris correction: linear waves on a moving background, the stability boundary | the linear solution | |  |
| [`orszag_tang_mmt19`](reference/problems.qmd#orszag_tang_mmt19) | Boris correction on the Orszag-Tang vortex of Matsumoto et al. (2019) | ideal MHD on the same grid | |  |
| [`coronal_loop`](reference/problems.qmd#coronal_loop) | Boris correction: flows through a corrected region in 3D | ideal MHD on the same grid | |  |
| [`stratified_layer`](reference/problems.qmd#stratified_layer) | Boris correction: waves driven up a stratified atmosphere | ideal MHD on the same grid | |  |
| [`boris_radiation_drag`](reference/problems.qmd#boris_radiation_drag) | Boris correction with radiation: the radiation drag on a gas with extra inertia | the exact relaxation with the inertia $\rho + \rho_A$ | |  |

The setups and the results: [Magnetohydrodynamics test problems](tests-mhd.md).

## Self-gravity

| Problem | What it tests | Reference solution | Metrics | Results elsewhere |
|:---|:---|:---|:---:|:---|
| [`jeans_wave`](reference/problems.qmd#jeans_wave) | a self-gravitating wave that oscillates or grows | [`jeans_amplitude`](reference/problems.qmd#jeans_amplitude), linear theory | |  |
| [`spherical_collapse`](reference/problems.qmd#spherical_collapse) | cold collapse with isolated boundaries | cold free fall; Quokka's run, in `test/data/quokka`, as the cross-check of the transliteration | |  |
| [`isothermal_atmosphere`](reference/problems.qmd#isothermal_atmosphere) | hydrostatic balance in a uniform external field, along each axis and oblique | the exponential atmosphere; measured with [`atmosphere_errors`](reference/problems.qmd#atmosphere_errors) | |  |
| [`bonnor_ebert`](reference/problems.qmd#bonnor_ebert) | hydrostatic balance under self-gravity in 3D, with isolated boundaries | the isothermal Lane-Emden sphere; measured with [`bonnor_ebert_measures`](reference/problems.qmd#bonnor_ebert_measures) | |  |

The setups and the results: [Self-gravity test problems](tests-gravity.md).

## Particles

| Problem                                                                 | What it tests                                                                                                                     | Reference solution                                                                                                                                 | Metrics | Results elsewhere |
|:------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------|:-------:|:------------------|
| [`binary_orbit`](reference/problems.qmd#binary_orbit)                   | two particles on a circular orbit, through the mesh                                                                               | [`binary_state`](reference/problems.qmd#binary_state), the Kepler orbit                                                                            |         |                   |
| [`oscillation_in_sphere`](reference/problems.qmd#oscillation_in_sphere) | a massless particle oscillating through a uniform body                                                                            | [`oscillation_omega2`](reference/problems.qmd#oscillation_omega2)                                                                                  |         |                   |
| [`sink_overlap`](reference/problems.qmd#sink_overlap)                   | sinks whose accretion zones overlap, at rest and boosted                                                                          | [`bondi_hoyle_rate`](reference/problems.qmd#bondi_hoyle_rate), the four-sink profile                                                               |         |                   |
| [`sink_bondi_hoyle`](reference/problems.qmd#sink_bondi_hoyle)           | the accretion rate of a sink moving through uniform gas                                                                           | [`bondi_hoyle_rate`](reference/problems.qmd#bondi_hoyle_rate)                                                                                      |         |                   |
| [`sink_formation`](reference/problems.qmd#sink_formation)               | a sink formed at a Jeans-unstable density peak                                                                                    | one sink with the mass above $\rho_J$, mass conserved                                                                                              |         |                   |
| [`sn_remnant`](reference/problems.qmd#sn_remnant)                       | one supernova in uniform gas with cooling, from $n_{\rm H} = 0.1$ to 100 cm$^{-3}$, with the composite scheme and with heat alone | [`sn_terminal_momentum`](reference/problems.qmd#sn_terminal_momentum), the empirical $2.8\times10^5\,M_\odot\,{\rm km\,s^{-1}}\,n_{\rm H}^{-0.17}$ |         |                   |

The setups and the results: [Particle test problems](tests-particles.md).

## Photochemistry

| Problem                                                     | What it tests                                                                                                                                            | Reference solution                                                                                                                                                                                                                        | Metrics | Results elsewhere |
|:------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------:|:------------------|
| [`stromgren_iliev`](reference/problems.qmd#stromgren_iliev) | Iliev et al. (2006) Tests 1 and 2: an H II region, isothermal or with heating and cooling; Iliev et al. (2009) Test 5: its expansion, with hydrodynamics | [`stromgren_radius_analytic`](reference/problems.qmd#stromgren_radius_analytic), [`stromgren_radius_finite_c`](reference/problems.qmd#stromgren_radius_finite_c); measured with [`ionized_radius`](reference/problems.qmd#ionized_radius) |         |                   |
| [`dtype_front`](reference/problems.qmd#dtype_front)         | Quokka's `DTypeFront_JAFF`: a D-type front in dense, cold gas with heating and cooling                                                                   | [`dtype_front_reference`](reference/problems.qmd#dtype_front_reference), [`dtype_equilibrium_temperatures`](reference/problems.qmd#dtype_equilibrium_temperatures)                                                                        |         |                   |

The setups and the results: [Photochemistry test problems](tests-photochemistry.md).

## Cooling

| Problem                                                         | What it tests                                                                                                                   | Reference solution                                                                               | Metrics | Results elsewhere |
|:----------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------|:-------:|:------------------|
| [`resampled_cooling`](reference/problems.qmd#resampled_cooling) | Quokka's `ResampledCoolingTest`: isochoric cooling from $10^7$ K to $10^4$ K by the resampled Grackle table, with either solver | [`cooling_reference`](reference/problems.qmd#cooling_reference), Grackle's history; Quokka's run |         |                   |
| [`power_law_cooling`](reference/problems.qmd#power_law_cooling) | isochoric cooling by a power law $\Lambda \propto T^{\alpha}$, integrated by the Heun-Euler pair                                | [`power_law_cooling_exact`](reference/problems.qmd#power_law_cooling_exact)                      |         |                   |

The setups and the results: [Cooling test problems](tests-cooling.md).
