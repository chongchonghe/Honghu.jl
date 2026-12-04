# Test problems and verification

Every built-in problem, and for each physics module its test problems with their setup, a figure and the measured errors, then the properties the unit tests check. The equations and methods are on the Physics pages.

The test problems in `Honghu.Problems`. Each problem function returns `(sim, tmax)`: a [`Simulation`](reference/simulation.qmd#Simulation) with its initial conditions set, and the end time of the test. Every problem takes `n` for the resolution (`nx` is accepted as an alias), and forwards its other keywords to `Simulation`. A problem marked "metrics" has a [`default_metrics`](reference/output.qmd#default_metrics) method, so [`compare`](reference/output.qmd#compare) scores it without further arguments. The full signatures and defaults are on the reference page [Test problems](reference/problems.qmd).

```julia
sim, tmax = Honghu.Problems.kelvin_helmholtz(n = 512)
run!(sim; tmax, outdir = "kh", dtout = 0.02)
```

The example scripts are in [`examples/`](https://github.com/chongchonghe/Honghu.jl/tree/main/examples).

## 1. Hydrodynamics

The equations and the method are in [Hydrodynamics](hydrodynamics.md).

| Problem | What it tests | Reference solution | Metrics | Example script | Results elsewhere |
|:---|:---|:---|:---:|:---|:---|
| [`sod_shock_tube`](reference/problems.qmd#sod_shock_tube) | shocks, contacts, rarefactions in 1D | [`sod_exact`](reference/problems.qmd#sod_exact) | yes | `sod_1d.jl`, `compare_schemes.jl` |  |
| [`smooth_advection`](reference/problems.qmd#smooth_advection) | order of accuracy of the reconstruction | the initial condition, after one crossing | yes | `compare_schemes.jl` |  |
| [`kelvin_helmholtz`](reference/problems.qmd#kelvin_helmholtz) | 2D shear instability, exact conservation | none | | `kelvin_helmholtz_2d.jl` | |
| [`sedov_blast`](reference/problems.qmd#sedov_blast) | 3D strong explosion, spherical symmetry on a Cartesian grid | the Sedov-Taylor radius | yes | `sedov_3d.jl` |  |

The figures and the numbers in the tables are made by `julia --project=. -t auto docs/make_figures.jl sod convergence sedov`, about half a minute on 8 threads.

### 1.1 Sod shock tube

A Riemann problem with a shock, a contact and a rarefaction, against its exact solution.

| Setup | |
|:---|:---|
| Physics | hydrodynamics, HLLC, PPM, SSPRK2, $\gamma = 1.4$ |
| Domain | $[0, 1]$, 64, 128 and 256 cells |
| Initial condition | $(\rho, p) = (1, 1)$ for $x < 0.5$ and $(0.125, 0.1)$ for $x > 0.5$, at rest |
| Boundary conditions | outflow |
| Evolution | $t = 0$ to 0.2; Courant number 0.4 |
| Reference | the exact Riemann solution, [`sod_exact`](reference/problems.qmd#sod_exact) |
| Run | [`sod_shock_tube`](reference/problems.qmd#sod_shock_tube)`(n = 256)` |

![Sod at t = 0.2 with 256 cells: Honghu (dots) against the exact solution (line).](figures/sod.png)

| $n$ | relative $L_1$ error of $\rho$ | floor repairs |
|---:|---:|---:|
| 64 | $1.00\times10^{-2}$ | 0 |
| 128 | $4.79\times10^{-3}$ | 0 |
| 256 | $2.50\times10^{-3}$ | 0 |

The error halves when the resolution doubles: with discontinuities in the solution, first order is the best any scheme can do.

### 1.2 Smooth advection: order of accuracy

A sine wave in density carried once across a periodic box. The exact solution returns to the initial condition, so the error measures the order of each reconstruction.

| Setup | |
|:---|:---|
| Physics | hydrodynamics, HLLC, PCM, PLM (MC limiter) or PPM, SSPRK3 (so that the time error does not limit the order), $\gamma = 5/3$ |
| Domain | $[0, 1]$, 16 to 256 cells, periodic |
| Initial condition | $\rho = 1 + 0.5\sin 2\pi x$, $v = 1$, $p = 1$ |
| Evolution | one crossing, $t = 0$ to 1; Courant number 0.4 |
| Reference | the initial condition |
| Run | [`smooth_advection`](reference/problems.qmd#smooth_advection)`(n = 64, reconstruction = PPM(), integrator = SSPRK3())` |

![The $L_1$ error of $\rho$ against resolution, with reference slopes of order 1, 2 and 3.](figures/convergence.png)

| $n$ | PCM | PLM | PPM |
|---:|---:|---:|---:|
| 16 | $2.27\times10^{-1}$ | $2.78\times10^{-2}$ | $2.43\times10^{-2}$ |
| 32 | $1.47\times10^{-1}$ | $9.96\times10^{-3}$ | $5.40\times10^{-3}$ |
| 64 | $8.45\times10^{-2}$ | $3.01\times10^{-3}$ | $1.30\times10^{-3}$ |
| 128 | $4.55\times10^{-2}$ | $8.09\times10^{-4}$ | $2.93\times10^{-4}$ |
| 256 | $2.36\times10^{-2}$ | $2.05\times10^{-4}$ | $6.12\times10^{-5}$ |
| order, last two | 0.95 | 1.98 | 2.26 |

Relative $L_1$ errors. PCM and PLM converge at first and second order. PPM stops below third order because its monotonicity constraint flattens the parabola at the two extrema of the sine wave, as in Athena++ and Quokka.

### 1.3 Sedov blast

A point explosion in 3D, whose shock must stay spherical on a Cartesian grid and follow the similarity solution.

| Setup | |
|:---|:---|
| Physics | hydrodynamics, HLLC, PPM, SSPRK2, $\gamma = 5/3$ |
| Domain | $[-0.5, 0.5]^3$, $96^3$ cells |
| Initial condition | $\rho = 1$, at rest, $p = 10^{-5}$; an energy $E = 1$ as pressure in a sphere of radius $3.5\,\Delta x$ at the centre |
| Boundary conditions | outflow |
| Evolution | $t = 0$ to 0.05; Courant number 0.4 |
| Reference | the Sedov-Taylor radius $R = 1.15\,(E t^2/\rho)^{1/5}$ |
| Run | [`sedov_blast`](reference/problems.qmd#sedov_blast)`(n = 96)` |

![The density in the mid-plane, and the density of every cell against its radius, with the Sedov-Taylor radius.](figures/sedov.png)

| $n$ | relative error of the shock radius | floor repairs |
|---:|---:|---:|
| 96 | $5.7\times10^{-3}$ | 0 |

Every cell falls on one radial profile, so the grid leaves no visible imprint on the blast.

### 1.4 What the unit tests check

The unit tests check properties rather than tuned numbers:

- smooth-advection convergence at the rates of section 1.2: 1 for PCM, 2 for PLM and 2.3 for PPM;
- Toro's five shock tubes, including the "123" near-vacuum problem and both strong blasts, without triggering positivity floors.
- conservation of mass, momentum, and total energy to $10^{-14}$ relative on periodic boundaries, and bitwise-comparable profiles when the same 1D problem is run along $x$, $y$, or $z$.

## 2. Radiation

The equations and the method are in [Radiation transport](radiation.md).

| Problem | What it tests | Reference solution | Metrics | Example script | Results elsewhere |
|:---|:---|:---|:---:|:---|:---|
| [`radiation_streaming`](reference/problems.qmd#radiation_streaming) | free-streaming limit: the front must move at exactly $\hat{c}$ | front at $\hat{c}t$ | yes | | |
| [`radiation_diffusion`](reference/problems.qmd#radiation_diffusion) | static diffusion limit | [`diffusion_exact`](reference/problems.qmd#diffusion_exact), a Gaussian | yes | | |
| [`matter_coupling`](reference/problems.qmd#matter_coupling) | stiff energy exchange, equilibrium and exact energy conservation | radiative equilibrium | | |  |
| [`marshak_wave`](reference/problems.qmd#marshak_wave) | non-equilibrium radiation-driven heat wave | none | | `marshak_wave.jl` |  |
| [`marshak_vaytet`](reference/problems.qmd#marshak_vaytet) | the same wave with a $\nu^{-2}$ opacity and $N_g$ groups, which a grey run cannot reproduce | none; the metrics are the front position and the wall temperature | yes | | [coupling](coupling-findings.md) |
| [`radhydro_shock`](reference/problems.qmd#radhydro_shock) | Mach 3 radiative shock | [`radhydro_shock_exact`](reference/problems.qmd#radhydro_shock_exact), Lowrie & Edwards (2008) | yes | | |
| [`radhydro_shock_super`](reference/problems.qmd#radhydro_shock_super) | Mach 5 supercritical radiative shock, the problem most sensitive to the reduced speed of light | a $\hat{c} = c$ run | | `irsla_paper.jl` | [reduced speed of light](rsla-findings.md) |
| [`radhydro_pulse_dyn`](reference/problems.qmd#radhydro_pulse_dyn) | advected radiation pulse in the dynamic diffusion limit | a $\hat{c} = c$ run | | `irsla_paper.jl` | [reduced speed of light](rsla-findings.md) |
| [`radiation_shadow`](reference/problems.qmd#radiation_shadow) | M1 casting a sharp shadow behind an opaque clump | none | | `radiation_shadow.jl` |  |
| [`rad_dust`](reference/problems.qmd#rad_dust) | gas cooling through dust that radiates, grey or multigroup | [`rad_dust_reference`](reference/problems.qmd#rad_dust_reference) | | | [dust coupling](coupling-new-method-dust.md) |

The figures and the numbers in the tables are made by `julia --project=. -t auto docs/make_figures.jl diffusion marshak shadow radshock`, about half a minute on 8 threads.

### 2.1 Static diffusion

A Gaussian pulse of radiation diffusing through a purely scattering medium. Cells several mean free paths thick must still give the diffusion solution: this is the asymptotic-preserving property of the scheme.

| Setup | |
|:---|:---|
| Physics | radiation only (the gas is fixed), M1 closure, no $v/c$ terms, $c = \hat c = 1$; pure scattering, $\kappa_F = 300$, $\kappa_P = \kappa_E = 0$, $\rho = 1$ |
| Domain | $[0, 1]$, 32, 64 and 128 cells, periodic; $\rho\kappa_F\Delta x$ = 9.4, 4.7 and 2.3 |
| Initial condition | $E = \exp[-(x - 0.5)^2/(2\sigma_0^2)]$ with $\sigma_0 = 0.05$, $F = 0$ |
| Evolution | $t = 0$ to 1; IMEX PD-ARS; Courant number 0.3 |
| Reference | a Gaussian with $\sigma^2 = \sigma_0^2 + 2Dt$, $D = c/(3\rho\kappa_F)$, [`diffusion_exact`](reference/problems.qmd#diffusion_exact) |
| Run | [`radiation_diffusion`](reference/problems.qmd#radiation_diffusion)`(n = 128)` |

![The radiation energy at t = 1 against the analytic Gaussian, at three resolutions.](figures/diffusion.png)

| $n$ | relative $L_1$ error of $E$ |
|---:|---:|
| 32 | $5.9\times10^{-2}$ |
| 64 | $6.1\times10^{-3}$ |
| 128 | $1.3\times10^{-3}$ |

### 2.2 Marshak wave

A cold, optically thick slab heated from one side by a wall in radiative equilibrium. The radiation runs ahead of the gas, so $T_\mathrm{rad}$ and $T_\mathrm{gas}$ separate at the front and merge behind it.

| Setup | |
|:---|:---|
| Physics | radiation and the gas energy (the gas does not move), M1 closure, no $v/c$ terms, $c = \hat c = a_r = c_v = 1$, $\kappa = 300$, $\rho = 1$ |
| Domain | $[0, 1]$, 256 cells |
| Initial condition | $T = 10^{-4}$, $E = a_r T^4$, $F = 0$ |
| Boundary conditions | at $x = 0$, a wall with $E = a_r T_\mathrm{wall}^4$, $T_\mathrm{wall} = 1$, $F = 0$; outflow at $x = 1$ |
| Evolution | $t = 0$ to 1; IMEX PD-ARS; Courant number 0.3 |
| Reference | none |
| Run | [`marshak_wave`](reference/problems.qmd#marshak_wave)`(n = 256)` |

![$T_\mathrm{rad}$ (solid) and $T_\mathrm{gas}$ (dashed) at t = 0.1, 0.3 and 1.](figures/marshak.png)

### 2.3 Shadow

A beam strikes an opaque clump. The M1 closure keeps the direction of the radiation, so the clump casts a sharp shadow, which a diffusion scheme would fill in.

| Setup | |
|:---|:---|
| Physics | radiation only, M1 closure, no $v/c$ terms, $c = \hat c = 1$, $\kappa = 1$; the clump has $\rho = 10^3$ and a very large heat capacity, so it absorbs without re-emitting, and the background has $\rho = 10^{-2}$ |
| Domain | $[0, 1]\times[-0.2, 0.2]$, $280\times112$ cells |
| Initial condition | $E = 10^{-10}$, $F = 0$; an elliptical clump with semi-axes $(0.10, 0.06)$, centred at $(0.25, 0)$ |
| Boundary conditions | a beam at $x = 0$, $E = 1$, $F_x = 0.999\,cE$; outflow elsewhere |
| Evolution | $t = 0$ to 1.5; Courant number 0.3 |
| Reference | none |
| Run | [`radiation_shadow`](reference/problems.qmd#radiation_shadow)`()` |

![$\log_{10} E$ at t = 1.5, and $E$ along the axis behind the clump and in the unobstructed beam.](figures/shadow.png)

| $x$ | $E$ behind the clump / $E$ in the beam |
|---:|---:|
| 0.5 | $4.6\times10^{-13}$ |
| 0.75 | $1.1\times10^{-10}$ |
| 1.0 | $1.4\times10^{-2}$ |

The shadow is dark over ten decades behind the clump. Far downstream it fills in: M1 holds one flux vector per cell, so it cannot represent the two beams that cross there.

### 2.4 Mach 3 radiative shock

An optically thick, strongly coupled shock (Lowrie & Edwards 2008). The radiation preheats the gas ahead of the shock, and just behind it the gas temperature overshoots its downstream value, the Zel'dovich spike ($4.26$ against $3.66$). The spike appears only if the $v/c$ terms of the coupling, the implicit solve and the shock capturing are all right.

| Setup | |
|:---|:---|
| Physics | radiation hydrodynamics, HLLC, PPM, SSPRK2, $\gamma = 5/3$; Eddington closure, as the reference solution assumes; $v/c$ terms kept; $c = 1732$ and $\hat c = 40$ ($\hat c/c = 0.023$), $a_r = 10^{-4}$, absorption cross section $10^6$; dimensionless units with upstream $\rho = T = c_s = 1$ |
| Domain | $[0, 0.0158]$, 9.1 mean free paths, 256 cells |
| Initial condition | the upstream and downstream Rankine-Hugoniot states of a Mach 3 shock, joined at $x = 0.013$ |
| Boundary conditions | the two states held fixed |
| Evolution | three shock-crossing times, $t = 0$ to 0.0158; Courant numbers 0.4 |
| Reference | the semi-analytic solution of Lowrie & Edwards (2008), [`radhydro_shock_exact`](reference/problems.qmd#radhydro_shock_exact) |
| Run | [`radhydro_shock`](reference/problems.qmd#radhydro_shock)`(n = 256)` |

![The gas and radiation temperatures against the semi-analytic solution, and the Zel'dovich spike.](figures/radshock.png)

| $n$ | relative $L_1$ error of $T_\mathrm{rad}$ | peak $T_\mathrm{gas}$ (exact 4.26) | floor repairs |
|---:|---:|---:|---:|
| 256 | 0.19% | 4.21 | 0 |

Quokka's tolerance for this test is 1%.

### 2.5 What the unit tests check

The unit tests check properties rather than tuned numbers:

- radiation free streaming with the front arriving at $\hat{c}t$ to 2% and $|\mathbf{F}| \le cE$ everywhere, and static diffusion with relative $L_1$ errors of 0.6%, 0.13%, and 0.06% at 64, 128, and 256 cells against the analytic Gaussian regardless of cell optical depth.
- stiff matter-radiation coupling: a single step $10^{5}$ times longer than the coupling time lands on radiative equilibrium while conserving $E_\mathrm{int} + (c/\hat{c})E_r$ to $10^{-13}$, and radiation momentum transfer matches $\Delta p = (\rho\kappa/c)F_0(1-e^{-\hat{c}\rho\kappa t})/(\hat{c}\rho\kappa)$ to 1% with second-order convergence.
- the Mach 3 radiative shock to $0.19\%$ relative $L_1$ error in $T_\mathrm{rad}$ at 256 cells against the semi-analytic solution, with the Zel'dovich spike at $4.21$ (exact $4.26$) and zero positivity floor repairs.
- multigroup consistency: at $N_g = 1$ the multigroup source step matches the grey $2\times2$ driver to round-off across $\kappa \in [0, 10^9]$, an optically thick multigroup cell relaxes onto $a_rT^4f_g(T)$ in every group, and at intermediate optical depths the two single-step coupling solvers converge toward the error-controlled ODE reference at second order in $\Delta t$.

## 3. Magnetohydrodynamics

The equations and the method are in [Magnetohydrodynamics](mhd.md).

| Problem | What it tests | Reference solution | Metrics | Example script | Results elsewhere |
|:---|:---|:---|:---:|:---|:---|
| [`brio_wu`](reference/problems.qmd#brio_wu) | MHD shock tube | Quokka's run, in `test/data/quokka` | | `mhd_shock_tubes.jl` |  |
| [`ryu_jones_2a`](reference/problems.qmd#ryu_jones_2a) | MHD shock tube with all seven waves | Quokka's run, in `test/data/quokka` | | `mhd_shock_tubes.jl` |  |
| [`alfven_wave`](reference/problems.qmd#alfven_wave) | oblique circularly polarised Alfven wave: second-order convergence of MHD | the initial condition, after one period | | |  |
| [`orszag_tang`](reference/problems.qmd#orszag_tang) | 2D MHD vortex with interacting shocks, $\nabla\cdot\mathbf{b}$ at round-off | none | | `orszag_tang.jl` |  |
| [`boris_pulse`](reference/problems.qmd#boris_pulse) | Boris correction: a pulse crossing from dense gas into a magnetised low-density region | the linear solution, [`jump_exact`](reference/problems.qmd#jump_exact) | | `boris_paper.jl` |  |
| [`boris_wave`](reference/problems.qmd#boris_wave) | Boris correction: linear waves on a moving background, the stability boundary | the linear solution | | `boris_paper.jl` |  |
| [`orszag_tang_mmt19`](reference/problems.qmd#orszag_tang_mmt19) | Boris correction on the Orszag-Tang vortex of Matsumoto et al. (2019) | ideal MHD on the same grid | | `boris_paper.jl` |  |
| [`coronal_loop`](reference/problems.qmd#coronal_loop) | Boris correction: flows through a corrected region in 3D | ideal MHD on the same grid | | `boris_paper.jl` |  |
| [`stratified_layer`](reference/problems.qmd#stratified_layer) | Boris correction: waves driven up a stratified atmosphere | ideal MHD on the same grid | | `boris_paper.jl` |  |

The figures and the numbers in the tables are made by `julia --project=. -t auto docs/make_figures.jl mhd`, about half a minute on 8 threads.

### 3.1 Brio-Wu shock tube

A Riemann problem with every MHD wave but the rotational one, compared against Quokka run with the same scheme and the same time step.

| Setup | |
|:---|:---|
| Physics | MHD, HLLD, $\gamma = 2$ |
| Domain | $[0, 1]$, 256 cells (Quokka: a $256\times16\times16$ box periodic across) |
| Initial condition | $(\rho, p, b_y) = (1, 1, 1)$ for $x < 0.5$ and $(0.125, 0.1, -1)$ for $x > 0.5$, at rest, $b_x = 0.75$ |
| Boundary conditions | outflow (Quokka: the initial states) |
| Evolution | $t = 0$ to 0.1 in steps of $2.5\times10^{-4}$; SSPRK2; PCM, PLM (Sweby, $\beta = 1.5$, Quokka's default) or PPM |
| Reference | Quokka's `MHDBrioWuShockTube` with `emf_compute_scheme = Quokka2026`, `emf_averaging_scheme = LondrilloDelZanna2004`, `rk_integrator_order = 2`, in `test/data/quokka` |
| Run | [`brio_wu`](reference/problems.qmd#brio_wu)`(n = 256, reconstruction = PLM(Sweby(1.5)), integrator = SSPRK2())` |

![Brio-Wu at t = 0.1 with PLM: Honghu (dots) against Quokka (line).](figures/mhd_bw.png)

| $L_1$ difference from Quokka | $\rho$ | $u_x$ | $u_y$ | $p$ | $b_y$ |
|:---|---:|---:|---:|---:|---:|
| PCM | $2.4\times10^{-13}$ | $1.8\times10^{-11}$ | $9.9\times10^{-12}$ | $5.8\times10^{-12}$ | $2.8\times10^{-12}$ |
| PLM | $1.9\times10^{-3}$ | $1.7\times10^{-2}$ | $7.5\times10^{-3}$ | $2.3\times10^{-3}$ | $1.9\times10^{-3}$ |
| PPM | $2.8\times10^{-3}$ | $2.7\times10^{-2}$ | $1.6\times10^{-2}$ | $3.6\times10^{-3}$ | $3.1\times10^{-3}$ |

With PCM the two codes run the same scheme and agree to round-off. With PLM and PPM they agree to round-off too ($3\times10^{-12}$) once this code applies Quokka's shock flattening and reconstructs the specific internal energy, as Quokka does (`flattening = true, reconstruct_eint = true`); with the defaults they differ by these two choices. The PLM limiters are the same.

### 3.2 Ryu-Jones 2a shock tube

All seven MHD waves, with a field out of the plane of the jump.

| Setup | |
|:---|:---|
| Physics | MHD, HLLD, $\gamma = 5/3$ |
| Domain, boundary conditions, reference | as Brio-Wu, with Quokka's `MHDRyuJones2aShockTube`, compared on $x < 0.9$ |
| Initial condition | $(\rho, p, \mathbf u, b_y) = (1.08, 0.95, (1.2, 0.01, 0.5), 3.6/\sqrt{4\pi})$ for $x < 0.5$ and $(1, 1, \mathbf 0, 4/\sqrt{4\pi})$ for $x > 0.5$, $b_x = b_z = 2/\sqrt{4\pi}$ |
| Evolution | as Brio-Wu, to $t = 0.2$ |
| Run | [`ryu_jones_2a`](reference/problems.qmd#ryu_jones_2a)`(n = 256, reconstruction = PLM(Sweby(1.5)), integrator = SSPRK2())` |

![Ryu-Jones 2a at t = 0.2 with PLM: Honghu (dots) against Quokka (line).](figures/mhd_rj.png)

| $L_1$ difference, $x < 0.9$ | $\rho$ | $u_x$ | $u_y$ | $u_z$ | $p$ | $b_y$ | $b_z$ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| PCM | $9.0\times10^{-16}$ | $1.1\times10^{-15}$ | $7.6\times10^{-15}$ | $8.0\times10^{-16}$ | $1.1\times10^{-15}$ | $6.8\times10^{-16}$ | $8.6\times10^{-16}$ |
| PLM | $2.7\times10^{-4}$ | $2.3\times10^{-4}$ | $2.1\times10^{-3}$ | $3.1\times10^{-4}$ | $2.4\times10^{-4}$ | $1.4\times10^{-4}$ | $2.7\times10^{-4}$ |
| PPM | $5.7\times10^{-4}$ | $8.1\times10^{-4}$ | $3.2\times10^{-3}$ | $3.6\times10^{-4}$ | $7.2\times10^{-4}$ | $4.7\times10^{-4}$ | $5.5\times10^{-4}$ |

By $t = 0.2$ the fast shock reaches $x = 1$, where the two boundary conditions differ, hence the window.

### 3.3 Circularly polarised Alfven wave

An exact nonlinear solution of ideal MHD (Toth 2000), oblique to the grid, which measures the order of accuracy.

| Setup | |
|:---|:---|
| Physics | MHD, HLLD, $\gamma = 5/3$ |
| Domain | $[0, 2]\times[0, 1]$, $2n \times n$ cells, periodic |
| Initial condition | along $\mathbf k = 2\pi(1/2, 1)$: $\rho = 1$, $p = 0.1$, $b_\parallel = 1$, $u_\parallel = 0$; across it $\mathbf b_\perp = 0.1(\sin\phi, \cos\phi)$, $\mathbf u_\perp = -\mathbf b_\perp$, $\phi = \mathbf k\cdot\mathbf x$; $\mathbf b_\perp$ from a vector potential |
| Evolution | one period, $t = 2/\sqrt5$; SSPRK2 |
| Reference | the initial condition |
| Run | [`alfven_wave`](reference/problems.qmd#alfven_wave)`(n = 64, reconstruction = PLM(Sweby(1.5)), integrator = SSPRK2())` |

![The $L_1$ error of $b_z$ after one period, over the amplitude.](figures/mhd_alfven.png)

| $n$ | PLM | order | PPM | order |
|---:|---:|---:|---:|---:|
| 16 | $7.27\times10^{-2}$ | | $4.71\times10^{-2}$ | |
| 32 | $2.58\times10^{-2}$ | 1.49 | $1.23\times10^{-2}$ | 1.94 |
| 64 | $7.05\times10^{-3}$ | 1.87 | $3.20\times10^{-3}$ | 1.94 |
| 128 | $1.77\times10^{-3}$ | 2.00 | $8.24\times10^{-4}$ | 1.96 |

Both converge at second order, the order of SSPRK2.

### 3.4 Orszag-Tang vortex

Interacting MHD shocks in 2D; the test of robustness and of $\nabla\cdot\mathbf b$.

| Setup | |
|:---|:---|
| Physics | MHD, HLLD, $\gamma = 5/3$ |
| Domain | $[0, 1]^2$, $256^2$ cells, periodic |
| Initial condition | $\rho = 25/(36\pi)$, $p = 5/(12\pi)$, $\mathbf u = (-\sin 2\pi y, \sin 2\pi x)$, $\mathbf b = (-\sin 2\pi y, \sin 4\pi x)/\sqrt{4\pi}$ |
| Evolution | $t = 0$ to 0.5; SSPRK2; PPM; Courant number 0.4 |
| Reference | none; Quokka's `OrszagTang` is the same vortex shifted by half the box |
| Run | [`orszag_tang`](reference/problems.qmd#orszag_tang)`(n = 256, integrator = SSPRK2())` |

![Orszag-Tang at t = 0.5: density, pressure and magnetic pressure.](figures/mhd_orszag_tang.png)

| steps | $\max\lvert\nabla\cdot\mathbf b\rvert\,\Delta x/\max\lvert\mathbf b\rvert$ | mass drift | energy drift | floor repairs |
|---:|---:|---:|---:|---:|
| 1440 | $1.5\times10^{-14}$ | $2.3\times10^{-13}$ | $1.9\times10^{-14}$ | 0 |

### 3.5 Boris correction

The figures and the numbers in the tables are made by `julia --project=. -t auto docs/make_figures.jl boris`. Settings: PPM of the specific internal energy with shock flattening (`reconstruct_eint = true, flattening = true`, as Quokka), SSP-RK2, HLLD, CFL number 0.3, $\gamma = 5/3$; "ideal" is `GlobalBoris(Inf)`. The paper's own pulse runs reconstruct the pressure instead, because with the specific internal energy a corrected contact with a transverse field is unstable (a fast pulse); the Alfvén pulse below has no transverse field at the contact, so both reconstructions are safe for it.

#### Boris: a magnetised low-density region at rest

The case the adaptive correction is built for: the light gas sets the step of ideal MHD while the dynamics happens in the dense gas.

| Setup | |
|:---|:---|
| Physics | MHD with the Boris correction, $c_{B0} = 2$ |
| Domain | $[0, 3]$, outflow, 256 cells per unit length |
| Initial condition | $\rho = 1$ for $x < 0.5$, $10^{-4}$ above; $b_x = 1$, uniform $p$ with $c_s = 0.1$ in the dense gas; an Alfvén pulse $b_y = 10^{-6}\exp[-(x - 0.15)^2/(2\cdot0.03^2)]$, the right-going eigenmode of the dense gas: $v_y = -b_y/\sqrt{\gamma_A}$, with $\gamma_A = 1$ for ideal MHD and the adaptive correction |
| Evolution | to $t = 0.2$, before the pulse reaches the light gas |
| Reference | the pulse moved at $v_A = 1$ |
| Run | [`boris_pulse`](reference/problems.qmd#boris_pulse)`(rho_low = 1e-4, boris = AdaptiveBoris(2.0))` |

![The pulse at t = 0.2.](figures/boris_pulse.png)

| Run | Steps | $L_1$ error of $b_y$ in the dense gas |
|:---|---:|---:|
| ideal | 17152 | 0.83% |
| global | 343 | 54.9% |
| adaptive | 343 | 0.83% |

The adaptive correction leaves the dense gas ideal ($\gamma_A = 1$ there) and has the error of ideal MHD at the step count of the global correction, 50 times fewer steps than ideal MHD. The global correction slows the pulse in the dense gas, where no correction is needed.

#### Boris: Brio-Wu shock tube

The shock tube of Brio & Wu (1988) with $\gamma = 5/3$, as Matsumoto, Miyoshi & Takasao (2019) run it: the light right half ($v_A = 3.5$) needs the correction, the dense left half less.

| Setup | |
|:---|:---|
| Physics | MHD with the Boris correction, $c_{B0} = 2$ |
| Domain | $[0, 1]$, outflow, 256 cells |
| Initial condition | $(\rho, p, b_y) = (1, 1, 1)$ for $x < 0.5$ and $(0.125, 0.1, -1)$ above, $b_x = 0.75$ |
| Evolution | to $t = 0.1$ |
| Reference | ideal MHD on the same grid |
| Run | [`brio_wu`](reference/problems.qmd#brio_wu)`(n = 256, gamma = 5/3, boris = AdaptiveBoris(2.0))` |

![Brio-Wu at t = 0.1.](figures/boris_tube.png)

| Run | Steps | $\langle\lvert\Delta\rho\rvert\rangle$ | $\langle\lvert\Delta b_y\rvert\rangle$ | Cells corrected |
|:---|---:|---:|---:|---:|
| ideal | 362 | | | 0% |
| global | 258 | $2.4\times10^{-2}$ | $6.4\times10^{-2}$ | 100% |
| adaptive | 269 | $1.1\times10^{-2}$ | $2.8\times10^{-2}$ | 48% |

Differences are the mean absolute differences from ideal MHD on the same grid. The adaptive correction is about 2.3 times closer to ideal MHD than the global one at nearly the same number of steps, and corrects only the light half, where $\gamma_A$ (right panel, last full step) rises to about 1.7, against up to 4.1 for the global correction.

#### What the Boris unit tests check

- the characteristic speeds against the roots of $(\gamma_A\lambda - u_n)(\lambda - u_n) = c_k^2$, and the adaptive rule: never above the floor, finite for any step, no inertia without a field;
- the two-inertia HLL, LLF and HLLD fluxes: the physical flux for a uniform state with any pair of inertias, the ideal flux with no inertia, HLLD equal to HLL with its blending weight at zero, a stationary contact and rotational discontinuity kept exact;
- $c_{B0} = \infty$ equal to ideal MHD to the bit, a uniform flow at $\rho_A/\rho = 10^{16}$ that keeps its velocity, a contact between dense ideal gas and light gas at $\gamma_A \sim 10^3$ that moves with velocity, pressure and field uniform to round-off, and one step that conserves the Boris variables on a periodic box;
- no cell above the step's budget, and a fast wave that is stable at $0.98$ times the stability boundary and grows at $1.02$;
- 2D equal to the thin periodic 3D box, $\nabla\cdot\mathbf b$ at round-off and no repair with every reconstruction and integrator, outflow boundaries, and a checkpoint from which a run continues to the bit;
- waves on a moving background at their closed-form speeds, converging at second order;
- Brio-Wu against Quokka's Boris branch with both corrections, to $10^{-11}$;
- the refusal of radiation, chemistry, self-gravity and `strang_sources`.

### 3.6 What the unit tests check

The unit tests check properties rather than tuned numbers:

- $\nabla\cdot\mathbf b$ below $10^{-13}$ after many steps, with the three solvers and every reconstruction and tableau, in 2D and in 3D;
- conservation of mass, momentum and energy on a periodic box, and a uniform oblique state preserved;
- periodic face images that stay equal to the bit, and the same shock tube along $x$, $y$ and $z$;
- 1D and 2D runs equal to thin periodic 3D boxes, and periodic face images that stay equal to the bit with noisy 2D data, which pins how far into the ghost cells the Riemann solves reach;
- a static current-free field at rest in an outflow box, and an Orszag-Tang run at plasma $\beta \approx 0.3$ that needs the floors;
- HLLD's flux exact at a stationary contact and a rotational discontinuity, a contact that stays sharp with HLLD and smears with HLL and LLF, HLL equal to HLLD with its blending weight at zero, and LD04 equal to the HLL flux of $b_t$ in 1D;
- radiation and chemistry steps in a magnetised cell that give the internal energy of the same run without a field;
- a checkpoint, which holds the face-centred field as well as the cells, from which a run continues to the bit;
- the comparisons with Quokka and the convergence of section 3, and a 2D comparison: Quokka's `OrszagTang` with PCM for 40 steps, which this code reproduces to $2\times10^{-15}$ (with PPM they differ by $2\times10^{-3}$; the PPM kernels are the same, and Quokka's flattening, whose shock detector can fire at pressure extrema at this resolution, is the likely cause; `flattening = true` has not been compared with Quokka in 2D).

## 4. Self-gravity

The equations and the method are in [Self-gravity](gravity.md).

| Problem | What it tests | Reference solution | Metrics | Example script | Results elsewhere |
|:---|:---|:---|:---:|:---|:---|
| [`jeans_wave`](reference/problems.qmd#jeans_wave) | a self-gravitating wave that oscillates or grows | [`jeans_amplitude`](reference/problems.qmd#jeans_amplitude), linear theory | | |  |
| [`spherical_collapse`](reference/problems.qmd#spherical_collapse) | cold collapse with isolated boundaries | Quokka's run, in `test/data/quokka`; cold free fall | | `spherical_collapse.jl` |  |

The figures and the numbers in the tables are made by `julia --project=. -t 8 docs/make_figures.jl gravity`, a few minutes on 8 threads, most of them the collapse.

### 4.1 Analytic potentials

The potential and the acceleration against analytic ones, with $f = 4\pi G\rho$: a periodic sinusoid, an isolated uniform sphere and an isolated uniform slab.

| Setup | |
|:---|:---|
| Physics | the Poisson solve alone |
| Domain | the unit box, $n^3$ cells (sphere, sinusoid) or $n$ cells (slab) |
| Source | periodic: $f = -3(2\pi)^2\sin 2\pi(x + y + z)$; sphere: $f = 1$ inside $r = 0.3$ about the centre, from volume fractions; slab: $f = 1$ for $\lvert x - 0.5\rvert < 1/4$ |
| Boundary conditions | periodic; isolated; isolated |
| Reference | $\phi = \sin 2\pi(x + y + z)$; $\phi = r^2/6 - R^2/2$ inside and $-R^3/(3r)$ outside; $\phi = (x^2 + a^2)/2$ inside and $a\lvert x\rvert$ outside |
| Run | `MultigridPoisson` or `OpenBoundaryPoisson`, `poisson_solve!(s; reltol = 1e-12)` |

![The $L_1$ error of $\phi$ (solid) and of $\lvert\mathbf g\rvert$ (dashed) against resolution.](figures/gravity_convergence.png)

| $n$ | sinusoid $\phi$ | sinusoid $\mathbf g$ | sphere $\phi$ | sphere $\mathbf g$ | slab $\phi$ |
|---:|---:|---:|---:|---:|---:|
| 16 | $8.30\times10^{-3}$ | $8.98\times10^{-2}$ | $1.30\times10^{-5}$ | $6.40\times10^{-4}$ | $2.44\times10^{-4}$ |
| 32 | $2.05\times10^{-3}$ | $2.23\times10^{-2}$ | $3.52\times10^{-6}$ | $1.57\times10^{-4}$ | $6.10\times10^{-5}$ |
| 64 | $5.12\times10^{-4}$ | $5.57\times10^{-3}$ | $8.75\times10^{-7}$ | $3.77\times10^{-5}$ | $1.53\times10^{-5}$ |
| 128 | | | | | $3.81\times10^{-6}$ |
| order | 2.00 | 2.00 | 2.01 | 2.06 | 2.00 |

$L_1$ errors; the order is from the last two resolutions. The slab's $\mathbf g$ is exact to round-off (below $2\times10^{-10}$): its discrete potential is the exact sum of the discrete Green's function, whose central difference between cells is exact.

All three converge at second order. The tests also check the multigrid against FFTW, which solves the same discrete equations: on periodic boxes by FFT with the discrete eigenvalues, and with sine transforms along faces with $\phi = 0$ for $p = 2$; the two agree to $10^{-10}$. The isolated solver converges to the Hockney & Eastwood (1988) FFT solution at second order (their Green's function is the continuum one, not the inverse of $L$), and James's moment expansion and interpolation alone, against the exact potential of the same face charges, cost less than $10^{-5}$ of $\max\lvert\phi\rvert$.

### 4.2 Jeans wave

A small adiabatic wave in a uniform self-gravitating gas, which oscillates or grows by the Jeans dispersion relation $\omega^2 = c_s^2k^2 - 4\pi G\rho_0$.

| Setup | |
|:---|:---|
| Physics | hydrodynamics (PPM, HLLC, SSPRK2), self-gravity, $\gamma = 5/3$ |
| Domain | the unit box, 32 or 128 cells in 1D, $64^2$ in 2D with the wave along the diagonal; periodic |
| Initial condition | $\rho = 1 + 10^{-4}\cos\mathbf k\cdot\mathbf x$, $p = \rho^\gamma/\gamma$, at rest; one wavelength across the box; $c_s = 1$ |
| Evolution | $k_J/k = 1/2$: half a period; $k_J/k = 2$: to $\gamma t = 2$; Courant number 0.4 |
| Reference | linear theory, $\cos\omega t$ or $\cosh\gamma t$ |
| Run | [`jeans_wave`](reference/problems.qmd#jeans_wave)`(n = 128, kJ_over_k = 2.0)` |

![The amplitude of the density mode against linear theory.](figures/gravity_jeans.png)

| relative error of the amplitude at the end | 1D, 32 | 1D, 128 | 2D, $64^2$ |
|:---|---:|---:|---:|
| $k_J/k = 1/2$, half a period | $1.4\times10^{-4}$ | $5.4\times10^{-6}$ | $1.2\times10^{-5}$ |
| $k_J/k = 2$, $\gamma t = 2$ | $5.4\times10^{-3}$ | $3.5\times10^{-4}$ | $1.2\times10^{-3}$ |

The growing wave converges at second order; the oscillating one is within $1.4\times10^{-4}$ at every resolution. The tests also check that the time integration is second order on a fixed grid.

### 4.3 Spherical collapse against Quokka

Quokka's `SphericalCollapse`: a cold sphere falling in on itself, with isolated boundaries.

| Setup | |
|:---|:---|
| Physics | hydrodynamics (PCM, SSPRK2), self-gravity, $G = 1$, $\gamma = 5/3$ |
| Domain | $[-0.6, 0.6]^3$, $32^3$ cells; reflecting walls, so isolated gravity |
| Initial condition | $\rho = \max(10^{-5},\,5[1 + \tanh((0.5 - r)/0.025)])$, $p = 0.1$, at rest |
| Evolution | $t = 0$ to 0.05 in steps of $5\times10^{-5}$ |
| Reference | Quokka's `SphericalCollapse` with `problem.num_particles = 0`, `hydro.reconstruction_order = 1`, `hydro.use_dual_energy = 0`, `poisson_reltol = 1e-12`, in `test/data/quokka`; and cold free fall, $\rho_c = \rho_0/\cos^6\beta$ with $t = (\beta + \sin\beta\cos\beta)/\sqrt{2GM/r_0^3}$ |
| Run | [`spherical_collapse`](reference/problems.qmd#spherical_collapse)`(n = 32, reconstruction = PCM(), integrator = SSPRK2())` |

![The central line at $t = 0.05$: Quokka (line), Honghu with Quokka's HLLC and with its own.](figures/gravity_collapse.png)

| max relative difference from Quokka on the central line, cells 2-31 | $\rho$ | $u_x$ | $\phi$ |
|:---|---:|---:|---:|
| Strang, Honghu's HLLC | $5.5\times10^{-3}$ | $3.7\times10^{-3}$ | $1.1\times10^{-4}$ |
| Strang, Quokka's HLLC | $3.5\times10^{-4}$ | $4.9\times10^{-3}$ | $5.6\times10^{-5}$ |
| Quokka's order, Quokka's HLLC | $3.6\times10^{-4}$ | $5.0\times10^{-3}$ | $4.1\times10^{-6}$ |

| $16^3$, $t = 0.004$, Strang against Quokka, $u_x$ | $\Delta t = 10^{-4}$ | $5\times10^{-5}$ | $2.5\times10^{-5}$ |
|:---|---:|---:|---:|
| max relative difference | $7.29\times10^{-6}$ | $3.61\times10^{-6}$ | $1.79\times10^{-6}$ |
| ratio | | 2.02 | 2.01 |

The central density at $t = 0.05$ is 12.19 against 11.79 for cold free fall: at $32^3$ with PCM the sphere's edge, two cells wide, is smeared into the falling core.

The potential of the initial state agrees with Quokka's to $2.2\times10^{-11}$, which checks the transliteration of James's method. Run in Quokka's order and with Quokka's current HLLC, which differs from Honghu's in its carbuncle blending and its Roe-averaged sound speed, Honghu reproduces Quokka to round-off for the first 10 steps (the tests hold it to $10^{-11}$ at $16^3$). After that a difference starts in the near-vacuum cells at the walls and grows there; its cause is not found yet (`future.md`). With Honghu's own HLLC the HLLC difference dominates. The difference of the Strang kicks from Quokka's ordering alone, measured at $16^3$ and $t = 0.004$ before the wall cells matter, is first order in $\Delta t$, as [section 2.4 of Self-gravity](gravity.md#the-kick-and-the-time-step) says.

### 4.4 Cost of a solve

The same sequence of 40 densities from a run, solved starting from the previous potential (warm, the default without particles) and from zero (cold, Quokka's way and the default with particles), at $64^3$ on 8 threads (Apple M5 Max):

| | warm: V-cycles | ms per solve | cold: V-cycles | ms per solve |
|:---|---:|---:|---:|---:|
| Jeans wave, periodic | 4.4 | 10.6 | 6.0 | 14.0 |
| spherical collapse, isolated | 0.3 | 7.1 | 11.0 | 47.4 |

A warm start helps most when the density changes little per step: in the collapse the step is set by the hot ambient gas (sound speed 129), and the previous potential usually already meets the tolerance, so most solves take no cycle at all.

### 4.5 What the unit tests check

The unit tests check properties rather than tuned numbers:

- multigrid equal to FFTW's solution of the same discrete equations, periodic and with $\phi = 0$ faces, and the same to the bit on one thread and many;
- second-order convergence for every boundary order $p$, the sphere, the 2D disk, the 1D slab equal to its discrete Green's function sum, and a symmetric source giving a symmetric potential;
- the kick changes only momentum and kinetic energy (density, scalars, field and pressure untouched), and on a periodic box conserves momentum to the solver's residual;
- one solve per step, and a new one after any change of density between steps, a floor included;
- a restart from a checkpoint repeats an uninterrupted run to the bit with a cold start and to the tolerance with a warm one;
- the Jeans wave against linear theory, second order in time, and the collapsing sphere's centre against free fall;
- the comparisons with Quokka of section 4.3, and allocation per cell in every new kernel.

## 5. Particles

The equations and the method are in [Particles](particles.md).

| Problem | What it tests | Reference solution | Metrics | Example script | Results elsewhere |
|:---|:---|:---|:---:|:---|:---|
| [`binary_orbit`](reference/problems.qmd#binary_orbit) | two particles on a circular orbit, through the mesh | [`binary_state`](reference/problems.qmd#binary_state), the Kepler orbit | | |  |
| [`oscillation_in_sphere`](reference/problems.qmd#oscillation_in_sphere) | a massless particle oscillating through a uniform body | [`oscillation_omega2`](reference/problems.qmd#oscillation_omega2) | | |  |

The figures and the numbers in the tables, those of [§2.2 of Particles](particles.md#kick-drift-kick) included, are made by `julia --project=. -t 8 docs/make_figures.jl particles`, about a minute on 8 threads.

### 5.1 The mesh force and a circular binary

The force between two particles against Newton's, and two equal masses on a circular orbit, as Quokka's `BinaryOrbitCICGravityOnly`.

| Setup | |
|:---|:---|
| Physics | `Gravitating` particles, frozen gas of zero density (`hydro = false`), $G = 1$ |
| Domain | $[-1, 1]^3$ or $[-1, 1]^2$, $32^3$ or $32^2$ cells; isolated boundaries |
| Initial condition | force: a unit mass and a massless particle, $d$ apart along an axis or a face diagonal; binary: two unit masses at $x = \pm d/2$ moving along $\pm y$ on a circular orbit, the pair centred on a cell corner |
| Evolution | binary: 10 orbits, $C_p = 0.5$ (25 to 100 steps per orbit); Poisson solve started from zero (the default with particles), `reltol = 1e-5` |
| Reference | $Gm/d^2$; in 3D the period $2\pi\sqrt{d^3/2Gm}$; in 2D (two lines of mass $m/L_z$ per length) $v^2 = Gm/L_z$ and the period $\pi d/v$; energy $\sum\tfrac12 mv^2 - Gm^2/r$ (3D) or $\sum\tfrac12 mv^2 + 2G(m/L_z)m\ln r$ (2D) and angular momentum constant |
| Run | [`binary_orbit`](reference/problems.qmd#binary_orbit)`(n = 32, dims = 3, separation = 8, orbits = 10)` |

![Left: the error of the mesh force between two particles against their separation. Right: the binary's phase error per orbit and the largest changes of energy and angular momentum over 10 orbits.](figures/particles_binary.png)

| force error $a/a_{\rm N} - 1$ | 2 cells | 4 | 8 | 16 |
|:---|---:|---:|---:|---:|
| along an axis | $+6.29\times10^{-2}$ | $+8.91\times10^{-2}$ | $+2.72\times10^{-2}$ | $+6.84\times10^{-3}$ |
| along a face diagonal | $-1.39\times10^{-1}$ | $-5.40\times10^{-2}$ | $-6.93\times10^{-3}$ | $-2.99\times10^{-3}$ |

| binary, 10 orbits | separation | steps per orbit | phase per orbit | max $\lvert\Delta E/E\rvert$ | max $\lvert\Delta L/L\rvert$ | max $\lvert\Delta r/r\rvert$ |
|:---|---:|---:|---:|---:|---:|---:|
| 3D | 4 | 25 | $+2.37\times10^{-2}$ | $1.54\times10^{-2}$ | $7.30\times10^{-3}$ | $3.26\times10^{-2}$ |
| | 8 | 50 | $+1.01\times10^{-2}$ | $1.48\times10^{-3}$ | $7.17\times10^{-4}$ | $6.31\times10^{-3}$ |
| | 16 | 101 | $+9.6\times10^{-4}$ | $8.43\times10^{-4}$ | $4.21\times10^{-4}$ | $1.81\times10^{-3}$ |
| 2D | 4 | 25 | $-9.8\times10^{-4}$ | $3.73\times10^{-3}$ | $3.38\times10^{-3}$ | $1.55\times10^{-2}$ |
| | 8 | 50 | $-3.7\times10^{-4}$ | $3.51\times10^{-3}$ | $6.87\times10^{-4}$ | $5.27\times10^{-3}$ |
| | 16 | 100 | $-1.8\times10^{-4}$ | $4.95\times10^{-4}$ | $2.47\times10^{-4}$ | $1.19\times10^{-3}$ |

The mesh force approaches Newton's as $(\Delta x/d)^2$ beyond about 4 cells, too strong along an axis and too weak along a diagonal; below 4 cells CIC softens it. This error is the scheme's, and Quokka's: CIC with the 7-point Laplacian and central differences, independent of the box size at a given separation in cells. It sets the 3D orbit: a force 2.7% too strong at 8 cells makes the binary run 1% ahead per orbit. Energy, angular momentum and separation do not drift secularly with the cold start, and their oscillation falls with resolution. In 2D the logarithmic potential is less sensitive to the force's anisotropy and the phase error is a few $10^{-4}$. The tests run both binaries at 8 cells, the 3D one for one orbit and the 2D one for two, with bounds at about twice the measured values, which a warm start exceeds.

### 5.2 Oscillation through a uniform body

A massless particle oscillates through a uniform body held static (frozen gas): inside, $\mathbf g = -\omega^2\mathbf r$, so the motion is harmonic.

| Setup | |
|:---|:---|
| Physics | one massless `Gravitating` particle, frozen gas (`hydro = false`), $G = 1$ |
| Domain | $[-1, 1]^D$, $n^D$ cells; isolated boundaries |
| Initial condition | $\rho = 1$ in a sphere (3D), cylinder (2D) or slab (1D) of radius $1/2$ about the centre, a cell belonging to it if its centre does, $\rho = 0$ outside; the particle at the centre, moving along $x$ at $\omega A$, $A = 1/4$ |
| Evolution | three periods in fixed steps of $P/200$; `reltol = 1e-12` |
| Reference | $\omega^2 = \tfrac43\pi G\rho$, $2\pi G\rho$, $4\pi G\rho$ in 3D, 2D, 1D, and $P = 2\pi/\omega$ |
| Run | [`oscillation_in_sphere`](reference/problems.qmd#oscillation_in_sphere)`(n = 32, dims = 3)` |

![Left: the trajectory against $A\sin(2\pi t/P)$. Right: the error of the measured period against resolution, with the leapfrog's own error.](figures/particles_oscillation.png)

| period error | $n = 16$ | 32 | 64 | 128 |
|:---|---:|---:|---:|---:|
| 1D slab | | $-4.11\times10^{-5}$ | $-4.11\times10^{-5}$ | $-4.11\times10^{-5}$ |
| 2D cylinder | | $-3.84\times10^{-4}$ | $4.49\times10^{-5}$ | $6.01\times10^{-5}$ |
| 3D sphere | $4.45\times10^{-3}$ | $5.72\times10^{-4}$ | $4.31\times10^{-4}$ | |

In 1D the error is the leapfrog's alone, $-(\omega\Delta t)^2/24 = -4.11\times10^{-5}$, at every resolution: inside a uniform slab of whole cells the discrete potential is exactly quadratic, its central difference exactly linear, and CIC interpolates a linear field exactly. The test holds the trajectory to the leapfrog's own solution $x_n = x_1\sin n\theta/\sin\theta$, $\cos\theta = 1 - (\omega\Delta t)^2/2$, within $10^{-9}$, the solver's residual. In 2D and 3D the body is a staircase of cells, whose field inside is linear only approximately; the error falls to a few $10^{-4}$ and then decreases slowly. The amplitude does not decay.

### 5.3 What the unit tests check

The unit tests check properties rather than tuned numbers:

- the deposit holds the particles' mass to $10^{-14}$, in 1D, 2D and 3D, on every kind of boundary, for particles on faces and corners;
- interpolation is the transpose of deposition: $\sum_p m_p\,\mathbf g(\mathbf x_p) = \sum_{\rm cells}\rho_p\,\mathbf g\,\Delta V$ for a random field $\mathbf g$;
- on a periodic box a lone particle stays at rest to $10^{-12}$, and gas and particles together conserve momentum to $10^{-11}$ of the mass over 20 steps, one solve per step;
- zero gas density with `hydro = false` stays zero, and the Poisson source then integrates to $4\pi G\sum m_p$;
- frozen gas is not kicked, and a gas run with an empty particle set is the gas run to the bit;
- every built-in type stores what its physics needs, a user-defined type works like a built-in one, and types that break the vocabulary or their modules' needs are refused;
- each boundary: a wrapped, a mirrored and a removed particle, with the loss counted;
- the time step, the oscillation and the binary of section 5;
- `warm_start = :auto` resolves to a cold start with gravitating particles and a warm one without, and explicit choices are kept;
- a restart from a checkpoint repeats the run to the bit (with the cold start), and checkpoints with other particle sets, another type under the same name, or no particles, are refused;
- allocation per particle in every new kernel, and the same bits from threaded and serial particle launches.

## 6. Photochemistry

The equations and the method are in [Photochemistry](photochemistry.md).

| Problem | What it tests | Reference solution | Metrics | Example script | Results elsewhere |
|:---|:---|:---|:---:|:---|:---|
| [`stromgren_iliev`](reference/problems.qmd#stromgren_iliev) | Iliev et al. (2006) Tests 1 and 2: an H II region, isothermal or with heating and cooling; Iliev et al. (2009) Test 5: its expansion, with hydrodynamics | [`stromgren_radius_analytic`](reference/problems.qmd#stromgren_radius_analytic), [`stromgren_radius_finite_c`](reference/problems.qmd#stromgren_radius_finite_c); measured with [`ionized_radius`](reference/problems.qmd#ionized_radius) | | `stromgren_sphere.jl` |  |
| [`dtype_front`](reference/problems.qmd#dtype_front) | Quokka's `DTypeFront_JAFF`: a D-type front in dense, cold gas with heating and cooling | [`dtype_front_reference`](reference/problems.qmd#dtype_front_reference), [`dtype_equilibrium_temperatures`](reference/problems.qmd#dtype_equilibrium_temperatures) | | | [source kernel findings](source-kernel-findings.md#the-d-type-phase-in-quokkas-test) |

The first three tests are from Iliev et al. (2006, 2009): an ionizing source switched on in uniform, static, neutral hydrogen. The figures and the numbers in their tables are made by `julia --project=. -t auto docs/make_figures.jl stromgren`, which takes about 12 minutes on 8 threads, and those of the D-type front by `docs/make_figures.jl dtype_front` (about 3 minutes). How the shape of the front depends on the kernel that spreads the source over the cells is measured in the [source kernel findings](source-kernel-findings.md).

### 6.1 Iliev Test 1: isothermal H II region

The front radius has an analytic solution ([section 1.8 of Photochemistry](photochemistry.md#a-reference-solution-the-h-ii-region)), so this test measures the accuracy of the transport, the chemistry and the reduced speed of light together.

| Setup | |
|:---|:---|
| Physics | radiation transport (M1, one ionizing band); photochemistry ([`HydrogenIliev1`](reference/chemistry.qmd#HydrogenIliev1)), isothermal at $10^4$ K, $\alpha_B = 2.59\times10^{-13}$ cm$^3$ s$^{-1}$, no collisional ionization; hydrodynamics off |
| Domain | the octant $[0, 6.6\ {\rm kpc}]^3$ with the source at the origin, $32^3$ cells ($\Delta x = 206$ pc) |
| Initial condition | $n_{\rm H} = 10^{-3}$ cm$^{-3}$, $T = 10^4$ K, $x = 1.2\times10^{-3}$, $N_\gamma = 0$, $\mathbf F_\gamma = 0$ |
| Boundary conditions | reflecting on the three faces through the source, outflow on the other three |
| Source | $\dot N = 5\times10^{48}$ s$^{-1}$ ($\dot N/8$ into the octant), monochromatic at 13.6 eV with $\sigma = 6.3\times10^{-18}$ cm$^2$, spread over a Gaussian of width $1.5\,\Delta x$ |
| Evolution | $t = 0$ to 500 Myr; $\hat c = 10^{-3}c$; radiation Courant number 0.3; `RosenbrockChem`, relative tolerance $10^{-2}$ |
| Reference | $r_I(t)$ for $\hat c = c$, and the finite-$\hat c$ front of Shapiro et al. (2006) |
| Run | [`stromgren_iliev`](reference/problems.qmd#stromgren_iliev)`(test = 1, n = 32, chat_factor = 1e-3)` |

![Iliev Test 1: the ionized radius against the two references (left), and the spherically averaged neutral fraction (right).](figures/stromgren_test1.png)

| $t$ (Myr) | $r_I$ (kpc) | finite $\hat c$ (kpc) | error | $\hat c = c$ (kpc) | error |
|---:|---:|---:|---:|---:|---:|
| 10 | 1.769 | 1.749 | +1.2% | 2.309 | −23.4% |
| 30 | 2.903 | 2.880 | +0.8% | 3.243 | −10.5% |
| 100 | 4.318 | 4.266 | +1.2% | 4.441 | −2.8% |
| 200 | 5.011 | 4.934 | +1.6% | 5.017 | −0.1% |
| 500 | 5.489 | 5.352 | +2.6% | 5.363 | +2.3% |

The front follows the finite-$\hat c$ solution to within 2.6% at all times. Early on it lags the $\hat c = c$ curve, because many of the photons are still in flight at $\hat c$, and it catches up as the front slows. The excess of about 2.5% at late times does not depend on $\hat c$ ([findings, section 3](photoionization-findings.md#the-reduced-speed-of-light-on-test-1)). The run had no failed chemistry solves.

### 6.2 Iliev Test 2: H II region with heating and cooling

The gas starts cold and is heated by the photoionizations. There is no analytic solution, and the result is checked for its shape.

| Setup | |
|:---|:---|
| Physics | as Test 1, but the network [`HydrogenIliev2`](reference/chemistry.qmd#HydrogenIliev2), with the energy equation: photoheating and cooling ([section 1.4 of Photochemistry](photochemistry.md#heating-and-cooling)), $\alpha_B(T)$ and collisional ionization |
| Domain, boundary conditions, evolution | as Test 1 |
| Initial condition | as Test 1, but $T = 100$ K and $x = 0$ |
| Source | as Test 1, but a $10^5$ K blackbody as one band: $\varepsilon = 29.65$ eV, $\sigma = 1.63\times10^{-18}$ cm$^2$, $\varepsilon_{\rm heat} = 16.05$ eV |
| Reference | none; the Test 1 solutions are shown for scale |
| Run | [`stromgren_iliev`](reference/problems.qmd#stromgren_iliev)`(test = 2, n = 32, chat_factor = 1e-3)` |

![Iliev Test 2: the ionized radius (left), and the spherically averaged neutral fraction (middle) and temperature (right).](figures/stromgren_test2.png)

| $t$ (Myr) | 10 | 30 | 100 | 200 | 500 |
|:---|---:|---:|---:|---:|---:|
| $r_I$ (kpc) | 1.764 | 2.938 | 4.468 | 5.296 | 5.978 |
| median $T$ where $x > 0.9$ (K) | 19100 | 16200 | 14300 | 13700 | 13700 |

The ionized gas is heated to about $1.4\times10^4$ K and the neutral gas ahead of the front stays at 100 K. Hot gas recombines more slowly ($\alpha_B \propto T^{-0.7}$), so the front ends about 11% beyond the Test 1 radius. By 500 Myr it reaches the outer faces of the box, so the last radius is a lower bound. The single band overheats the ionized gas by about 10% ([section 1.4 of Photochemistry](photochemistry.md#heating-and-cooling)), so these temperatures are not those of a full spectrum. The run had no failed chemistry solves.

### 6.3 Iliev Test 5: expansion of an H II region

As Test 2, but with hydrodynamics on: the hot ionized gas expands, and the front turns from R-type to D-type, behind a dense shell of swept-up neutral gas. There is no analytic solution; the approximate solutions of Spitzer (1978) and Hosokawa & Inutsuka (2006) bracket the late expansion.

| Setup | |
|:---|:---|
| Physics | hydrodynamics ($\gamma = 5/3$), radiation transport (M1, one ionizing band) and photochemistry ([`HydrogenIliev2`](reference/chemistry.qmd#HydrogenIliev2)), as Test 2 |
| Domain | the octant $[0, 15\ {\rm kpc}]^3$ with the source at the origin, $32^3$ cells ($\Delta x = 469$ pc) |
| Initial condition | as Test 2: $n_{\rm H} = 10^{-3}$ cm$^{-3}$, $T = 100$ K, $x = 0$, at rest |
| Boundary conditions | reflecting on the three faces through the source, outflow on the other three |
| Source | as Test 2 |
| Evolution | $t = 0$ to 500 Myr; $\hat c = 3\times10^{-4}c$; `RosenbrockChem` |
| Reference | none; Spitzer (1978), $r_S(1 + 7c_{\rm II}t/4r_S)^{4/7}$, and Hosokawa & Inutsuka (2006), with $c_{\rm II} \to \sqrt{4/3}\,c_{\rm II}$, both from $r_S = 5.39$ kpc at $t = 0$ with $c_{\rm II} = 12.8$ km s$^{-1}$, for scale |
| Run | [`stromgren_iliev`](reference/problems.qmd#stromgren_iliev)`(test = 5, n = 32, chat_factor = 3e-4)` |

![Iliev Test 5: the ionized radius against two approximate D-type solutions (left), and the spherically averaged density (middle) and temperature (right).](figures/stromgren_test5.png)

| $t$ (Myr) | 10 | 30 | 100 | 200 | 300 | 400 | 500 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| $r_I$ (kpc) | 1.637 | 2.281 | 4.167 | 5.806 | 7.108 | 8.226 | 9.223 |
| $n_{\max}/n_0$ | 1.03 | 1.17 | 1.49 | 2.41 | 2.97 | 3.08 | 3.21 |
| median $T$ where $x > 0.9$ (K) | 17800 | 16800 | 14700 | 14100 | 13900 | 13800 | 13600 |

The hot ionized gas pushes a shell of neutral gas ahead of the front: by 500 Myr the shell is 3.2 times denser than the ambient gas, and the centre has expanded to about a fifth of its initial density. The neutral gas ahead of the shell stays at 100 K, since this network neither heats nor cools neutral gas. The front stays 1 to 2 kpc behind both approximate solutions, which start at $r_S$ with no R-type phase and assume ionized gas at $10^4$ K; the single band overheats the gas here to about $1.4\times10^4$ K ([section 1.4 of Photochemistry](photochemistry.md#heating-and-cooling)), so this is a check of the expansion, not of its rate. The run had no failed chemistry solves and no density floors.

### 6.4 Quokka's D-type front

Quokka's `DTypeFront_JAFF` test, with Quokka's network: an H II region expanding into dense, cold neutral gas whose heating and cooling are fast, so that the ionized and the neutral gas stay near their equilibrium temperatures and the front follows the Spitzer solution. The checks are Quokka's.

| Setup | |
|:---|:---|
| Physics | hydrodynamics ($\gamma = 5/3$), radiation transport (M1, one band of 13.6–26 eV) and photochemistry ([`HydrogenDType`](reference/chemistry.qmd#HydrogenDType)): 4.88 eV of photoheating per ionization, case B recombination, collisional ionization, recombination, free-free and collisionally excited line cooling, and heating and cooling of the neutral gas |
| Domain | the octant $[0, 1.596\times10^{19}\ {\rm cm}]^3$ (5.17 pc), $32^3$ cells |
| Initial condition | neutral hydrogen at rest, $n_{\rm H} = 139.9$ cm$^{-3}$, $T = 37.11$ K (the neutral equilibrium), $10^{-10}$ cm$^{-3}$ of electrons and protons |
| Boundary conditions | reflecting on every face |
| Source | $Q = 4\times10^{46}$ s$^{-1}$ in the corner, spread by a Wendland C2 kernel with a support of 2 cells, as in Quokka |
| Evolution | $t = 0$ to $1.93\times10^{13}$ s $= 18.9\,t_s$; $\hat c = 10^{-3}c$; `BackwardEulerChem` |
| Reference | the Spitzer radius $r_s(1 + 7t/4t_s)^{4/7}$ with $T_{\rm eq} = 7808$ K, $r_s = 1.16\times10^{18}$ cm, $t_s = r_s/c_i$; the equilibrium temperatures 7808 K and 37.11 K. Quokka's checks: $\lvert r_{\rm eff} - r_{\rm Spitzer}\rvert \leq 3\sqrt3/2$ cells at the end, and the median temperatures of the cavity ($x_{\rm H^+} > 0.9$) and of the neutral gas ($x_{\rm H^0} > 0.9999$) within 5% of equilibrium |
| Run | [`dtype_front`](reference/problems.qmd#dtype_front)`(n = 32, solver = BackwardEulerChem())` |

![Quokka's D-type front: the effective radius against the Spitzer radius (left), their difference in cells with Quokka's tolerance (middle), and the median temperatures of the cavity and of the neutral gas against equilibrium (right).](figures/dtype_front.png)

| $t/t_s$ | 3.78 | 7.56 | 11.34 | 15.11 | 18.89 |
|:---|---:|---:|---:|---:|---:|
| $r_{\rm eff} - r_{\rm Spitzer}$ (cells) | +0.17 | +0.42 | +0.58 | +0.67 | +0.76 |
| cavity $T/T_{\rm eq} - 1$ | $-0.19\%$ | $-0.19\%$ | $-0.15\%$ | $-0.12\%$ | $-0.14\%$ |
| neutral $T/T_{\rm eq} - 1$ | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

Both checks pass at every output time, the radius by a margin of 1.8 cells at the end and the temperatures by a factor of 25. The radius runs slightly ahead of Spitzer, by 4% at the end. Backward Euler did not converge in 71 of $3.9\times10^8$ chemistry solves. At $64^3$ the run passes both checks too, with $+2.39$ cells at the end ([source kernel findings, section 4](source-kernel-findings.md#the-d-type-phase-in-quokkas-test)); `julia --project=. -t auto docs/make_figures.jl dtype_front64` draws this figure at $64^3$, into `artifacts/dtype_front/` rather than the site.

### 6.5 What the unit tests check

The unit tests check properties rather than tuned numbers:

- the generated Jacobians against a 256-bit finite difference, including the isothermal and floored cases, and the generated rates against hand-computed values;
- the photon budget, charge and the energy of [section 1.7 of Photochemistry](photochemistry.md#conservation-laws), with a photoionization-only network generated for the tests, to $10^{-10}$ in a cell and $10^{-8}$ in a whole run;
- the ionization equilibrium, and that it does not depend on $\hat c$;
- conservation of hydrogen and $\sum_s X_s = 1$ in moving gas;
- Iliev's Test 1 at $16^3$, within 4.5% of the finite-$\hat c$ solution, and Test 2, a growing front with hot gas behind it and cold gas ahead.
- Test 5 at $16^3$, a dense shell and a rarefied centre by 200 Myr, with the mass conserved to $10^{-12}$; Quokka's D-type front at $16^3$, both of Quokka's checks at 0.3 of its end time;
- that every source kernel puts exactly the source's photon rate into the cells.

## References

- Brio, M. & Wu, C. C. 1988, J. Comput. Phys., 75, 400.
- Felker, K. G. & Stone, J. M. 2018, J. Comput. Phys., 375, 1365.
- Gardiner, T. A. & Stone, J. M. 2005, J. Comput. Phys., 205, 509.
- Kriel, N., Cole-Kodikara, E., Wibking, B., Krumholz, M. R., He, C.-C., Sarkar, A. & Li, P. S. 2026, arXiv:2609.10816 (Quokka's MHD module).
- Londrillo, P. & Del Zanna, L. 2004, J. Comput. Phys., 195, 17.
- Mignone, A. & Del Zanna, L. 2021, J. Comput. Phys., 424, 109748.
- Minoshima, T. & Miyoshi, T. 2021, J. Comput. Phys., 446, 110639.
- Miyoshi, T. & Kusano, K. 2005, J. Comput. Phys., 208, 315.
- Orszag, S. A. & Tang, C.-M. 1979, J. Fluid Mech., 90, 129.
- Ryu, D. & Jones, T. W. 1995, ApJ, 442, 228.
- Toth, G. 2000, J. Comput. Phys., 161, 605.
- Quokka, `src/hydro/mhd_system.hpp`, `src/hydro/HLLD.hpp` and `src/hydro/LLF_mhd.hpp`.
- Hockney, R. W. & Eastwood, J. W. 1988, Computer Simulation Using Particles (Bristol: Hilger).
- James, R. A. 1977, J. Comput. Phys., 25, 71.
- Trottenberg, U., Oosterlee, C. W. & Schuller, A. 2001, Multigrid (Academic Press).
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
- AMReX, `Src/LinearSolvers/OpenBC/` and `Src/LinearSolvers/MLMG/`; Quokka, `src/simulation.hpp` (`calculateGpotAllLevels`) and `src/QuokkaSimulation.hpp` (`applyPoissonGravityAtLevel`).
- Quokka, `src/particles/` (`particle_deposition.hpp`, `PhysicsParticles.hpp`) and `src/simulation.hpp` (`kickParticlesAllLevels`, `calculateGpotAllLevels`); AMReX, `Src/Particle/AMReX_ParticleInterpolators.H`.
- Aubert, D. & Teyssier, R. 2008, MNRAS, 387, 295 (ATON).
- Cen, R. 1992, ApJS, 78, 341.
- JAFF, <https://github.com/jaff-chemistry/jaff>.
- Gnedin, N. Y. & Abel, T. 2001, New Astron., 6, 437.
- Hosokawa, T. & Inutsuka, S. 2006, ApJ, 646, 240.
- Iliev, I. T., et al. 2006, MNRAS, 371, 1057.
- Iliev, I. T., et al. 2009, MNRAS, 400, 1283.
- Katz, N., Weinberg, D. H. & Hernquist, L. 1996, ApJS, 105, 19.
- Krumholz, M. R., Stone, J. M. & Gardiner, T. A. 2007, ApJ, 671, 518.
- Levermore, C. D. 1984, J. Quant. Spectrosc. Radiat. Transfer, 31, 149.
- Plewa, T. & Müller, E. 1999, A&A, 342, 179.
- Shampine, L. F. & Reichelt, M. W. 1997, SIAM J. Sci. Comput., 18, 1.
- Shapiro, P. R., Iliev, I. T., Alvarez, M. A. & Scannapieco, E. 2006, ApJ, 648, 922.
- Spitzer, L. 1978, Physical Processes in the Interstellar Medium (New York: Wiley).
- Quokka, `src/problems/DTypeFront_JAFF/` and `src/networks/photoionization_H_caseB_config/`.
- Quokka, `docs/markdown/photoionization.md` and `src/networks/photoionization_H_caseB_handwritten/actual_rhs.H`.
