# Radiation test problems

The test problems of the radiation module, each with its setup, its reference solution and its results, then the properties the unit tests check. The equations and the method are in [Radiation transport](radiation.md). All the test problems are listed in [Test problems](verification.md).

The figures and the numbers in the tables are made by `julia --project=. -t auto docs/make_figures.jl diffusion marshak shadow radshock`, about half a minute on 8 threads.

## 1. Static diffusion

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

## 2. Marshak wave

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

## 3. Shadow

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

## 4. Mach 3 radiative shock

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

## 5. What the unit tests check

The unit tests check properties rather than tuned numbers:

- radiation free streaming with the front arriving at $\hat{c}t$ to 2% and $|\mathbf{F}| \le cE$ everywhere, and static diffusion with relative $L_1$ errors of 0.6%, 0.13%, and 0.06% at 64, 128, and 256 cells against the analytic Gaussian regardless of cell optical depth.
- stiff matter-radiation coupling: a single step $10^{5}$ times longer than the coupling time lands on radiative equilibrium while conserving $E_\mathrm{int} + (c/\hat{c})E_r$ to $10^{-13}$, and radiation momentum transfer matches $\Delta p = (\rho\kappa/c)F_0(1-e^{-\hat{c}\rho\kappa t})/(\hat{c}\rho\kappa)$ to 1% with second-order convergence.
- the Mach 3 radiative shock to $0.19\%$ relative $L_1$ error in $T_\mathrm{rad}$ at 256 cells against the semi-analytic solution, with the Zel'dovich spike at $4.21$ (exact $4.26$) and zero positivity floor repairs.
- multigroup consistency: at $N_g = 1$ the multigroup source step matches the grey $2\times2$ driver to round-off across $\kappa \in [0, 10^9]$, an optically thick multigroup cell relaxes onto $a_rT^4f_g(T)$ in every group, and at intermediate optical depths the two single-step coupling solvers converge toward the error-controlled ODE reference at second order in $\Delta t$.

## References

- Lowrie, R. B. & Edwards, J. D. 2008, Shock Waves, 18, 129.
