# Radiation test problems

The test problems of the radiation module, each with its setup, its reference solution and, for most, its results, then the properties the unit tests check. The equations and the method are in [Radiation transport](radiation.md). All the test problems are listed in [Test problems](verification.md).

Unless a row says otherwise, a problem uses the defaults of [`RadiationPhysics`](reference/radiation.qmd#RadiationPhysics) and [`Simulation`](reference/simulation.qmd#Simulation): the M1 closure, the HLL radiation flux with PPM reconstruction, the IMEX PD-ARS integrator for the radiation, and a radiation Courant number $C_\mathrm{rad} = 0.3$, so that $\Delta t_\mathrm{rad} = C_\mathrm{rad}/(\hat c\sum_d 1/\Delta x_d)$. An opacity given as one number $\kappa$ is the Planck, energy and flux mean alike. Problems marked "the gas is static" run with `hydro = false`: the gas energy exchanges energy with the radiation, but the gas does not move. Problems 1 to 3, 5 and 7 are in code units with $c = a_r = 1$; the rest give their units.

The figures and the numbers in the tables are made by `julia --project=. -t auto docs/make_figures.jl diffusion marshak shadow radshock`, about half a minute on 8 threads.

## 1. Free streaming

A beam enters a transparent medium. The front must move at exactly $\hat c$ and the flux stay causal, $|F| \le cE$: this is the limit where M1 differs from flux-limited diffusion.

| Setup | |
|:---|:---|
| Physics | radiation only, the gas is static; $\kappa = 0$; no $v/c$ terms; $c = 1$, $\hat c = c$ (the unit tests also run $\hat c = 0.5\,c$) |
| Domain | $[0, 1]$, 128 cells |
| Initial condition | $E = 10^{-10}$, $F = 0$ |
| Boundary conditions | at $x = 0$, a beam held in the ghost cells, $E = 1$, $F = 0.999\,cE$; outflow at $x = 1$ |
| Evolution | $t = 0$ to 0.5; $C_\mathrm{rad} = 0.3$ |
| Reference | the front at $x = \hat c t$, behind it $E = 1$ |
| Run | [`radiation_streaming`](reference/problems.qmd#radiation_streaming)`(n = 128)` |

With $f = |F|/(cE) \to 1$ the M1 Eddington factor is 1 and the moment equations become $\partial_t E + \hat c\,\partial_x E = 0$ for the beam: the radiation is carried at $\hat c$ without spreading. The front is taken as the last cell with $E > 1/2$; the [`default_metrics`](reference/output.qmd#default_metrics) method returns its relative error.

## 2. Static diffusion

A Gaussian pulse of radiation diffusing through a purely scattering medium. Cells several mean free paths thick must still give the diffusion solution: this is the asymptotic-preserving property of the scheme.

| Setup | |
|:---|:---|
| Physics | radiation only, the gas is static; no $v/c$ terms; $c = \hat c = 1$; pure scattering, $\kappa_F = 300$, $\kappa_P = \kappa_E = 0$, $\rho = 1$ |
| Domain | $[0, 1]$, 32, 64 and 128 cells, periodic; $\rho\kappa_F\Delta x$ = 9.4, 4.7 and 2.3 |
| Initial condition | $E = \exp[-(x - 0.5)^2/(2\sigma_0^2)]$ with $\sigma_0 = 0.05$, $F = 0$ |
| Evolution | $t = 0$ to 1; $C_\mathrm{rad} = 0.3$ |
| Reference | a Gaussian with $\sigma^2 = \sigma_0^2 + 2Dt$, $D = c/(3\rho\kappa_F)$, [`diffusion_exact`](reference/problems.qmd#diffusion_exact) |
| Run | [`radiation_diffusion`](reference/problems.qmd#radiation_diffusion)`(n = 128)` |

When the flux relaxes much faster than $E$ changes, the flux equation $\partial_t F + \hat c c\,\partial_x(E/3) = -\hat c\rho\kappa_F F$ gives Fick's law, $F = -(c/3\rho\kappa_F)\,\partial_x E$, and the energy equation becomes $\partial_t E = (\hat c/c)\,D\,\partial_x^2 E$ with $D = c/(3\rho\kappa_F)$. At $\hat c = c$ a Gaussian stays Gaussian, with

$$E(x, t) = \frac{\sigma_0}{\sigma(t)}\exp\!\left[-\frac{(x - 0.5)^2}{2\sigma^2(t)}\right], \qquad \sigma^2(t) = \sigma_0^2 + 2Dt.$$

Here $D = 1/900$, so at $t = 1$ the width has grown from 0.050 to 0.069. The relaxation time of the flux, $1/(\hat c\rho\kappa_F) = 1/300$, is short against the run, so the diffusion limit holds.

![The radiation energy at t = 1 against the analytic Gaussian, at three resolutions.](figures/diffusion.png)

| $n$ | relative $L_1$ error of $E$ |
|---:|---:|
| 32 | $5.9\times10^{-2}$ |
| 64 | $6.1\times10^{-3}$ |
| 128 | $1.3\times10^{-3}$ |

## 3. Stiff matter-radiation coupling

Gas and radiation in a uniform box, far from equilibrium, with a coupling time much shorter than the step. The implicit solve must land on equilibrium and conserve energy to round-off.

| Setup | |
|:---|:---|
| Physics | radiation and the gas energy, the gas is static; no $v/c$ terms; $c = \hat c = a_r = 1$, $\kappa = 10^3$ (the unit tests also use $10^6$ and $10^9$); ideal gas, $\gamma = 5/3$, $c_v = 1$ |
| Domain | $[0, 1]$, 4 cells, periodic; the state is uniform, so every cell solves the same problem |
| Initial condition | $\rho = 1$, $T = 1$, $E = a_r T_\mathrm{rad}^4$ with $T_\mathrm{rad} = 0.1$, $F = 0$ |
| Evolution | $t = 0$ to 0.01, one step ($\Delta t_\mathrm{rad} = 0.075$ is longer than the run) |
| Reference | radiative equilibrium, $T = T_\mathrm{rad} = T_\mathrm{eq}$ |
| Run | [`matter_coupling`](reference/problems.qmd#matter_coupling)`(kappa = 1e3)` |

With no transport, the gas and radiation exchange energy at the rate $c\rho\kappa(a_rT^4 - E)$ and conserve $\rho c_vT + E$. Equilibrium is therefore the root of

$$\rho c_v T_\mathrm{eq} + a_r T_\mathrm{eq}^4 = \rho c_v T_0 + a_r T_\mathrm{rad,0}^4 = 1.0001, \qquad T_\mathrm{eq} = 0.72453.$$

Near equilibrium the departure decays at the rate $c\rho\kappa\,(1 + 4a_rT^3/\rho c_v) \approx 2.5\times10^3$ at $\kappa = 10^3$, so the step is 25 relaxation times; at $\kappa = 10^9$ it is $2.5\times10^7$.

## 4. Gas, dust and radiation

A uniform medium in which the gas cools only through dust: the gas heats the dust by collisions and the dust radiates. It is Quokka's `RadDust` test (grey) and `RadDustMG` (four groups), and checks the dust model of [Dust](radiation.md#dust) against an error-controlled solution of the same equations.

| Setup | |
|:---|:---|
| Physics | radiation and the gas energy, the gas is static; no $v/c$ terms; [`BateKetoDust`](reference/coupling.qmd#BateKetoDust) with coefficient $K = 10^6$; $c = 10^8$, $\hat c = 0.1\,c$, $a_r = k_B = 1$; $\rho\kappa = 10^4$; ideal gas, $\gamma = 5/3$, $c_v = 1.5$; grey, or four groups with edges $(10^{-3}, 0.1, 1, 10, 10^3)$ |
| Domain | $[0, 1]$, 8 cells, periodic; uniform |
| Initial condition | $\rho = 1$, $T = 1$, $E = 10^{-20}$ (the radiation floor), $F = 0$ |
| Evolution | $t = 0$ to $3\times10^{-5}$; $C_\mathrm{rad} = 0.8$, so $\Delta t = 10^{-8}$ and 3000 steps |
| Reference | the model's ODE integrated with Rodas5P at a relative tolerance of $10^{-10}$, [`rad_dust_reference`](reference/problems.qmd#rad_dust_reference) |
| Run | [`rad_dust`](reference/problems.qmd#rad_dust)`()`, or `rad_dust(groups = RadiationGroups([1e-3, 0.1, 1.0, 10.0, 1e3]))` |

The dust holds no energy, so its temperature $T_d$ is set at every instant by the balance of collisional heating and net emission, and the gas and the radiation groups evolve as

$$\frac{\mathrm{d}E_\mathrm{gas}}{\mathrm{d}t} = -K\sqrt{T}\,(T - T_d), \qquad \frac{\mathrm{d}E_g}{\mathrm{d}t} = \hat c\rho\kappa\left[a_rT_d^4 f_g(T_d) - E_g\right],$$

$$c\rho\kappa\left(a_rT_d^4 - \sum_g E_g\right) = K\sqrt{T}\,(T - T_d),$$

with $T = E_\mathrm{gas}/(\rho c_v)$, $f_g$ the Planck fraction of group $g$, and $K$ the collision coefficient times $n^2$ with $n = \rho = 1$. The reference solves the last equation for $T_d$ inside the right-hand side (it is monotone in $T_d$, so it has one root) and integrates the first two. Quokka's test replaces the emission $a_rT_d^4$ by $a_rT_d$ to make its reference a linear ODE; this problem keeps $a_rT_d^4$ and integrates the nonlinear ODE instead. With a constant opacity the total radiation energy does not depend on the grouping, which is what the four-group form checks.

## 5. Marshak wave

A cold, optically thick slab heated from one side by a wall in radiative equilibrium. The radiation runs ahead of the gas, so $T_\mathrm{rad}$ and $T_\mathrm{gas}$ separate at the front and merge behind it.

| Setup | |
|:---|:---|
| Physics | radiation and the gas energy, the gas is static; no $v/c$ terms; $c = \hat c = a_r = 1$, $\kappa = 300$; ideal gas, $\gamma = 5/3$, $c_v = 1$ |
| Domain | $[0, 1]$, 256 cells |
| Initial condition | $\rho = 1$, $T = 10^{-4}$, $E = a_r T^4$, $F = 0$ |
| Boundary conditions | at $x = 0$, a wall with $E = a_r T_\mathrm{wall}^4$, $T_\mathrm{wall} = 1$, $F = 0$ in the ghost cells; outflow at $x = 1$ |
| Evolution | $t = 0$ to 1; $C_\mathrm{rad} = 0.3$ |
| Reference | none |
| Run | [`marshak_wave`](reference/problems.qmd#marshak_wave)`(n = 256)` |

The HLL flux at the wall supplies the inward flux set by the jump in $E$. The benchmark of Su & Olson (1996) solves the non-equilibrium Marshak wave exactly only for a heat capacity proportional to $T^3$, which makes the equations linear in $T^4$; with a constant $c_v$ there is no closed form. Behind the front the coupling time $1/(c\rho\kappa)$ is short, $T_\mathrm{gas} = T_\mathrm{rad}$, and the energy equation is the nonlinear diffusion equation

$$\left(\rho c_v + 4a_rT^3\right)\partial_t T = \partial_x\!\left(\frac{4a_r c\,T^3}{3\rho\kappa}\,\partial_x T\right).$$

With a constant wall temperature and a uniform initial state its solution depends on $x/\sqrt{t}$ only, so the heated layer deepens as $\sqrt{t}$.

![$T_\mathrm{rad}$ (solid) and $T_\mathrm{gas}$ (dashed) at t = 0.1, 0.3 and 1.](figures/marshak.png)

## 6. Multigroup Marshak wave

The Marshak wave of Vaytet et al. (2011), in the form of Quokka's `RadMarshakVaytet` (He, Wibking & Krumholz 2024b), with an opacity that falls as $\nu^{-2}$. The groups span six decades of opacity, so the high-frequency groups stream ahead of the wave while the low-frequency ones are trapped in it, and a grey run, with one opacity, cannot reproduce the front.

| Setup | |
|:---|:---|
| Physics | radiation and the gas energy, the gas is static; no $v/c$ terms; CGS, $\hat c = c$; 4 groups with edges $6\times10^{10}$, $6\times10^{11}$, $6\times10^{12}$, $6\times10^{13}$, $6\times10^{14}$ Hz (logarithmic; the number of groups is the convergence parameter); in each group $\kappa_g = 2000\,(\nu_g/4\times10^{13}\,\mathrm{Hz})^{-2}\ \mathrm{cm^2\,g^{-1}}$ at the geometric centre $\nu_g$ of its edges; ideal gas, $\gamma = 5/3$, $c_v = 1\ \mathrm{erg\,g^{-1}\,K^{-1}}$; coupling solver [`QuokkaCoupling`](reference/coupling.qmd#QuokkaCoupling) |
| Domain | $[0, 20]$ cm, 64 cells |
| Initial condition | $\rho = 10^{-3}\ \mathrm{g\,cm^{-3}}$, $T = 300$ K, $E_g$ a Planck spectrum at 300 K, $F = 0$ |
| Boundary conditions | at $x = 0$, a wall with $E_g = a_rT_L^4 f_g(T_L)$, $T_L = 1000$ K, $F_g = 0$; outflow at $x = 20$ cm |
| Evolution | $t = 0$ to $1.36\times10^{-7}$ s; $C_\mathrm{rad} = 0.8$ |
| Reference | none; the metrics are the position of the $T_\mathrm{gas} = 650$ K contour and the radiation temperature of the cell at the wall |
| Run | [`marshak_vaytet`](reference/problems.qmd#marshak_vaytet)`(n = 64, ngroups = 4)` |

The mean free path is $10^{-5}$ cm in the lowest group and 11 cm in the highest. The thermal front stays well inside the slab, but the highest group, whose mean free path is comparable to the slab, streams across it and warms the far end, which is why the far boundary is outflow and not a cold wall. The front position ($T_\mathrm{gas}$ half way between 300 and 1000 K, interpolated between cells) is what moves as the number of groups grows. The near-wall radiation temperature must sit just below $T_L$, or the wall is not driving the wave.

## 7. Shadow

The shadow test of Hayes & Norman (2003): a beam strikes an opaque clump. The M1 closure keeps the direction of the radiation, so the clump casts a sharp shadow, which a diffusion scheme would fill in.

| Setup | |
|:---|:---|
| Physics | radiation and the gas energy, the gas is static; no $v/c$ terms; $c = \hat c = a_r = 1$, $\kappa = 1$; ideal gas, $\gamma = 5/3$, $c_v = 10^{10}$, so the clump absorbs without heating or re-emitting |
| Domain | $[0, 1]\times[-0.2, 0.2]$, $280\times112$ cells (square cells) |
| Initial condition | $E = 10^{-10}$, $F = 0$, $p = 1$; $\rho = 10^3$ inside the ellipse $[(x - 0.25)/0.10]^2 + (y/0.06)^2 < 1$ and $\rho = 10^{-2}$ outside |
| Boundary conditions | at $x = 0$, a beam $E = 1$, $F_x = 0.999\,cE$; outflow elsewhere |
| Evolution | $t = 0$ to 1.5; $C_\mathrm{rad} = 0.3$ |
| Reference | none |
| Run | [`radiation_shadow`](reference/problems.qmd#radiation_shadow)`()` |

The clump is 200 mean free paths thick along the beam and the background $10^{-2}$ across the box, so the beam reaches the clump unattenuated and the clump stops it. With the beam's $f = 0.999$ the radiation crosses the box at $\hat c$, 1.5 times by the end.

![$\log_{10} E$ at t = 1.5, and $E$ along the axis behind the clump and in the unobstructed beam.](figures/shadow.png)

| $x$ | $E$ behind the clump / $E$ in the beam |
|---:|---:|
| 0.5 | $4.6\times10^{-13}$ |
| 0.75 | $1.1\times10^{-10}$ |
| 1.0 | $1.4\times10^{-2}$ |

The shadow is dark over ten decades behind the clump. Far downstream it fills in: M1 holds one flux vector per cell, so it cannot represent the two beams that cross there.

## 8. Mach 3 radiative shock

An optically thick, strongly coupled shock (Lowrie & Edwards 2008), in the form of Quokka's `RadhydroShock`. The radiation preheats the gas ahead of the shock, and just behind it the gas temperature overshoots its downstream value, the Zel'dovich spike ($4.26$ against $3.66$). The spike appears only if the $v/c$ terms of the coupling, the implicit solve and the shock capturing are all right.

| Setup | |
|:---|:---|
| Physics | radiation hydrodynamics, HLLC, PPM, SSP-RK2; ideal gas, $\gamma = 5/3$, $c_v = 0.9$ (so that the upstream sound speed is 1); Eddington closure ($\chi = 1/3$), as the reference solution assumes; $v/c$ terms kept; $c = \sqrt{3\times10^6} = 1732$, $\hat c = 10(v_0 + c_{s0}) = 40$ ($\hat c/c = 0.023$), $a_r = 10^{-4}$; absorption coefficient $\rho\kappa = 10^6/c = 577.35$ per unit length, independent of $\rho$ and $T$ |
| Domain | $[0, 0.015784]$, 9.11 mean free paths, 256 cells |
| Initial condition | upstream, $x < 0.013$: $\rho_0 = 1$, $T_0 = 1$, $v_0 = 3$; downstream: $\rho_1 = 3.0021677$, $T_1 = 3.6619127$, $v_1 = v_0\rho_0/\rho_1$; in both $E = a_rT^4$, $F = 0$ |
| Boundary conditions | the upstream state at $x = 0$ and the downstream state at the right, held in the ghost cells, gas and radiation |
| Evolution | three flow-crossing times, $t = 0$ to $3L/v_0 = 0.015784$; Courant numbers 0.4 for the gas and the radiation |
| Reference | the semi-analytic solution of Lowrie & Edwards (2008), [`radhydro_shock_exact`](reference/problems.qmd#radhydro_shock_exact) |
| Run | [`radhydro_shock`](reference/problems.qmd#radhydro_shock)`(n = 256)` |

In the reference solution, the two end states are in radiative equilibrium, $T = T_\mathrm{rad}$, and joined by the Rankine-Hugoniot conditions with the radiation pressure $a_rT^4/3$ and energy included; the downstream state above is their solution at Mach 3. In the frame of the shock the flow is steady, so the fluxes of mass, momentum and total energy are the same at every $x$. Momentum conservation gives $T_\mathrm{rad}$ from $\rho$ and $T$. Energy conservation, with the radiation flux the diffusion flux $-(c/3\rho\kappa)\,\mathrm{d}E/\mathrm{d}x$ of the Eddington approximation, gives $\mathrm{d}T_\mathrm{rad}/\mathrm{d}x$. The radiation energy equation, with the exchange $c\rho\kappa a_r(T_\mathrm{rad}^4 - T^4)$, closes the system. Lowrie & Edwards write it as two ODEs for $x$ and $T$ as functions of the Mach number, integrate them from a point just off each end state toward the adiabatic sonic point $M = 1$, and join the two branches where all three fluxes and $T_\mathrm{rad}$ agree. At Mach 3 the join is an embedded hydrodynamic shock: $T_\mathrm{rad}$ is continuous across it, $T$ jumps above its downstream value, and the gas then cools to it by radiating, which is the spike. The table shipped with the code is Quokka's, made by this procedure. The shock is started a little left of where it settles, because it drifts during the run, and the profile is compared after interpolation onto the table's abscissae.

![The gas and radiation temperatures against the semi-analytic solution, and the Zel'dovich spike.](figures/radshock.png)

| $n$ | relative $L_1$ error of $T_\mathrm{rad}$ | peak $T_\mathrm{gas}$ (exact 4.26) | floor repairs |
|---:|---:|---:|---:|
| 256 | 0.19% | 4.21 | 0 |

The test requires an error below 0.3% at 256 cells, a margin of 1.6 over the measured 0.19%, and a smaller error than at 128 cells.

## 9. Mach 5 radiative shock

The supercritical shock of Lowrie & Edwards (2008) at Mach 5, in the form of Quokka's `RadhydroShockSuper`. The radiative precursor heats the upstream gas to nearly the downstream temperature, and the strong exchange in the precursor makes it the problem most sensitive to the reduced speed of light.

| Setup | |
|:---|:---|
| Physics | as the Mach 3 shock, with $\hat c = 0.025\,c = 43.3$ |
| Domain | $[-0.04, 0.01]$, 28.9 mean free paths, 128 cells |
| Initial condition | upstream, $x < 0$: $\rho_0 = 1$, $T_0 = 1$, $v_0 = 5$; downstream: $\rho_1 = 3.597910653$, $T_1 = 8.557199218$, $v_1 = v_0\rho_0/\rho_1$; in both $E = a_rT^4$, $F = 0$ |
| Boundary conditions | as the Mach 3 shock |
| Evolution | three flow-crossing times, $t = 0$ to $3L/v_0 = 0.03$; Courant numbers 0.4 |
| Reference | the same problem at $\hat c = c$ on the same grid, `chat_over_c = 1` |
| Run | [`radhydro_shock_super`](reference/problems.qmd#radhydro_shock_super)`(n = 128)` |

The reduced speed of light leaves steady states unchanged but makes every radiative time scale longer by $c/\hat c$ ([The reduced speed of light](radiation.md#the-reduced-speed-of-light)). The strong exchange in the precursor amplifies the resulting error of the standard RSLA, a modelling error that does not decrease with resolution. The problem is the one that measures a `chat_limiter` such as [`StabilityBound`](reference/rsla.qmd#StabilityBound): its relative $L_1$ error in $T_\mathrm{gas}$ against the $\hat c = c$ run is 0.17%, against 3.39% for the standard RSLA at the same cost (He, Krumholz & Wibking 2026, Sec. 5; `examples/irsla_paper.jl shock_super` makes both numbers).

## 10. Advected pulse in the dynamic diffusion limit

A radiation pulse in pressure balance, carried by a uniform flow through an optically thick medium (He, Wibking & Krumholz 2024a), in the form of Quokka's `RadhydroPulseDyn`. The optical depth times $v/c$ is about ten, so the radiation is carried with the gas instead of diffusing through it: the regime of dynamic diffusion.

| Setup | |
|:---|:---|
| Physics | radiation hydrodynamics, HLLC, PPM, SSP-RK2, M1 closure, $v/c$ terms kept; CGS, $\hat c = c$; $\kappa = 500\ \mathrm{cm^2\,g^{-1}}$; ideal gas, $\gamma = 5/3$, $\mu = 2.33\,m_u$ |
| Domain | $[-512, 512]$ cm, 128 cells, periodic |
| Initial condition | $T(x) = T_0 + (T_1 - T_0)\exp[-x^2/(2w^2)]$ with $T_0 = 10^7$ K, $T_1 = 2\times10^7$ K, $w = 24$ cm; $\rho(x) = \rho_0T_0/T + (a_r\mu/3k_B)(T_0^4/T - T^3)$ with $\rho_0 = 1.2\ \mathrm{g\,cm^{-3}}$, so that $\rho k_BT/\mu + a_rT^4/3$ is uniform; $v = v_0 = 3\times10^7\ \mathrm{cm\,s^{-1}}$; $E = a_rT^4$, $F = 0$ |
| Boundary conditions | periodic |
| Evolution | $t = 0$ to $4.8\times10^{-6}$ s, which carries the pulse 144 cm; Courant numbers 0.8 for the gas and 0.4 for the radiation |
| Reference | the same problem at $\hat c = c$, the default |
| Run | [`radhydro_pulse_dyn`](reference/problems.qmd#radhydro_pulse_dyn)`(n = 128)` |

The density falls from 1.2 outside the pulse to 0.086 at its centre. Radiation holds about a third of the heat capacity, and a cell is hundreds to thousands of mean free paths thick. Without diffusion the solution would be the initial profile moved by $v_0t$; the reference is the $\hat c = c$ run on the same grid, so that a comparison isolates the error of the reduced speed of light. With $\hat c < c$ the transport of radiation energy, its advection with the gas included, runs at $\hat c/c$ of its true rate, so the radiation energy is advected too slowly: Wibking & Krumholz (2022) show that the RSLA makes order-unity errors here for any useful reduction. It is the radiation-dominated test of the adaptive reduced speed of light, and of its optional energy-exchange step, `StabilityBound(energy_step = true)`.

## 11. What the unit tests check

The unit tests check:

- radiation free streaming with the front arriving at $\hat{c}t$ to 2% and $|\mathbf{F}| \le cE$ everywhere, and static diffusion with relative $L_1$ errors of 0.6%, 0.13%, and 0.06% at 64, 128, and 256 cells against the analytic Gaussian regardless of cell optical depth.
- stiff matter-radiation coupling: a single step $10^{5}$ times longer than the coupling time lands on radiative equilibrium while conserving $E_\mathrm{int} + (c/\hat{c})E_r$ to $10^{-13}$, and radiation momentum transfer matches $\Delta p = (\rho\kappa/c)F_0(1-e^{-\hat{c}\rho\kappa t})/(\hat{c}\rho\kappa)$ to 1% with second-order convergence.
- the Mach 3 radiative shock to a relative $L_1$ error in $T_\mathrm{rad}$ below $0.3\%$ (measured $0.19\%$) at 256 cells against the semi-analytic solution, with the Zel'dovich spike above $4.15$ (measured $4.21$, exact $4.26$) and zero positivity floor repairs.
- multigroup consistency: at $N_g = 1$ the multigroup source step matches the grey $2\times2$ driver to round-off across $\kappa \in [0, 10^9]$, an optically thick multigroup cell relaxes onto $a_rT^4f_g(T)$ in every group, and at intermediate optical depths the two single-step coupling solvers converge toward the error-controlled ODE reference at second order in $\Delta t$.
- the dust problem, grey and with four groups, against [`rad_dust_reference`](reference/problems.qmd#rad_dust_reference) over its whole history to a relative error below $10^{-3}$, with no failed solve. The error is the first-order error of the step, which halves with $\Delta t$, and the bound is a margin of about five over it (the measured values are in `test/test_dust.jl`).
- dust in a moving gas under a radiation force: without collisions the gas is accelerated and keeps its temperature, to $10^{-8}$ once the outer iteration has converged and to $2\times10^{-6}$ with the default five iterations over hot and cold gas, thin and thick cells and four opacity laws up to $\kappa \propto T^4$, with no failed solve, a thick cell in fast motion drags its radiation along at any step where $\kappa \propto T^4$, and with strong collisions the answer converges to the dust-free one at first order in $\Delta t$.

## References

- Hayes, J. C. & Norman, M. L. 2003, ApJS, 147, 197.
- He, C.-C., Wibking, B. D. & Krumholz, M. R. 2024a, MNRAS, 531, 1228.
- He, C.-C., Wibking, B. D. & Krumholz, M. R. 2024b, MNRAS, 535, 3059.
- Lowrie, R. B. & Edwards, J. D. 2008, Shock Waves, 18, 129.
- Su, B. & Olson, G. L. 1996, J. Quant. Spectrosc. Radiat. Transfer, 56, 337.
- Vaytet, N. M. H., Audit, E., Dubroca, B. & Delahaye, F. 2011, J. Quant. Spectrosc. Radiat. Transfer, 112, 1323.
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
