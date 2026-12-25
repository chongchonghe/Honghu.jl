# Photochemistry test problems

The test problems of the photochemistry module, each with its setup, its reference solution and its results, then the properties the unit tests check. The equations and the method are in [Photochemistry](photochemistry.md). All the test problems are listed in [Test problems](verification.md).

The first three tests are from Iliev et al. (2006, 2009): an ionizing source switched on in uniform neutral hydrogen, static in Tests 1 and 2. The figures and the numbers in their tables are made by `julia --project=. -t auto docs/make_figures.jl stromgren`, which takes about 12 minutes on 8 threads, and those of the D-type front by `docs/make_figures.jl dtype_front` (about 3 minutes).

All four problems are in CGS units and share these choices. The radiation is one photon band with no thermal opacity, $\beta$-order 0 (no $v/c$ terms) and a constant $\hat c$, with the defaults of [`RadiationPhysics`](reference/radiation.qmd#RadiationPhysics): the M1 closure, the HLL flux with PPM reconstruction, the IMEX PD-ARS integrator and a radiation Courant number of 0.3. Where the hydrodynamics is on, it uses the defaults of [`Simulation`](reference/simulation.qmd#Simulation): HLLC, PPM, SSP-RK2 and a Courant number of 0.9. The gas is hydrogen, an ideal gas with $\gamma = 5/3$, and the initial radiation energy is zero. The box is the octant $[0, L]^3$ with the source in the corner at the origin, and receives $\dot N/8$; `centered = true` puts the source at the centre of $[-L, L]^3$ and emits the whole $\dot N$, for measuring the shape of the region (outflow on every face in the Iliev tests, reflecting in the D-type front).

The source is a photon emission rate per volume, $\dot n(\mathbf x) = A\,w(\mathbf x)$, spread over the cells near the origin by a kernel $w$, with $A$ normalised over the cell centres of the grid so that the cells receive exactly $\dot N/8$ photons per second, wherever the kernel's edge falls. The kernel is a keyword of the problem, `kernel`:

- [`gaussian_kernel`](reference/problems.qmd#gaussian_kernel)`(width = 1.5, cut = 2.5)`, the default of [`stromgren_iliev`](reference/problems.qmd#stromgren_iliev) and the kernel of Quokka's Stromgren test: $w = \exp(-r^2/2s^2)$ with $s = 1.5\,\Delta x$, and $w = 0$ beyond $2.5\,s$;
- [`wendland_kernel`](reference/problems.qmd#wendland_kernel)`(support = 2)`, the default of [`dtype_front`](reference/problems.qmd#dtype_front) and the kernel Quokka deposits particle radiation with: the Wendland C2 kernel $w = (1 - q)^4(4q + 1)$ for $q = r/(2\Delta x) < 1$, and 0 beyond. It goes to zero with its first two derivatives, so it has no sharp edge.

The radius of the ionized region is measured by [`ionized_radius`](reference/problems.qmd#ionized_radius) as a volume-weighted radius, $r_I = (3V/4\pi)^{1/3}$ with $V = 8\sum_{\rm cells}\max(x - x_0, 0)/(1 - x_0)\,\Delta V$ the ionized volume of the whole sphere, $x = n_{\rm H^+}/n_{\rm H}$ and $x_0$ the background ionization ($1.2\times10^{-3}$ in Test 1, 0 otherwise). A sharp and a smeared front of the same ionized volume give the same radius.

## 1. Iliev Test 1: isothermal H II region

The front radius has an analytic solution ([section 1.8 of Photochemistry](photochemistry.md#a-reference-solution-the-h-ii-region)), so this test measures the accuracy of the transport, the chemistry and the reduced speed of light together.

| Setup | |
|:---|:---|
| Physics | radiation transport (M1, one ionizing band); photochemistry ([`HydrogenIliev1`](reference/chemistry.qmd#HydrogenIliev1)), isothermal at $10^4$ K, $\alpha_B = 2.59\times10^{-13}$ cm$^3$ s$^{-1}$, no collisional ionization; hydrodynamics off |
| Domain | the octant $[0, 6.6\ {\rm kpc}]^3$ with the source at the origin, $32^3$ cells ($\Delta x = 206$ pc) |
| Initial condition | $n_{\rm H} = 10^{-3}$ cm$^{-3}$, $T = 10^4$ K, $x = 1.2\times10^{-3}$, $N_\gamma = 0$, $\mathbf F_\gamma = 0$ |
| Boundary conditions | reflecting on the three faces through the source, outflow on the other three |
| Source | $\dot N = 5\times10^{48}$ s$^{-1}$ ($\dot N/8$ into the octant), monochromatic at 13.6 eV with $\sigma = 6.3\times10^{-18}$ cm$^2$, spread by the Gaussian kernel of width $1.5\,\Delta x$, cut at $2.5$ widths |
| Evolution | $t = 0$ to 500 Myr; $\hat c = 10^{-3}c$; radiation Courant number 0.3; `RosenbrockChem` (Rosenbrock23), relative tolerance $10^{-2}$, absolute $10^{-8}$ |
| Reference | $r_I(t)$ for $\hat c = c$, [`stromgren_radius_analytic`](reference/problems.qmd#stromgren_radius_analytic), and the finite-$\hat c$ front of Shapiro et al. (2006), [`stromgren_radius_finite_c`](reference/problems.qmd#stromgren_radius_finite_c) |
| Run | [`stromgren_iliev`](reference/problems.qmd#stromgren_iliev)`(test = 1, n = 32, chat_factor = 1e-3)` |

In the on-the-spot approximation, every recombination to the ground state emits a photon that is absorbed nearby, so only recombinations to excited levels, at the case B rate $\alpha_B n_{\rm H}^2$ per volume, consume photons. For a sharp front of radius $R$, with the gas fully ionized inside, photon conservation reads

$$\dot N = \frac{4\pi}{3}R^3\alpha_B n_{\rm H}^2 + 4\pi R^2 n_{\rm H}\frac{dR}{dt} + \frac{\dot N}{\hat c}\frac{dR}{dt}.$$

The photons go to recombinations inside $R$, to ionizing the atoms at the front, and to filling the region with the photons in flight, about $\dot N R/\hat c$ of them. At $\hat c = c$ the last term is negligible, and the equation integrates to

$$r_I = r_S\left(1 - e^{-t/t_{\rm rec}}\right)^{1/3}, \qquad r_S = \left(\frac{3\dot N}{4\pi\alpha_B n_{\rm H}^2}\right)^{1/3} = 5.39\ {\rm kpc}, \qquad t_{\rm rec} = \frac{1}{\alpha_B n_{\rm H}} = 122.3\ {\rm Myr}.$$

At finite $\hat c$ the full equation is the front equation of Shapiro et al. (2006), integrated numerically from $R = 0$. It is approximate, since it ignores the photons in flight that recombinations inside $R$ use up. At $\hat c = 10^{-3}c$ the last term exceeds the second while $R < (\dot N/4\pi n_{\rm H}\hat c)^{1/2} = 1.18$ kpc, and the finite-$\hat c$ front lags the one at $\hat c = c$ by 24% at 10 Myr and by 4% at 100 Myr. The derivation is in [section 1.8 of Photochemistry](photochemistry.md#a-reference-solution-the-h-ii-region).

![Iliev Test 1: the ionized radius against the two references (left), and the spherically averaged neutral fraction (right).](figures/stromgren_test1.png)

| $t$ (Myr) | $r_I$ (kpc) | finite $\hat c$ (kpc) | error | $\hat c = c$ (kpc) | error |
|---:|---:|---:|---:|---:|---:|
| 10 | 1.769 | 1.749 | +1.2% | 2.309 | −23.4% |
| 30 | 2.903 | 2.880 | +0.8% | 3.243 | −10.5% |
| 100 | 4.318 | 4.266 | +1.2% | 4.441 | −2.8% |
| 200 | 5.011 | 4.934 | +1.6% | 5.017 | −0.1% |
| 500 | 5.489 | 5.352 | +2.6% | 5.363 | +2.3% |

The front follows the finite-$\hat c$ solution to within 2.6% at all times. Early on it lags the $\hat c = c$ curve, because many of the photons are still in flight at $\hat c$, and it catches up as the front slows. The excess of about 2.5% at late times does not depend on $\hat c$. The run had no failed chemistry solves.

## 2. Iliev Test 2: H II region with heating and cooling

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

## 3. Iliev Test 5: expansion of an H II region

As Test 2, but with hydrodynamics on: the hot ionized gas expands, and the front turns from R-type to D-type, behind a dense shell of swept-up neutral gas. There is no analytic solution; the approximate solutions of Spitzer (1978) and Hosokawa & Inutsuka (2006) bracket the late expansion.

| Setup | |
|:---|:---|
| Physics | hydrodynamics ($\gamma = 5/3$), radiation transport (M1, one ionizing band) and photochemistry ([`HydrogenIliev2`](reference/chemistry.qmd#HydrogenIliev2)), as Test 2 |
| Domain | the octant $[0, 15\ {\rm kpc}]^3$ with the source at the origin, $32^3$ cells ($\Delta x = 469$ pc) |
| Initial condition | as Test 2: $n_{\rm H} = 10^{-3}$ cm$^{-3}$, $T = 100$ K, $x = 0$, at rest |
| Boundary conditions | reflecting on the three faces through the source, outflow on the other three |
| Source | as Test 2 |
| Evolution | $t = 0$ to 500 Myr; $\hat c = 3\times10^{-4}c$; Courant numbers 0.9 for the gas and 0.3 for the radiation; `RosenbrockChem` |
| Reference | none; Spitzer (1978), $r_S(1 + 7c_{\rm II}t/4r_S)^{4/7}$, and Hosokawa & Inutsuka (2006), with $c_{\rm II} \to \sqrt{4/3}\,c_{\rm II}$, both from $r_S = 5.39$ kpc at $t = 0$ with $c_{\rm II} = (2k_BT/m_{\rm H})^{1/2} = 12.85$ km s$^{-1}$ at $T = 10^4$ K, for scale |
| Run | [`stromgren_iliev`](reference/problems.qmd#stromgren_iliev)`(test = 5, n = 32, chat_factor = 3e-4)` |

Once the front has reached $r_S$, the ionized gas, at about $10^4$ K, has about 200 times the pressure of the neutral gas around it, and expands. Spitzer's approximation keeps two things. The ionized gas stays in ionization equilibrium at a uniform density $n_{\rm II}$, so $\tfrac{4\pi}{3}R^3\alpha_B n_{\rm II}^2 = \dot N$, which gives $n_{\rm II} = n_{\rm H}(r_S/R)^{3/2}$. And its pressure drives the shell into the neutral gas, $n_{\rm H}m_{\rm H}\dot R^2 = n_{\rm II}m_{\rm H}c_{\rm II}^2$, with $c_{\rm II}$ the isothermal sound speed of the ionized gas. Together they give $\dot R = c_{\rm II}(r_S/R)^{3/4}$, and

$$R(t) = r_S\left(1 + \frac{7c_{\rm II}t}{4r_S}\right)^{4/7}.$$

Hosokawa & Inutsuka (2006) keep the inertia of the swept-up shell in the equation of motion, which at late times raises the effective driving speed by $\sqrt{4/3}$. Both start the expansion at $r_S$ at $t = 0$ and so leave out the R-type phase, which here is not short: the recombination time is 122 Myr of the 500. They bracket the late expansion, and are not a reference to converge to.

![Iliev Test 5: the ionized radius against two approximate D-type solutions (left), and the spherically averaged density (middle) and temperature (right).](figures/stromgren_test5.png)

| $t$ (Myr) | 10 | 30 | 100 | 200 | 300 | 400 | 500 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| $r_I$ (kpc) | 1.637 | 2.275 | 4.160 | 5.802 | 7.101 | 8.221 | 9.220 |
| $n_{\max}/n_0$ | 1.03 | 1.18 | 1.48 | 2.39 | 2.93 | 3.08 | 3.22 |
| median $T$ where $x > 0.9$ (K) | 17800 | 17000 | 14700 | 14100 | 13900 | 13800 | 13700 |

The hot ionized gas pushes a shell of neutral gas ahead of the front: by 500 Myr the shell is 3.2 times denser than the ambient gas, and the centre has expanded to about a fifth of its initial density. The neutral gas ahead of the shell stays at 100 K, since this network neither heats nor cools neutral gas. The front stays 1 to 2 kpc behind both approximate solutions, which start at $r_S$ with no R-type phase and assume ionized gas at $10^4$ K; the single band overheats the gas here to about $1.4\times10^4$ K ([section 1.4 of Photochemistry](photochemistry.md#heating-and-cooling)), so this is a check of the expansion, not of its rate. The run had no failed chemistry solves and no density floors.

## 4. D-type front

Quokka's `DTypeFront_JAFF` test, with Quokka's network: an H II region expanding into dense, cold neutral gas whose heating and cooling are fast, so that the ionized and the neutral gas stay near their equilibrium temperatures and the front expands close to the Spitzer solution.

| Setup | |
|:---|:---|
| Physics | hydrodynamics ($\gamma = 5/3$), radiation transport (M1, one band of 13.6 to 26 eV) and photochemistry ([`HydrogenDType`](reference/chemistry.qmd#HydrogenDType)): 4.88 eV of photoheating per ionization, case B recombination, collisional ionization, recombination, free-free and collisionally excited line cooling, and heating and cooling of the neutral gas |
| Domain | the octant $[0, 1.596\times10^{19}\ {\rm cm}]^3$ (5.17 pc), $32^3$ cells |
| Initial condition | neutral hydrogen at rest, $n_{\rm H} = 139.9$ cm$^{-3}$, $T = 37.11$ K (the neutral equilibrium), $10^{-10}$ cm$^{-3}$ of electrons and protons |
| Boundary conditions | reflecting on every face |
| Source | $Q = 4\times10^{46}$ s$^{-1}$ ($Q/8$ into the octant) in the corner, spread by the Wendland C2 kernel with a support of 2 cells, as in Quokka; the photon spectrum $\propto E^{-2}$ in the band, mean photon energy 18.48 eV |
| Evolution | $t = 0$ to $1.93\times10^{13}$ s $= 18.9\,t_s$; $\hat c = 10^{-3}c$; Courant numbers 0.9 for the gas and 0.3 for the radiation; `BackwardEulerChem` |
| Reference | the equilibrium temperatures, exact for the network; for the radius none, but the approximate Spitzer radius $r_s(1 + 7t/4t_s)^{4/7}$ with $T_{\rm eq} = 7808$ K, $r_s = 1.16\times10^{18}$ cm, $c_i = 11.4$ km s$^{-1}$, $t_s = r_s/c_i = 1.02\times10^{12}$ s, and that of Hosokawa & Inutsuka (2006), with $t \to \sqrt{4/3}\,t$, both from [`dtype_front_reference`](reference/problems.qmd#dtype_front_reference); the equilibrium temperatures 7808 K and 37.11 K, [`dtype_equilibrium_temperatures`](reference/problems.qmd#dtype_equilibrium_temperatures); the effective radius $r_{\rm eff}$ is the volume-weighted radius of [`ionized_radius`](reference/problems.qmd#ionized_radius), and the temperatures are the medians of the cavity ($x_{\rm H^+} > 0.9$) and of the neutral gas ($x_{\rm H^0} > 0.9999$) |
| Run | [`dtype_front`](reference/problems.qmd#dtype_front)`(n = 32, solver = BackwardEulerChem())`; the defaults are Quokka's $n = 64$ and `RosenbrockChem` |

At $n_{\rm H} = 139.9$ cm$^{-3}$ the gas heats and cools within a few hundred years, much faster than the front moves, so each phase sits at its thermal equilibrium. In the ionized gas, photoionizations balance recombinations, so the photoheating is $\alpha_B(T)\,n_{\rm H}^2\,\varepsilon_{\rm heat}$ with $\varepsilon_{\rm heat} = 18.48 - 13.6 = 4.88$ eV, and it equals the recombination, free-free and collisionally excited line cooling of $n_e = n_{\rm H^+} = n_{\rm H}$ at $T_{\rm eq} = 7808$ K. In the neutral gas, the heating $2\times10^{-26}n_{\rm H}$ erg cm$^{-3}$ s$^{-1}$ equals the cooling of Koyama & Inutsuka (2002) at 37.11 K. Both are found by bisection, as Quokka finds them. With $T_{\rm eq}$, $\alpha_B(T_{\rm eq}) = 2.63\times10^{-13}(T_{\rm eq}/10^4\,{\rm K})^{-0.7}$ cm$^3$ s$^{-1}$ gives the Stromgren radius $r_s$, $c_i = (k_BT_{\rm eq}/0.5\,m_p)^{1/2}$ the sound speed of the ionized gas, and the Spitzer solution of Test 5 the radius. Radiation pressure, which Honghu does not model here, would change the expansion if $\zeta = r_{\rm ch}/r_s$ exceeded 1, with $r_{\rm ch}$ the characteristic radius of Krumholz & Matzner (2009); here $\zeta = 2.4\times10^{-4}$, so the Spitzer solution applies. At $32^3$ the Stromgren radius is 2.3 cells, about the size of the kernel, and the Spitzer radius at the end 17.5 cells.

![The D-type front at $32^3$: the effective radius against the Spitzer radius and that of Hosokawa & Inutsuka (left), their difference relative to the Spitzer radius (middle), and the median temperatures of the cavity and of the neutral gas against equilibrium (right). The dashed lines are the bounds of the unit test, which runs $16^3$ to 0.3 of the end time.](figures/dtype_front.png)

| $t/t_s$ | 3.78 | 7.56 | 11.34 | 15.11 | 18.89 |
|:---|---:|---:|---:|---:|---:|
| $r_{\rm eff}/r_{\rm Spitzer} - 1$ | $+2.33\%$ | $+3.96\%$ | $+4.41\%$ | $+4.36\%$ | $+4.37\%$ |
| $r_{\rm eff} - r_{\rm Spitzer}$ (cells) | +0.17 | +0.42 | +0.58 | +0.67 | +0.76 |
| cavity $T/T_{\rm eq} - 1$ | $-0.19\%$ | $-0.19\%$ | $-0.15\%$ | $-0.11\%$ | $-0.13\%$ |
| neutral $T/T_{\rm eq} - 1$ | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

The radius runs ahead of the Spitzer radius, by 4.4% from $t \approx 10\,t_s$ on, and behind the radius of Hosokawa & Inutsuka, which keeps the inertia of the swept-up shell and lies 7.5% to 8.3% above the Spitzer radius from $3.8\,t_s$ to the end (5.4% at $t_s$). At $64^3$ the radius is 2.39 cells, 6.8%, ahead of the Spitzer radius at the end, so the difference grows with resolution, and neither solution is a reference to converge to. At $32^3$ and $64^3$ the late-time radius lies between the two; at $16^3$, and at every resolution in the first few $t_s$, it is below the Spitzer radius. The cavity is 0.11% to 0.19% cooler than its equilibrium. The unit test runs $16^3$ to 0.3 of the end time, $5.7\,t_s$, and checks at that time the two temperatures within 1% of their equilibria and the radius within 5% of the Spitzer radius. It measures $-0.05\%$ and $+0.003\%$ in the temperatures (at most $0.29\%$ over the run), and $-1.4\%$ in the radius, which reaches $-5.1\%$ only in the first $t_s$, when the radius is 2 cells. The radius bound is relative, since a bound in cells is a different fraction of the radius at each resolution, and it is smaller than the 7.8% between the two solutions at that time. It holds for this resolution and time only: the offset from the Spitzer radius grows with resolution, so a finer or longer test needs its own bound. Backward Euler did not converge in 71 of $3.9\times10^8$ chemistry solves. `julia --project=. -t auto docs/make_figures.jl dtype_front64` draws this figure at $64^3$, into `artifacts/dtype_front/`, not the site.

## 5. What the unit tests check

The unit tests check:

- the generated Jacobians against a 256-bit finite difference, including the isothermal and floored cases, and the generated rates against hand-computed values;
- the photon budget, charge and the energy of [section 1.7 of Photochemistry](photochemistry.md#conservation-laws), with a photoionization-only network generated for the tests, to $10^{-10}$ in a cell and $10^{-8}$ in a whole run;
- the ionization equilibrium, and that it does not depend on $\hat c$;
- conservation of hydrogen and $\sum_s X_s = 1$ in moving gas;
- Iliev's Test 1 at $16^3$, within 4.5% of the finite-$\hat c$ solution, and Test 2, a growing front with hot gas behind it and cold gas ahead.
- Test 5 at $16^3$, a dense shell and a rarefied centre by 200 Myr, with the mass conserved to $10^{-12}$; the D-type front at $16^3$ at 0.3 of its end time, with the radius within 5% of the Spitzer radius and the temperatures of the cavity and of the neutral gas within 1% of their equilibria;
- that every source kernel puts exactly the source's photon rate into the cells.

## References

- Aubert, D. & Teyssier, R. 2008, MNRAS, 387, 295 (ATON).
- Cen, R. 1992, ApJS, 78, 341.
- JAFF, <https://github.com/jaff-chemistry/jaff>.
- Gnedin, N. Y. & Abel, T. 2001, New Astron., 6, 437.
- Hosokawa, T. & Inutsuka, S. 2006, ApJ, 646, 240.
- Iliev, I. T., et al. 2006, MNRAS, 371, 1057.
- Iliev, I. T., et al. 2009, MNRAS, 400, 1283.
- Katz, N., Weinberg, D. H. & Hernquist, L. 1996, ApJS, 105, 19.
- Koyama, H. & Inutsuka, S. 2002, ApJ, 564, L97.
- Krumholz, M. R. & Matzner, C. D. 2009, ApJ, 703, 1352.
- Krumholz, M. R., Stone, J. M. & Gardiner, T. A. 2007, ApJ, 671, 518.
- Levermore, C. D. 1984, J. Quant. Spectrosc. Radiat. Transfer, 31, 149.
- Plewa, T. & Müller, E. 1999, A&A, 342, 179.
- Shampine, L. F. & Reichelt, M. W. 1997, SIAM J. Sci. Comput., 18, 1.
- Shapiro, P. R., Iliev, I. T., Alvarez, M. A. & Scannapieco, E. 2006, ApJ, 648, 922.
- Spitzer, L. 1978, Physical Processes in the Interstellar Medium (New York: Wiley).
- Quokka, `src/problems/DTypeFront_JAFF/` and `src/networks/photoionization_H_caseB_config/`.
- Quokka, `docs/markdown/photoionization.md` and `src/networks/photoionization_H_caseB_handwritten/actual_rhs.H`.
