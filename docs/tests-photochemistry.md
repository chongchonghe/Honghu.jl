# Photochemistry test problems

The test problems of the photochemistry module, each with its setup, its reference solution and its results, then the properties the unit tests check. The equations and the method are in [Photochemistry](photochemistry.md). All the test problems are listed in [Test problems](verification.md).

The first three tests are from Iliev et al. (2006, 2009): an ionizing source switched on in uniform, static, neutral hydrogen. The figures and the numbers in their tables are made by `julia --project=. -t auto docs/make_figures.jl stromgren`, which takes about 12 minutes on 8 threads, and those of the D-type front by `docs/make_figures.jl dtype_front` (about 3 minutes). How the shape of the front depends on the kernel that spreads the source over the cells is measured in the [source kernel findings](source-kernel-findings.md).

## 1. Iliev Test 1: isothermal H II region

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

## 4. Quokka's D-type front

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

## 5. What the unit tests check

The unit tests check properties rather than tuned numbers:

- the generated Jacobians against a 256-bit finite difference, including the isothermal and floored cases, and the generated rates against hand-computed values;
- the photon budget, charge and the energy of [section 1.7 of Photochemistry](photochemistry.md#conservation-laws), with a photoionization-only network generated for the tests, to $10^{-10}$ in a cell and $10^{-8}$ in a whole run;
- the ionization equilibrium, and that it does not depend on $\hat c$;
- conservation of hydrogen and $\sum_s X_s = 1$ in moving gas;
- Iliev's Test 1 at $16^3$, within 4.5% of the finite-$\hat c$ solution, and Test 2, a growing front with hot gas behind it and cold gas ahead.
- Test 5 at $16^3$, a dense shell and a rarefied centre by 200 Myr, with the mass conserved to $10^{-12}$; Quokka's D-type front at $16^3$, both of Quokka's checks at 0.3 of its end time;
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
- Krumholz, M. R., Stone, J. M. & Gardiner, T. A. 2007, ApJ, 671, 518.
- Levermore, C. D. 1984, J. Quant. Spectrosc. Radiat. Transfer, 31, 149.
- Plewa, T. & Müller, E. 1999, A&A, 342, 179.
- Shampine, L. F. & Reichelt, M. W. 1997, SIAM J. Sci. Comput., 18, 1.
- Shapiro, P. R., Iliev, I. T., Alvarez, M. A. & Scannapieco, E. 2006, ApJ, 648, 922.
- Spitzer, L. 1978, Physical Processes in the Interstellar Medium (New York: Wiley).
- Quokka, `src/problems/DTypeFront_JAFF/` and `src/networks/photoionization_H_caseB_config/`.
- Quokka, `docs/markdown/photoionization.md` and `src/networks/photoionization_H_caseB_handwritten/actual_rhs.H`.
