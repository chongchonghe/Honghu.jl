# The source kernel and the shape of an H II region, measured

A point source of ionizing photons has to be spread over a few cells of the grid, and the function that spreads it, the deposition kernel, is a free choice. This note measures how round the H II region of such a source is, and how much the kernel matters, in its two phases: the R-type phase, in Test 1 of Iliev et al. (2006) with hydrodynamics off, and the D-type phase, in Test 5 of Iliev et al. (2009) with hydrodynamics on (sections 2 and 3). Section 4 repeats the D-type measurement in Quokka's `DTypeFront_JAFF` test, whose gas is $10^5$ times denser and nearly isothermal, and section 5 compares the heating and cooling of the two D-type tests. The runs are at $64^3$ unless stated, on one machine (Apple M5 Max, 6 threads); the timings are for that machine.

## Headlines

- The kernel sets the shape of the front, not its size. All kernels emit the same photons per second, and their ionized radii agree to 0.1% at 500 Myr, but the spread of the front radius goes from 0.3% to 10.6%.
- A source in a few cells makes an octahedral front, up to 20% ahead along the grid axes. The default kernel (Quokka's Gaussian of width $1.5\,\Delta x$, cut at 2.5 widths) makes eight lobes with a spread of 4%. A Gaussian of width $3\,\Delta x$ makes a front that is round to 0.3%.
- The width of the kernel matters, not its form: at the same standard deviation, the Wendland C2 and the Gaussian kernels give the same spread. A sharp cut doubles it.
- The D-type front keeps the shape that the R-type front got from the source, and its spread grows with time. The shock ahead of it is rounder, and becomes rounder with time. The same holds in Quokka's dense, nearly isothermal test: 7.7% with Quokka's kernel, 1.0% with a Gaussian of width $3\,\Delta x$.
- With the kernel fixed in cells, refining the grid makes the front less round: at $128^3$ the spread of the default kernel is 4.6% at 500 Myr, against 2.9% at $64^3$, while the radii agree to 0.3%.

## How the numbers are made

The scripts are in `docs/photoionization-experiments/`. The run scripts write their tables and raw fields to `artifacts/<study>/` at the root of the repository, and the plot scripts draw their figures there; with `--docs` they also copy the figures that this page shows into `docs/figures/`. The plot scripts need Plots in the global environment.

```bash
# Section 2: eight kernels, about a minute each on 6 threads
julia --project=. -t auto docs/photoionization-experiments/sphericity.jl
julia --project=. docs/photoionization-experiments/sphericity_plots.jl --docs

# Section 3: three kernels, about 45 s each
julia --project=. -t auto docs/photoionization-experiments/dtype.jl
julia --project=. docs/photoionization-experiments/dtype_plots.jl --docs
# ... and the default kernel at 128^3, about 11 minutes
julia --project=. -t auto docs/photoionization-experiments/dtype.jl gauss --n=128
julia --project=. docs/photoionization-experiments/dtype_resolution_plot.jl gauss --docs

# Section 4: the whole sphere, about 7 minutes each; Quokka's octant, about 42 minutes
julia --project=. -t auto docs/photoionization-experiments/dtype_quokka.jl wendland2 gauss3 --centered
julia --project=. -t auto docs/photoionization-experiments/dtype_quokka.jl wendland2
julia --project=. docs/photoionization-experiments/dtype_quokka_plots.jl --docs

# Section 5: equilibrium temperatures and cooling times, in a second
julia docs/photoionization-experiments/thermal_balance.jl
```

The numbers of the $128^3$ run and of sections 4 and 5 are from runs made before the branch was merged with `main`; the rerun of sections 2 and 3 on the merged code changed no number there by more than 0.04 percentage points. The run scripts take a list of kernels, `--n=64`, `--solver=be` or `--solver=ros` (`BackwardEulerChem` or `RosenbrockChem`) and `--outdir=DIR`; `dtype_quokka.jl` also takes `--centered`.

**The measurement.** At each output time a script finds the radius $R$ where the ionized fraction $x_{\rm H^+}$ falls through 0.5, along 4000 directions spread evenly over the sphere, interpolating $x_{\rm H^+}$ trilinearly between the cell centres. The **spread** is ${\rm std}(R)/\bar R$; a sphere has a spread of 0. With hydrodynamics on, the **shock** along a direction is the densest point on it. $r_I$ is the volume-equivalent radius of the ionized gas, [`ionized_radius`](reference/problems.qmd#ionized_radius).

## 1. The kernels

[`stromgren_iliev`](reference/problems.qmd#stromgren_iliev) and [`dtype_front`](reference/problems.qmd#dtype_front) take a `kernel(x, y, z, dx)`, the relative weight of the cell centred at $(x, y, z)$. The weights are normalised over the grid, so every run puts exactly $\dot N$ photons per second into the cells, and only the shape of the source changes. The source sits at a cell corner.

| Kernel | Weight of the cell centred at $\mathbf{r}$ | $\sigma/\Delta x$ |
|:---|:---|---:|
| `cells8` | 1 in the 8 cells that touch the source | — |
| `gauss` (the default, Quokka's) | $\exp(-r^2/2\sigma^2)$, $\sigma = 1.5\,\Delta x$, zero for $r > 2.5\sigma$; [`gaussian_kernel()`](reference/problems.qmd#gaussian_kernel) | 1.5 |
| `gauss_nocut` | as `gauss`, cut at $5\sigma$ | 1.5 |
| `gauss3` | $\sigma = 3\,\Delta x$, cut at $4\sigma$ | 3.0 |
| `tophat3` | the volume fraction of the cell inside $r < 3\,\Delta x$ | 1.34 |
| `wendland<h>` | Wendland C2, $(1-q)^4(4q+1)$ with $q = r/(h\,\Delta x)$, zero for $q > 1$; [`wendland_kernel(support = h)`](reference/problems.qmd#wendland_kernel), $h$ = 2, 6, 12 | $0.258\,h$ |

`gauss` is the Gaussian of Quokka's `testStromgrenSphere.cpp`, and `wendland2` the kernel Quokka deposits particle radiation with (`WendlandC2<2>`) and the one of its `DTypeFront_JAFF` test. The $\sigma$ of `tophat3` is that of a uniform sphere of radius $3\,\Delta x$, $3/\sqrt5\,\Delta x$.

## 2. The R-type phase: Iliev Test 1

| Setup | |
|:---|:---|
| Problem | Iliev et al. (2006) Test 1: hydrogen at $n_{\rm H} = 10^{-3}$ cm$^{-3}$, isothermal at $10^4$ K, $\dot N = 5\times10^{48}$ s$^{-1}$; $r_S = 5.39$ kpc |
| Domain | the whole sphere, a centred box of side 13.2 kpc, $64^3$ cells ($\Delta x = 0.206$ kpc), outflow boundaries |
| Method | hydrodynamics off; M1 radiation, one group, $\hat c = 3\times10^{-4}c$; `BackwardEulerChem` |
| Outputs | 30, 100, 200 and 500 Myr |

| Kernel | Spread, 100 Myr | Spread, 500 Myr | $R_{\min}$ (kpc) | $R_{\max}$ (kpc) | $r_I$, 30 Myr (kpc) | $r_I$, 500 Myr (kpc) |
|:---|---:|---:|---:|---:|---:|---:|
| `cells8` | 9.64% | 10.58% | 4.43 | $\geq 6.47$ | 2.079 | 5.463 |
| `wendland2` | 9.17% | 10.26% | 4.48 | $\geq 6.47$ | 2.082 | 5.464 |
| `gauss` (default) | 3.06% | 4.11% | 5.11 | 6.12 | 2.117 | 5.468 |
| `tophat3` | 1.86% | 2.63% | 5.28 | 6.03 | 2.111 | 5.467 |
| `wendland6` | 1.38% | 1.95% | 5.22 | 5.78 | 2.127 | 5.465 |
| `gauss_nocut` | 1.36% | 1.86% | 5.23 | 5.75 | 2.127 | 5.466 |
| `wendland12` | 0.40% | 0.30% | 5.47 | 5.58 | 2.259 | 5.464 |
| `gauss3` | 0.39% | 0.32% | 5.46 | 5.57 | 2.256 | 5.464 |

The finite-$\hat c$ reference radius (Shapiro et al. 2006) is 2.072 kpc at 30 Myr and 5.317 kpc at 500 Myr. For `cells8` and `wendland2` the front reaches the edge of the box along the axes, so $R_{\max}$ is a lower limit.

![One row per kernel. Columns 1 and 2: the neutral fraction in the mid-plane $z = -\Delta x/2$ at 100 and 500 Myr. Column 3: the front radius in all directions at 500 Myr, $R/\bar R - 1$, against the azimuth $\phi$ and $\cos\theta$, on one colour scale for all rows.](figures/kernel_sphericity.png)

![The spread, and $(R_{\rm body} - R_{\rm axis})/\bar R$, with $R_{\rm body}$ the mean radius along the 8 body diagonals and $R_{\rm axis}$ along the 6 axes. The second misses lobes between those directions, as for `gauss`, so the spread is the better measure.](figures/kernel_sphericity_spread.png)

What the runs show:

1. A source in a few cells, `cells8` or `wendland2`, makes an octahedron: the front is up to 20% ahead along the axes and behind along the body diagonals.
2. A sharp edge makes lobes. The cut of `gauss` at $3.75\,\Delta x$ and the edge of `tophat3` both leave them; without the cut (`gauss_nocut`) the spread halves.
3. At the same $\sigma$, the Wendland and the Gaussian kernels give the same spread: `wendland2` and `cells8`, `wendland6` and `gauss_nocut`, `wendland12` and `gauss3`.
4. A wide source costs accuracy early on. The `gauss3` source reaches 2.5 kpc, and at 30 Myr its $r_I$ is 9% above the reference, against 2% for `gauss`. At 100 Myr the difference is 0.3%, and at 500 Myr it is gone.

The chemistry solver does not change the shape: with `RosenbrockChem`, `gauss` gives a spread of 3.05% at 100 Myr and 4.18% at 500 Myr, and `gauss3` 0.42% and 0.33%.

## 3. The D-type phase: Iliev Test 5

| Setup | |
|:---|:---|
| Problem | Iliev et al. (2009) Test 5, `stromgren_iliev(test = 5)`: hydrogen at $n_{\rm H} = 10^{-3}$ cm$^{-3}$, neutral and at rest at 100 K, $\dot N = 5\times10^{48}$ s$^{-1}$; the network `HydrogenIliev2` (one band at 29.65 eV, 16.05 eV of heating per ionization) |
| Domain | the whole sphere in $[-15, 15]^3$ kpc, $64^3$ cells ($\Delta x = 0.469$ kpc, 2.3 times that of section 2), outflow boundaries |
| Method | hydrodynamics on, $\gamma = 5/3$; M1 radiation, one group, $\hat c = 3\times10^{-4}c$; `BackwardEulerChem` |
| Outputs | 10, 30, 100, 200, 300, 400 and 500 Myr |

The single band overheats the ionized gas (1.3 to $2\times10^4$ K), so the expansion is checked for its shape, not against the paper's curves. The densest point along a ray is a shock only once the gas is compressed, so the shock is measured where the peak density exceeds $1.1\,n_0$.

| Kernel | Front spread, 30 Myr | 100 Myr | 500 Myr | Shock spread, 100 Myr | 500 Myr | Front, 500 Myr (kpc) | Shock, 500 Myr (kpc) | $n_{\max}/n_0$, 500 Myr |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wendland2` | 2.78% | 7.15% | 8.31% | 7.16% | 4.64% | 9.38 | 10.67 | 3.26 |
| `gauss` (default) | 1.13% | 1.74% | 2.86% | 3.08% | 1.58% | 9.38 | 10.56 | 3.20 |
| `gauss3` | 0.16% | 0.30% | 0.30% | 1.55% | 0.83% | 9.54 | 10.68 | 3.19 |

![One row per kernel, at 500 Myr. Columns 1 to 3: the mid-plane $z = -\Delta x/2$, the neutral fraction, $n/n_0$ and $\log_{10} T$. Column 4: the front radius in all directions, $R/\bar R - 1$, on one colour scale for all rows.](figures/kernel_test5.png)

![Left: the mean front (circles) and shock (triangles) radius, with the approximate D-type solutions of Spitzer (1978) and Hosokawa & Inutsuka (2006) from $r_S$ at $t = 0$, which have no R-type phase. Right: the spread of the front and of the shock.](figures/kernel_test5_radius.png)

What the runs show:

1. The D-type front keeps the pattern that it got in the R-type phase: a diamond for `wendland2`, an octagon for `gauss`. Its spread grows during the expansion, from 2.8% at 30 Myr to 8.3% at 500 Myr for `wendland2` and from 1.1% to 2.9% for `gauss`.
2. The shock is rounder than the front, and becomes rounder with time: for `wendland2` its spread falls from 7.2% at 100 Myr to 4.6% at 500 Myr.
3. `gauss3` keeps the front round to 0.3% and the shock to 1.6% through both phases.
4. The kernel changes the shape, not the size: the mean fronts at 500 Myr agree to 1.7% and the mean shocks to 1.1%.

No chemistry solve failed in these runs, and the gas floors were never hit. With `RosenbrockChem`, `gauss` gives the same spreads to 0.05 percentage points and the same radii to 0.2%, in 12 times the wall time.

**Resolution.** The default kernel at $128^3$, with cells half as large; both columns are from the original runs:

| | $64^3$ | $128^3$ |
|:---|---:|---:|
| Front, 500 Myr (kpc) | 9.38 | 9.35 |
| Shock, 500 Myr (kpc) | 10.56 | 10.59 |
| $n_{\max}/n_0$, 500 Myr | 3.20 | 3.73 |
| Front spread, 100 / 300 / 500 Myr | 1.75% / 2.37% / 2.86% | 3.07% / 4.13% / 4.61% |
| Shock spread, 500 Myr | 1.57% | 1.58% |
| Steps, wall time | 208, 43 s | 433, 628 s |

![Top two rows: 500 Myr at $64^3$ and $128^3$, the neutral fraction and density in the mid-plane and the front radius over all directions. Bottom: the mean front and shock radius, and their spread, against time.](figures/kernel_test5_resolution.png)

The radii converge, to 0.3%. The shape does not: at $128^3$ the front has the same eight lobes with deeper notches. The kernel keeps its width in cells, so at $128^3$ it is half as wide in kpc. The shock spread is the same at both resolutions, and the shell is denser at $128^3$.

## 4. The D-type phase in Quokka's test

[`dtype_front`](reference/problems.qmd#dtype_front) copies Quokka's `inputs/DTypeFront_JAFF.toml` and `testDTypeFront_JAFF.cpp`; [Test problems and verification](tests-photochemistry.md#quokkas-d-type-front) gives its setup. Its gas is neutral hydrogen at 139.9 cm$^{-3}$ and 37.11 K, and the ionized gas cools to 7808 K within a few hundred years (section 5), so the front expands as in the Spitzer solution behind a cold, thin shell. It differs from Quokka's in two ways: it has no radiation pressure, which is negligible here ($r_{\rm ch}/r_s = 2.4\times10^{-4}$), and these runs use `BackwardEulerChem`, where Quokka uses a Rosenbrock method. Quokka's setup is the octant with the source in the corner; two more runs measure the shape over the whole sphere, in the centred box $[-L, L]^3$ with $64^3$ cells (so cells twice as large), with `wendland2` and with `gauss3`.

| Run | $r_{\rm eff} - r_{\rm Spitzer}$, end | Cavity $T$ | Neutral $T$ | Front spread, end | Steps | Wall time |
|:---|---:|---:|---:|---:|---:|---:|
| octant, `wendland2` (Quokka's setup) | +2.39 cells (+6.8%) | 7794 K ($-0.18\%$) | 37.11 K (0.00%) | 7.7% | 29438 | 42 min |
| centred, `wendland2` | +0.77 cells (+4.4%) | 7797 K ($-0.13\%$) | 37.11 K (0.00%) | 7.9% | 1245 | 7 min |
| centred, `gauss3` | +1.49 cells (+8.5%) | 7800 K ($-0.11\%$) | 37.11 K (0.00%) | 1.0% | 1180 | 7 min |

Quokka's checks are $\lvert r_{\rm eff} - r_{\rm Spitzer}\rvert \leq 3\sqrt3/2 = 2.60$ cells at the end, and the median temperatures of the cavity and of the neutral gas within 5% of 7808 K and 37.11 K. All three runs pass both. The radius difference is in each run's own cells.

![Left: the effective radius and the Spitzer radius. Middle: their difference in cells, with Quokka's tolerance in grey. Right: the median temperature of the cavity (circles) and of the neutral gas (triangles) against equilibrium, with the 5% tolerance.](figures/kernel_dtype_checks.png)

![Quokka's setup at the end, the plane $z = \Delta x/2$ next to the reflecting wall: the ionized cavity, the cold dense shell (up to $25\,n_0$ at 18 K; the colour scale stops at $4\,n_0$) and the ionized gas at 7800 K.](figures/kernel_dtype_octant.png)

![The whole sphere at the end with `wendland2`: mid-plane slices and the front radius over all directions ($\pm15\%$).](figures/kernel_dtype_wendland2.png)

![As above, with `gauss3`.](figures/kernel_dtype_gauss3.png)

What the runs show:

1. With Quokka's kernel the front spread is 7.7% to 7.9%, against 8.3% in Iliev Test 5, although the gas is $10^5$ times denser, nearly isothermal, and has a cold, thin shell. With `wendland2` the front is a diamond, ahead along the axes, as at low density; `gauss3` reduces the spread to 1.0%.
2. The thermal balance holds to 0.2% in the cavity and exactly in the neutral gas through the whole run, and the radius follows the Spitzer solution within Quokka's tolerance. In Quokka's setup the difference from Spitzer still grows at the end.
3. In the centred box `gauss3` has $\sigma = 1.5\times10^{18}$ cm, more than $r_s = 1.16\times10^{18}$ cm: the source is larger than the Stromgren sphere. Its radius jumps by 1.8 cells between $3.8\,t_s$ and $4.7\,t_s$, and its cavity temperature wanders by up to 1.8% early on.

**A hot bubble in Quokka's setup.** After $17\,t_s$ the octant run slowed from about 50 s to 1173 s per output. At the end, 9 cells in a $2\times2\times2$ block on the body diagonal, 34 to 37 cells from the source, between the ionization front and the dense shell, hold fully ionized gas at $5\times10^{-9}$ to $5\times10^{-4}\,n_0$ and $1.7\times10^5$ to $2.3\times10^9$ K. Its sound speed, up to 6000 km s$^{-1}$, sets the time step. The run counted 164191 cell updates at the density floor, against 1136 in the centred `wendland2` run, which has a milder hot spot ($2.4\times10^{-3}\,n_0$, $7.4\times10^4$ K), and none with `gauss3` (at most 9700 K). The checks do not see the bubble, because it changes neither the effective radius nor the medians. Honghu's density floor is $10^{-30}$ g cm$^{-3}$ and Quokka's in this test $10^{-28}$ g cm$^{-3}$; the bubble fell to about $1.2\times10^{-30}$ g cm$^{-3}$. Backward Euler did not converge in 592 of $1.3\times10^{10}$ chemistry solves in this run.

## 5. Heating, cooling and the temperature

The two D-type tests differ most in their thermal physics. In Iliev Test 5 every heating and cooling term needs free electrons, so neutral gas is neither heated nor cooled. In Quokka's test the network `HydrogenDType`, generated from Quokka's own `.jet` and `.jfunc`, has the same formulas as in Quokka, including heating and cooling of the neutral gas.

| | Iliev Test 5 | Quokka's `DTypeFront_JAFF` |
|:---|:---|:---|
| Network | `HydrogenIliev2` | `HydrogenDType` (Quokka's `photoionization_H_caseB_config`) |
| $n_{\rm H}$, initial $T$ | $10^{-3}$ cm$^{-3}$, 100 K | 139.9 cm$^{-3}$, 37.11 K |
| Ionizing band | one band, 29.65 eV, $\sigma = 1.63\times10^{-18}$ cm$^2$ | 13.6–26 eV, flat spectrum: mean 18.48 eV, $\langle\sigma\rangle = 3.24\times10^{-18}$ cm$^2$ |
| Photoheating per ionization | 16.05 eV | 4.88 eV |
| Cooling of ionized gas | recombination, free-free, Lyman $\alpha$ collisional excitation (on $n_e n_{\rm H^0}$, Cen 1992) | recombination, free-free and collisionally excited line cooling (Frazer & Heitsch 2019), on $n_e n_{\rm H^+}$ |
| Neutral gas | no heating, no cooling | heating $2\times10^{-26}n_{\rm H^0}$ and the cooling of Koyama & Inutsuka (2002), in every cell |
| Equilibrium $T$, ionized | $1.5\times10^5$ K without neutrals; 1.7–$2.3\times10^4$ K for $x_{\rm H^0} = 10^{-2}$–$10^{-3}$ | 7808 K |
| Equilibrium $T$, neutral | none | 37.11 K, the initial temperature |
| Cooling time, ionized gas | about 420 Myr | about 0.3 kyr |

The equilibrium temperatures and cooling times are for fully ionized gas in ionization equilibrium, computed by `thermal_balance.jl` from each network's rates. The 7808 K uses the same balance as `compute_equilibrium_temperature_ionized` in Quokka's `testDTypeFront_JAFF.cpp`.

**Iliev Test 5 is far from thermal equilibrium.** In fully ionized gas, the 16.05 eV of photoheating balances recombination and free-free cooling only at $1.5\times10^5$ K; what holds the ionized gas at 1 to $2\times10^4$ K is the Lyman $\alpha$ cooling of the residual neutral atoms, so the temperature depends on the neutral fraction. At $10^{-3}$ cm$^{-3}$ the cooling time of the ionized gas, about 420 Myr, is close to the length of the run and to the sound-crossing time of the Stromgren radius, about 330 Myr, so the temperature also carries the history of heating and expansion. In the measured profiles of `gauss` at 500 Myr, the ionized interior is at 1.2 to $2\times10^4$ K. Behind the shock the neutral gas is heated adiabatically to 4000 to 7000 K and nothing cools it, so the shell stays warm and thick (about 2 cells); ahead of the shock it stays at 100 K.

**Quokka's test is nearly isothermal.** Both phases cool within a few hundred years, much faster than the front moves. In the cavity the photoheating, $\alpha_B(T)\,n^2 \times 4.88$ eV, equals the cooling at 7808 K; in the neutral gas the heating equals the cooling at 37.11 K. The gas sits at the two equilibria, and a shock into the neutral gas cools at once, so the shell is cold and dense (up to $25\,n_0$ at 18 K). This is the regime of the Spitzer solution that the test checks against, and Honghu meets Quokka's temperature check at every output time.

The two codes integrate the same terms differently:

| | Honghu | Quokka |
|:---|:---|:---|
| Temperature | $T = E/(\tfrac32 k_B \sum_s n_s)$, every species counted, $\gamma = 5/3$ | the multi-gamma equation of state with $\gamma = 5/3$ for e$^-$, H and H$^+$: the same $T$ |
| Integrator | `BackwardEulerChem` here, one Newton-solved backward-Euler step per radiation substep | a Rosenbrock method, relative tolerance $10^{-2}$ |
| Order in a radiation substep | IMEX transport, then the chemistry, with the emission added at its start | the ionizing band transported by RK2-SSP with the emission inside its stages, then the chemistry |
| Density floor | $10^{-30}$ g cm$^{-3}$ | $10^{-28}$ g cm$^{-3}$ |

## References

- Cen, R. 1992, ApJS, 78, 341.
- Frazer, C. C. & Heitsch, F. 2019, MNRAS, 489, 52.
- Hosokawa, T. & Inutsuka, S. 2006, ApJ, 646, 240.
- Iliev, I. T., et al. 2006, MNRAS, 371, 1057.
- Iliev, I. T., et al. 2009, MNRAS, 400, 1283.
- Koyama, H. & Inutsuka, S. 2002, ApJ, 564, L97.
- Shapiro, P. R., Iliev, I. T., Alvarez, M. A. & Scannapieco, E. 2006, ApJ, 648, 922.
- Spitzer, L. 1978, Physical Processes in the Interstellar Medium (New York: Wiley).
