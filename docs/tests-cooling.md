# Cooling test problems

The test problems of the cooling module, with their setups, reference solutions and results, then the properties the unit tests check. The equations and the method are in [Radiative cooling](cooling.md). All the test problems are listed in [Test problems](verification.md).

The figure and every number on this page are made by `julia --project=. -t 4 docs/make_figures.jl cooling`, about half a minute.

## 1. Isochoric cooling from $10^7$ K

Hot, uniform gas at rest cools at constant density from $10^7$ K to the equilibrium of photoheating and cooling near $10^4$ K. This is Quokka's `ResampledCoolingTest`, compared against the history Grackle itself computes and against Quokka's own run. It tests one density and the temperatures below $10^7$ K; §2 covers the rest of the table.

| Setup               |                                                                                                                                                                                                                                                                                |
|:--------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Physics             | hydrodynamics, or MHD with a uniform field; [ResampledCooling](reference/cooling.qmd#ResampledCooling) with the default table (`CloudyData_UVB=HM2012_resampled`), temperature floor 2.7 K, no extra heating; [TabulatedEOS](reference/hydro.qmd#TabulatedEOS), $\gamma = 5/3$ |
| Domain              | $[0, 10^{23}]$ cm, 8 cells (Quokka: $8^3$)                                                                                                                                                                                                                                     |
| Initial condition   | $\rho = 10^{-26}$ g cm$^{-3}$, $\mathbf{v} = 0$, $E_{\rm int} = \rho k_B T_0 / [(\gamma - 1)\, \mu]$ with $T_0 = 10^7$ K and $\mu = 0.6\, m_u$; with MHD, $B_x = 5.264491941623788 \times 10^{-6}$ G (plasma $\beta \approx 1$), $B_y = B_z = 0$                               |
| Boundary conditions | outflow                                                                                                                                                                                                                                                                        |
| Evolution           | to $t = 10^{17}$ s (3.2 Gyr), Courant number 0.8, PPM, HLLC or HLLD, SSP-RK2                                                                                                                                                                                                   |
| Reference           | Grackle's isochoric cooling history (Quokka's `extern/cooling/grackle_reference_solution.csv`, 98 points); Quokka's run of the same test (commit `054f1b3d3`, 3D with MHD, 577 steps)                                                                                          |
| Run                 | [`resampled_cooling`](reference/problems.qmd#resampled_cooling)`(mhd = false, solver = ExactCooling())`; [`cooling_reference`](reference/problems.qmd#cooling_reference) returns Grackle's history                                                                             |

The gas stays uniform and at rest, so the hydrodynamics only sets the step, and every cell solves the same ordinary differential equation, $dE_{\rm int}/dt = \rho^2 \Lambda(\rho, E_{\rm int}/\rho)$. With MHD the field's energy, two fifths of the total at the start, sits in the total energy and must not be cooled. The temperature is recorded at the middle cell after every step, and the initial value is written as $T_0$, as Quokka records it. The error is Quokka's measure: the reference is interpolated linearly onto the times of the run, and the relative $L_1$ norm $\sum_n |T_n - T^{\rm ref}(t_n)| / \sum_n |T^{\rm ref}(t_n)|$ is taken over those times. It weights each part of the history by the number of steps the run takes there. Quokka accepts an error up to 0.02 against Grackle.

![The temperature against time: Grackle (black), Quokka's run (grey, dashed), and Honghu with the exact solver, without and with a magnetic field (dots, every third step).](figures/cooling_isochoric.png)

| Run                                | Steps | $L_1$ error against Grackle | $L_1$ error against Quokka | $T(10^{17}\,{\rm s})$ (K) | Solver work per cell (mean / max) |
|:-----------------------------------|------:|----------------------------:|---------------------------:|--------------------------:|----------------------------------:|
| Quokka (3D, MHD)                   |   577 |                      0.0145 |                            |               9252.843466 |                                   |
| Honghu, `HeunEulerCooling` (hydro) |   162 |                      0.0115 |         $3.5\times10^{-5}$ |               9252.945822 |                        4.52 / 334 |
| Honghu, `HeunEulerCooling` (MHD)   |   527 |                      0.0158 |         $1.0\times10^{-4}$ |               9252.843466 |                        1.56 / 226 |
| Honghu, `ExactCooling` (hydro)     |   162 |                      0.0115 |         $3.5\times10^{-5}$ |               9252.843466 |                         1.27 / 48 |
| Honghu, `ExactCooling` (MHD)       |   527 |                      0.0158 |         $1.0\times10^{-4}$ |               9252.843466 |                         1.08 / 37 |

With Quokka's integrator and MHD, Honghu reproduces Quokka's run to $10^{-4}$ and its final temperature to ten digits, so the table, the interpolation and the integrator are the same as Quokka's. The exact solver ends at the same final temperature with and without the field, and the Heun-Euler pair does not: without the field the run takes three times fewer steps, and the pair's error depends on where the steps fall, while the exact solution does not. The work is substeps for the pair and pieces for the exact solver. Against Grackle all runs are within Quokka's tolerance. The error of one to two per cent against Grackle comes from the resampling of the table, not from the integration. Its exact value depends on where a run puts its steps, because the measure samples the history at the run's own times.

## 2. The two solvers over the table

One half step of the table's cooling, without extra heating, in 480 cells: densities $10^{-30}, 10^{-29}, \ldots, 10^{-21}$ g cm$^{-3}$, temperatures $10^{1}, 10^{1.5}, \ldots, 10^{8.5}$ K (set through [TabulatedEOS](reference/hydro.qmd#TabulatedEOS)), and steps of $10^3$, $10^5$ and $10^7$ yr, with the floor at 2.7 K. The error is the largest relative difference of the final energy from that of `ExactCooling`. Failures are cells that ran out of substeps.

| Solver                                                    | Max relative error | Mean work | Max work | Failures | Time per cell (Apple M5 Max, 1 CPU core) |
|:----------------------------------------------------------|-------------------:|----------:|---------:|---------:|-----------------------------------------:|
| `HeunEulerCooling()` (Quokka's tolerances)                | $6.4\times10^{-3}$ |     214.5 |     2000 |       28 |                                  20.5 µs |
| `HeunEulerCooling(reltol = 1e-8, abstol_fraction = 1e-8)` | $1.6\times10^{-7}$ |   14741.3 |   159726 |        0 |                                  1292 µs |
| `ExactCooling()`                                          |                  0 |      19.9 |      195 |        0 |                                   0.6 µs |

The Heun-Euler pair with tight tolerances converges to the exact solver's energy (to $5\times10^{-9}$ at a tolerance of $10^{-10}$, in the unit tests), which shows that the exact solver integrates the interpolated rate exactly. With Quokka's tolerances the pair's error reaches $6\times10^{-3}$, set by the absolute tolerance near the floor, and at the long steps 28 cells exhaust the 2000 substeps; Quokka would then redo the hydrodynamic step. The exact solver has no failures and costs 30 times less. That is why it is the default for a table.

## 3. Power-law cooling

Isochoric cooling by a power law, $\mathcal{R} = -n_{\rm H}^2 \Lambda_0 (T/T_0)^{\alpha}$, which has the closed form of [Radiative cooling](cooling.md#the-cooling-laws). It checks the Heun-Euler pair, which integrates any law, against an exact solution.

| Setup               |                                                                                                                                                                                                                                                       |
|:--------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Physics             | hydrodynamics; [PowerLawCooling](reference/cooling.qmd#PowerLawCooling) with $\Lambda_0 = 10^{-22}$ erg cm$^3$ s$^{-1}$, $T_0 = 10^6$ K, $\alpha = \pm 1/2$, $X_{\rm H} = 0.7$; [IdealGas](reference/hydro.qmd#IdealGas), $\gamma = 5/3$, $\mu = 0.6$ |
| Domain              | $[0, 10^{20}]$ cm, 4 cells                                                                                                                                                                                                                            |
| Initial condition   | $n_{\rm H} = 1$ cm$^{-3}$ ($\rho = m_p / 0.7$), $\mathbf{v} = 0$, $T = 10^6$ K                                                                                                                                                                        |
| Boundary conditions | outflow                                                                                                                                                                                                                                               |
| Evolution           | until the exact temperature is $10^5$ K, Courant number 0.8                                                                                                                                                                                           |
| Reference           | $(T/T_0)^{1-\alpha} = 1 - (1-\alpha)\, t/t_c$ with $t_c = \rho c_v T_0 / (n_{\rm H}^2 \Lambda_0)$                                                                                                                                                     |
| Run                 | [`power_law_cooling`](reference/problems.qmd#power_law_cooling)`(alpha = 0.5, solver = HeunEulerCooling(reltol = 1e-4))`; [`power_law_cooling_exact`](reference/problems.qmd#power_law_cooling_exact)                                                 |

| $\alpha$ | `reltol` (and `abstol_fraction`) | Relative error of $T$ at the end | Substeps per cell (mean / max) |
|---------:|---------------------------------:|---------------------------------:|-------------------------------:|
|      0.5 |                        $10^{-4}$ |               $1.1\times10^{-4}$ |                      14.9 / 29 |
|      0.5 |                        $10^{-6}$ |               $1.1\times10^{-6}$ |                    144.4 / 291 |
|      0.5 |                        $10^{-8}$ |               $1.1\times10^{-8}$ |                  1439.5 / 2906 |
|     -0.5 |                        $10^{-4}$ |               $1.6\times10^{-4}$ |                      19.5 / 34 |
|     -0.5 |                        $10^{-6}$ |               $1.7\times10^{-6}$ |                    192.2 / 341 |
|     -0.5 |                        $10^{-8}$ |               $1.7\times10^{-8}$ |                  1919.5 / 3412 |

The error follows the tolerance, and the work grows ten times for each factor of 100 in the tolerance, as for a second-order method whose error is controlled per substep. At $10^{-8}$ a cell needs more than Quokka's 2000 substeps, so this table raises `max_steps`; with the default the pair stops early and counts a failure.

## 4. What the unit tests check

The unit tests (`test/test_cooling.jl`) check:

- the fast logarithm is exact at powers of two, and its inverse holds to $10^{-14}$;
- at a node the interpolation returns the stored rate and temperature to $10^{-12}$, and a point outside the table takes the value of its edge;
- Quokka's HDF5 file, read through the HDF5 extension, gives the same grid, rate, temperature and attributes as the CSV converted from it, bit for bit, and the HDF5 reader refuses a table the CSV reader refuses;
- the script that resamples Grackle's data (`data/cooling/resample_grackle_table.jl`), run on a Cloudy table made of power laws, gives the sum of those laws, the photoelectric heating and the Compton cooling to $10^{-10}$ at every node, for three metallicities, with and without photoelectric heating; its temperature solves $e = k_B T / [(\gamma - 1) \mu m_{\rm H}]$ to $10^{-13}$ where $\mu$ varies; its CSV and HDF5 files hold the same table, bit for bit; and a broken download is refused;
- the inverse of the temperature, $E_{\rm int}(\rho, T)$, holds to $10^{-14}$, and the heat capacity of the tabulated equation of state is that of an ideal gas with a mean molecular weight between 0.5 and 1.4;
- `ExactCooling` agrees with a Heun-Euler pair to $10^{-5}$ at a tolerance of $10^{-8}$ and to $10^{-7}$ at $10^{-10}$; one step equals two half steps to $10^{-12}$; with a heating that balances the cooling, the energy stops at the root and does not cross it;
- the test of §1 against Grackle within 0.02, with and without a field, cooling the temperature by more than a factor of 10, with no floor repairs and no integration failures, and the density, the momentum and the magnetic energy unchanged;
- the same test with MHD against Quokka's run within $5\times10^{-4}$ and its final temperature to $10^{-9}$, with either solver;
- the test of §3 within twenty times the tolerance;
- the temperature floor holds after a step of $10^{17}$ s with either solver, and gas with no internal energy left is raised to it and counted as a floor repair in `nrepaired`, while gas that cools to it is not;
- the cooling runs before the user's operator-split sources on the way out and after them on the way back;
- a read does not change the state, and a run with cooling and no gas, in single precision, or with something other than a `Cooling`, and a `TabulatedEOS` with radiation, are refused;
- a cooling law and a solver written from their docstrings alone run in a simulation (`test/test_extensions.jl`);
- the cooling step does not allocate per cell, with either solver (`test/test_performance.jl`).

## References

- Quokka, `src/cooling/ResampledCooling.hpp`, `src/util/DataTable.hpp`, `src/math/ODEIntegrate.hpp` and `src/problems/ResampledCoolingTest/`.
- Smith, B. D., Bryan, G. L., Glover, S. C. O., et al. 2017, MNRAS, 466, 2217
- Townsend, R. H. D. 2009, ApJS, 181, 391
