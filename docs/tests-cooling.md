# Cooling test problems

The test problem of the cooling module, with its setup, its reference solution and its results, then the properties the unit tests check. The equations and the method are in [Radiative cooling](cooling.md). All the test problems are listed in [Test problems](verification.md).

The figure and the numbers in the table are made by `julia --project=. -t 4 docs/make_figures.jl cooling`, about half a minute.

## 1. Isochoric cooling from $10^7$ K

Hot, uniform gas at rest cools at constant density from $10^7$ K to the equilibrium of photoheating and cooling near $10^4$ K. This is Quokka's `ResampledCoolingTest`, compared against the history Grackle itself computes and against Quokka's own run. It tests one density and the temperatures below $10^7$ K; the table also holds other densities and temperatures up to about $10^9$ K, which this test does not reach.

| Setup               |                                                                                                                                                                                                                                                       |
|:--------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Physics             | hydrodynamics, or MHD with a uniform field; [ResampledCooling](reference/cooling.qmd#ResampledCooling) with the default table (`CloudyData_UVB=HM2012_resampled`), temperature floor 2.7 K, no extra heating; [TabulatedEOS](reference/cooling.qmd#TabulatedEOS), $\gamma = 5/3$ |
| Domain              | $[0, 10^{23}]$ cm, 8 cells (Quokka: $8^3$)                                                                                                                                                                                                            |
| Initial condition   | $\rho = 10^{-26}$ g cm$^{-3}$, $\mathbf{v} = 0$, $E_{\rm int} = \rho k_B T_0 / [(\gamma - 1)\, \mu]$ with $T_0 = 10^7$ K and $\mu = 0.6\, m_u$; with MHD, $B_x = 5.264491941623788 \times 10^{-6}$ G (plasma $\beta \approx 1$), $B_y = B_z = 0$                                         |
| Boundary conditions | outflow                                                                                                                                                                                                                                               |
| Evolution           | to $t = 10^{17}$ s (3.2 Gyr), Courant number 0.8, PPM, HLLC or HLLD, SSP-RK2                                                                                                                                                                         |
| Reference           | Grackle's isochoric cooling history (Quokka's `extern/cooling/grackle_reference_solution.csv`, 98 points); Quokka's run of the same test (commit `054f1b3d3`, 3D with MHD, 577 steps)                                                                |
| Run                 | [`resampled_cooling`](reference/problems.qmd#resampled_cooling)`(mhd = false)`; [`cooling_reference`](reference/problems.qmd#cooling_reference) returns Grackle's history                                                                           |

The gas stays uniform and at rest, so the hydrodynamics only sets the step and every cell solves the same ordinary differential equation, $dE_{\rm int}/dt = \rho^2 \Lambda(\rho, E_{\rm int}/\rho)$. With MHD the field's energy, two fifths of the total at the start, sits in the total energy and must not be cooled. The temperature is recorded at the middle cell after every step, and the initial value is written as $T_0$, as Quokka records it. The error is Quokka's measure: the reference is interpolated linearly onto the times of the run, and the relative $L_1$ norm $\sum_n |T_n - T^{\rm ref}(t_n)| / \sum_n |T^{\rm ref}(t_n)|$ is taken over those times. It weights each part of the history by the number of steps the run takes there. Quokka accepts an error up to 0.02 against Grackle.

![The temperature against time: Grackle (black), Quokka's run (grey, dashed), and Honghu without and with a magnetic field (dots, every third step).](figures/cooling_isochoric.png)

| Run              | Steps | $L_1$ error against Grackle | $L_1$ error against Quokka | $T(10^{17}\,{\rm s})$ (K) |
|:-----------------|------:|----------------------------:|---------------------------:|--------------------------:|
| Quokka (3D, MHD) |   577 |                      0.0145 |                            |               9252.843466 |
| Honghu (hydro)   |   162 |                      0.0115 |         $3.5\times10^{-5}$ |               9253.109469 |
| Honghu (MHD)     |   527 |                      0.0158 |         $1.0\times10^{-4}$ |               9252.843466 |

Honghu reproduces Quokka's run to $10^{-4}$ and its final temperature to ten digits with MHD, because the table, the fast-log interpolation and the integrator are Quokka's. The final temperature without the field differs in the fifth digit, because the hydrodynamic run takes three times fewer steps and so splits the cooling at other times. Against Grackle both codes are within Quokka's tolerance. The error of one to two per cent against Grackle comes from the resampling of the table, not from the integration. Its exact value depends on where a run puts its steps, because the measure samples the history at the run's own times.

## 2. What the unit tests check

The unit tests check:

- the fast logarithm is exact at powers of two, and its inverse holds to $10^{-14}$;
- at a node the interpolation returns the stored rate and temperature to $10^{-12}$, and a point outside the table takes the value of its edge;
- the inverse of the temperature, $E_{\rm int}(\rho, T)$, holds to $10^{-10}$, and the heat capacity of the tabulated equation of state is that of an ideal gas with a mean molecular weight between 0.5 and 1.4;
- the test of section 1 against Grackle within 0.02, with and without a field, cooling the temperature by more than a factor of 10, with no floor repairs and no integration failures; the density, the momentum and the magnetic energy unchanged;
- the same test with MHD against Quokka's run within $5\times10^{-4}$;
- one cooling call over $10^{16}$ s and 64 calls over the same time agree to $2\times10^{-3}$, and the temperature floor holds after a step of $10^{17}$ s;
- the cooling runs before the user's operator-split sources on the way out and after them on the way back, as in Quokka;
- a read does not change the state, and a run without gas or with something other than a `ResampledCooling` is refused;
- the cooling step does not allocate per cell.

## References

- Quokka, `src/cooling/ResampledCooling.hpp`, `src/util/DataTable.hpp`, `src/math/ODEIntegrate.hpp` and `src/problems/ResampledCoolingTest/`.
- Smith, B. D., Bryan, G. L., Glover, S. C. O., et al. 2017, MNRAS, 466, 2217
