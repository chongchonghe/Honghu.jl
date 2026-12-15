# Radiative cooling

Optically thin radiative cooling and heating of the gas from a tabulated rate, Quokka's resampled Grackle cooling. The rates and temperatures come from a table; Honghu integrates the internal energy of each cell against them, operator-split from the hydrodynamics. The test problem is on [Cooling test problems](tests-cooling.md), and the API in the [reference](reference/cooling.qmd).

## 1. Governing equations

### 1.1 The energy equation

Cooling and heating change the internal energy of the gas and nothing else. At fixed density $\rho$ and velocity $\mathbf{v}$, the internal energy density $E_{\rm int} = E - \rho |\mathbf{v}|^2/2 - |\mathbf{B}|^2/2$ obeys

$$
\frac{dE_{\rm int}}{dt} = \rho^2\, \Lambda(\rho, e) + n_{\rm H}\, \Gamma ,
\qquad e = E_{\rm int}/\rho ,
\qquad n_{\rm H} = \frac{X_{\rm H}\, \rho}{m_p} ,
$$

where $\Lambda(\rho, e)$ is the net heating rate per $\rho^2$ of the table (positive where the gas heats, negative where it cools), $\Gamma$ an optional uniform heating rate per H nucleus, and $X_{\rm H}$ the hydrogen mass fraction the table assumes. The total energy changes by the change of $E_{\rm int}$; the density, the momentum and the magnetic field do not change.

### 1.2 The table

The table that comes with Honghu is Quokka's `CloudyData_UVB=HM2012_resampled.h5`. Quokka computed it with Grackle (Smith et al. 2017) from Grackle's Cloudy data for the Haardt & Madau (2012) ultraviolet background, with photoelectric heating, and resampled it onto a grid in $\rho$ and $e$: 30 densities from $2.3 \times 10^{-34}$ to $2.3 \times 10^{-20}$ g cm$^{-3}$ and 200 specific energies from $2.4 \times 10^{9}$ to $2.0 \times 10^{17}$ erg g$^{-1}$, with $X_{\rm H} = 0.7158$. Besides $\Lambda$, the table gives the temperature $T(\rho, e)$ that Grackle assigns to the gas. Through it the table carries the change of the mean molecular weight with ionization, which a gamma-law temperature $T \propto e$ does not.

The axes are tabulated as functions of $\rho$ and $e$, not of $\rho$ and $T$, because $e$ is what the conserved variables give: no temperature has to be found by iteration before the rate can be looked up.

### 1.3 The temperature

The pressure stays that of a gamma-law gas, $p = (\gamma - 1) E_{\rm int}$, so the hydrodynamics is unchanged. Only the temperature that is reported, and the temperature floor of the cooling, are taken from the table ([TabulatedEOS](reference/cooling.qmd#TabulatedEOS), Quokka's `EOSTabulated`).

## 2. Numerical method

### 2.1 Operator splitting

The cooling is applied for half a step before the hydrodynamic advance and half a step after it, as Quokka applies it (`addStrangSplitSourcesWithBuiltin`, whose built-in sources run before the user's on the way out and after them on the way back). It sits inside the gravity kicks and outside the user's operator-split sources, so a step is a palindrome:

$$
\text{gravity}\ \tfrac{\Delta t}{2} \;\to\; \text{cooling}\ \tfrac{\Delta t}{2} \;\to\; \text{user}\ \tfrac{\Delta t}{2} \;\to\; \text{advance}\ \Delta t \;\to\; \text{user}\ \tfrac{\Delta t}{2} \;\to\; \text{cooling}\ \tfrac{\Delta t}{2} \;\to\; \text{gravity}\ \tfrac{\Delta t}{2} .
$$

The cooling does not limit the time step. A cell whose cooling time is much shorter than $\Delta t$ is integrated with many substeps instead (§2.3).

### 2.2 Interpolation

Both axes of the table are uniform in Quokka's fast logarithm, the piecewise-linear base-2 logarithm $\mathrm{lg}(x) = 2(y - 1) + n$ for $x = y\, 2^n$ with $y \in [1/2, 1)$, exact at powers of two. A point $(\rho, e)$ is mapped into these coordinates, clamped onto the table's edges, and interpolated bilinearly: $\Lambda$ itself, and $\mathrm{lg}\, T$, whose inverse gives $T$. Honghu keeps the fast logarithm, not $\log_2$, so that a point falls at the same place within its cell as in Quokka, and the same table gives the same rates to round-off.

### 2.3 The integrator

The energy equation of §1.1 is integrated in each cell over the half step by an explicit, adaptive Heun-Euler pair: Heun's method (second-order SSP Runge-Kutta) advances $E_{\rm int}$, and its difference from the forward Euler step estimates the local error. A substep is accepted if

$$
\frac{|E^{\rm Heun} - E^{\rm Euler}|}{\epsilon_{\rm rel}\, E_{\rm int} + \epsilon_{\rm abs}} < 1 ,
$$

with $\epsilon_{\rm rel} = 10^{-4}$ and $\epsilon_{\rm abs}$ one per cent of the energy at the temperature floor, and the next substep is scaled by the error to the power $-1/2$ (an I controller), at most by 20, and less after a rejection. The first substep is a tenth of the cooling time $E_{\rm int}/|dE_{\rm int}/dt|$. These are the constants of Quokka's `rk_adaptive_integrate`. A cell is allowed 2000 substeps; one that needs more keeps the energy it reached and is counted as a failure. Afterwards the energy is raised to that of the temperature floor (2.7 K by default) if it falls below.

An explicit integrator suffices because the error control follows the cooling time. Where the gas cools fast, the substeps shrink, and the energy approaches the equilibrium of heating and cooling without overshooting it.

## 3. Limitations

- The table is for one composition and one radiation field: gas of Solar metallicity in the Haardt & Madau (2012) background, in the ionization state Grackle assumes. The species of the [photochemistry](photochemistry.md) do not enter it, and the cooled energy is not added to the radiation field.
- Outside the table the rates are those of its edge: there is no extrapolation.
- The cooling does not limit the time step, so where the cooling time is short against the step, the splitting error of §2.1, not the integrator, sets the accuracy.
- [TabulatedEOS](reference/cooling.qmd#TabulatedEOS) does not run with radiation: the matter-radiation coupling takes $T = E_{\rm int}/\rho c_v$ with a constant $c_v$, which the table's temperature is not.
- Double precision only, and on the CPU: a device run ([`on_backend`](reference/simulation.qmd#on_backend)) refuses cooling.

## References

- Haardt, F. & Madau, P. 2012, ApJ, 746, 125
- Smith, B. D., Bryan, G. L., Glover, S. C. O., et al. 2017, MNRAS, 466, 2217
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430
