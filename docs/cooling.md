# Radiative cooling

Optically thin radiative cooling and heating of the gas. A cooling law gives the net heating rate of a cell's gas; a solver integrates the internal energy of each cell against it over half a step, operator-split from the hydrodynamics. The law that comes with Honghu is a table resampled from Grackle, Quokka's resampled cooling, integrated exactly; a power law serves as an analytic test, and a law of your own needs two methods. The test problems are on [Cooling test problems](tests-cooling.md), and the API in the [reference](reference/cooling.qmd).

## 1. Governing equations

### 1.1 The energy equation

Cooling and heating change the internal energy of the gas and nothing else. At fixed density $\rho$ and velocity $\mathbf{v}$, the internal energy density $E_{\rm int} = E - \rho |\mathbf{v}|^2/2 - |\mathbf{B}|^2/2$ obeys

$$
\frac{dE_{\rm int}}{dt} = \mathcal{R}(\rho, E_{\rm int}) + n_{\rm H}\, \Gamma ,
\qquad n_{\rm H} = \frac{X_{\rm H}\, \rho}{m_p} ,
$$

where $\mathcal{R}$ is the net heating rate per volume of the cooling law (negative where the gas cools), $\Gamma$ an optional uniform heating rate per H nucleus, and $X_{\rm H}$ the hydrogen mass fraction the law assumes. The total energy changes by the change of $E_{\rm int}$; the density, the momentum and the magnetic field do not change. Everything is in CGS units.

### 1.2 The cooling laws

A law is an [AbstractCoolingFunction](reference/cooling.qmd#AbstractCoolingFunction): it gives $\mathcal{R}(\rho, E_{\rm int})$ and $X_{\rm H}$. It receives the simulation's equation of state, so a law written in the temperature calls `temperature(eos, rho, eint)`. Two are built in.

[ResampledCooling](reference/cooling.qmd#ResampledCooling) takes the rate from a table, $\mathcal{R} = \rho^2 \Lambda(\rho, e)$ with $e = E_{\rm int}/\rho$. The table that comes with Honghu is Quokka's `CloudyData_UVB=HM2012_resampled.h5`. Quokka computed it with Grackle (Smith et al. 2017) from Grackle's Cloudy data for the Haardt & Madau (2012) ultraviolet background, with photoelectric heating, and resampled it onto a grid in $\rho$ and $e$: 30 densities from $2.3 \times 10^{-34}$ to $2.3 \times 10^{-20}$ g cm$^{-3}$ and 200 specific energies from $2.4 \times 10^{9}$ to $2.0 \times 10^{17}$ erg g$^{-1}$, with $X_{\rm H} = 0.7158$. The table is tabulated in $e$, not $T$, because $e$ is what the conserved variables give: no temperature has to be found by iteration before the rate is looked up.

Honghu carries the table twice, with the same numbers. `read_cooling_table()` reads a CSV copy, gzip-compressed (`data/cooling/CloudyData_UVB=HM2012_resampled.csv.gz`, in the layout of Quokka's `DataTable::CSVReader`), which needs no HDF5 library; `read_table` decompresses any file whose name ends in `.gz` as it reads, and reads a plain `.csv` as it is. Quokka's HDF5 file itself, byte for byte, is `Honghu.COOLING_TABLE_HDF5`; [read_cooling_table](reference/cooling.qmd#read_cooling_table) reads it, or any other table in the layout of Quokka's `DataTable::H5Reader`, once HDF5.jl is loaded, and gives the same table to the last bit:

```julia
using HDF5, Honghu
table = read_cooling_table(Honghu.COOLING_TABLE_HDF5)      # Quokka's own file
table["cooling_rate"] == read_cooling_table()["cooling_rate"]  # true
keys(table.outputs)        # and sound_speed, pressure, entropy, which the CSV leaves out
```

The reader of HDF5 tables is a package extension, so a run that reads no HDF5 file never loads the HDF5 library.

Tables for other gas are made by a script, `data/cooling/resample_grackle_table.jl`, Quokka's `extern/cooling/resample_grackle_cooling_tables.py` in Julia. It downloads Grackle's Cloudy table at redshift 0, with or without self-shielding of the ultraviolet background, and evaluates on the grid in $\rho$ and $e$

$$
\rho^2 \Lambda = n_{\rm H}^2 \left[ \mathcal{H}_{\rm p} - \mathcal{C}_{\rm p} + Z\, (\mathcal{H}_{\rm m} - \mathcal{C}_{\rm m}) \right] + Z\, \Gamma_{\rm pe} - \mathcal{C}_{\rm CMB} ,
$$

with the primordial (p) and metal (m) rates of the Cloudy table, the metallicity $Z$ in Solar units, the photoelectric heating by dust $\Gamma_{\rm pe}$ (Wolfire et al. 2003, eqs. 19 and 20, with $G_0 = 1.7$ and $\phi_{\rm PAH} = 0.5$), which can be left out, and the Compton exchange with the cosmic microwave background $\mathcal{C}_{\rm CMB}$. The temperature is the root of $e = k_B T / [(\gamma - 1)\, \mu(n_{\rm H}, T)\, m_{\rm H}]$, with the Cloudy table's mean molecular weight $\mu$. [How to make one](howto-setup.md#make-a-cooling-table) has the command. As in Quokka, $\mu$ and the electron density do not change with $Z$.

[PowerLawCooling](reference/cooling.qmd#PowerLawCooling) cools at $\mathcal{R} = -n_{\rm H}^2 \Lambda_0 (T/T_0)^{\alpha}$. It is a model, not a fit to any gas. With an ideal gas the isochoric cooling has the closed form

$$
\left(\frac{T}{T_0}\right)^{1-\alpha} = 1 - (1 - \alpha)\, \frac{t}{t_c} ,
\qquad t_c = \frac{\rho\, c_v T_0}{n_{\rm H}^2 \Lambda_0} \qquad (\alpha \neq 1),
$$

which checks a solver ([Cooling test problems](tests-cooling.md#power-law-cooling)).

### 1.3 The temperature and the equation of state

Besides $\Lambda$, the table gives the temperature $T(\rho, e)$ that Grackle assigns to the gas. Through it the table carries the change of the mean molecular weight with ionization, which a gamma-law temperature $T \propto e$ cannot. [TabulatedEOS](reference/hydro.qmd#TabulatedEOS) is a gamma-law gas, $p = (\gamma - 1) E_{\rm int}$, whose temperature is the table's, Quokka's `EOSTabulated`. The hydrodynamics is unchanged; the temperature that is reported, the one the initial conditions set, and the temperature floor of the cooling are the table's. Its heat capacity depends on the temperature, so a simulation with radiation refuses it: the matter-radiation coupling takes $T = E_{\rm int}/(\rho c_v)$ with one $c_v$ per cell.

## 2. Numerical method

### 2.1 Operator splitting

The cooling is applied for half a step before the hydrodynamic advance and half a step after it. It sits inside the gravity kicks and around the user's operator-split sources, before them on the way out and after them on the way back, as Quokka orders its built-in sources (`addStrangSplitSourcesWithBuiltin`). A step is a palindrome:

$$
\text{gravity}\ \tfrac{\Delta t}{2} \;\to\; \text{cooling}\ \tfrac{\Delta t}{2} \;\to\; \text{user}\ \tfrac{\Delta t}{2} \;\to\; \text{advance}\ \Delta t \;\to\; \text{user}\ \tfrac{\Delta t}{2} \;\to\; \text{cooling}\ \tfrac{\Delta t}{2} \;\to\; \text{gravity}\ \tfrac{\Delta t}{2} .
$$

The cooling does not limit the time step, as in Quokka. Each half step integrates the energy equation of §1.1 in every cell, whatever $\Delta t$ is against the cooling time (§2.3). After it the energy is raised to that of the temperature floor (2.7 K by default, by the simulation's equation of state) if it falls below.

### 2.2 Interpolation in the table

Both axes of the table are uniform in Quokka's fast logarithm, the piecewise-linear base-2 logarithm $\mathrm{lg}(x) = 2(y - 1) + n$ for $x = y\, 2^n$ with $y \in [1/2, 1)$. It is exact at powers of two and linear in $x$ on each octave $[2^{n-1}, 2^n)$. The table was sampled at the nodes of this coordinate, so it is read in it: a point $(\rho, e)$ is mapped into the fast-log coordinates, clamped onto the table's edges, and interpolated bilinearly, $\Lambda$ itself and $\mathrm{lg}\, T$, whose inverse gives $T$.

At fixed density the interpolant of $\mathrm{lg}\, T$ is linear in $\mathrm{lg}\, e$ inside each table cell. The inverse $e(\rho, T)$, which the temperature floor and the initial conditions need, is therefore exact: a search over the nodes for the cell, and one division. The table's temperature increases with $e$ at every density node, which [read_cooling_table](reference/cooling.qmd#read_cooling_table) checks, so the inverse exists.

### 2.3 Exact integration of the table

[ExactCooling](reference/cooling.qmd#ExactCooling), the default solver of a table, integrates the energy equation of §1.1 with the interpolated rate exactly, by the idea of Townsend (2009). Write $x = \mathrm{lg}\, e$. At fixed density the interpolated $\Lambda$ is linear in $x$ inside each table cell, and $e$ is linear in $x$ inside each octave, $de/dx = 2^m$ on $[m, m+1]$. On a piece where both hold, the energy equation becomes

$$
\frac{dx}{dt} = p + q\,(x - x_a) ,
\qquad p = \frac{\rho^2 \Lambda(x_a) + n_{\rm H}\Gamma}{\rho\, 2^m} ,
\qquad q = \frac{\rho}{2^m} \frac{d\Lambda}{dx} ,
$$

whose solution is $x - x_a = (p/q)\,(e^{q t} - 1)$, and the time to reach the end $x_b$ of the piece is $t_b = \ln[1 + q (x_b - x_a)/p]/q$. The solver walks from piece to piece in the direction the rate points until the half step is used up. A scalar equation of this kind is monotone, so the walk never turns back: where the rate changes sign inside a piece, the argument of the logarithm is not positive, the energy approaches the root of heating and cooling and never crosses it, and the solver stops there. Cooling stops at the energy of the temperature floor.

The work is the number of pieces crossed: one or two in most steps, and at most the nodes and octaves between the start and the end of the step. There is no tolerance, no substep limit and no failure to converge.

### 2.4 The Heun-Euler pair

[HeunEulerCooling](reference/cooling.qmd#HeunEulerCooling) is Quokka's integrator (`rk_adaptive_integrate`): Heun's method (second-order SSP Runge-Kutta) advances $E_{\rm int}$, and its difference from the forward Euler step estimates the local error. A substep is accepted if

$$
\frac{|E^{\rm Heun} - E^{\rm Euler}|}{\epsilon_{\rm rel}\, E_{\rm int} + \epsilon_{\rm abs}} < 1 ,
$$

with $\epsilon_{\rm rel} = 10^{-4}$ and $\epsilon_{\rm abs}$ one per cent of the energy at the temperature floor, and the next substep is scaled by the error to the power $-1/2$, at most by 20, and less after a rejection. A cell is allowed 2000 substeps; one that needs more keeps the energy it reached and is counted as a failure in `sim.diag.cool_failures`. Two guards are Honghu's: a substep that cools to the floor ends the integration there, and an error estimate that is not finite, from a rate that diverges in the trial step, shrinks the substep instead of setting it to zero. It needs only the rate, so it integrates any law, and it is the default for every law but the table.

### 2.5 Choice of the solver

For the table the exact solver is the default, not Quokka's Heun-Euler pair. Over 480 cells of the table (densities $10^{-30}$ to $10^{-21}$ g cm$^{-3}$, temperatures 10 K to $3 \times 10^8$ K, steps of $10^3$ to $10^7$ yr), the Heun-Euler pair with Quokka's tolerances misses the exact energy by up to $6 \times 10^{-3}$ and runs out of substeps in 28 cells, while the exact solver crosses 20 pieces per cell on average, has no failures, and costs 30 times less ([Cooling test problems](tests-cooling.md#the-two-solvers-over-the-table)). A Heun-Euler pair with tight tolerances converges to the exact solver's energy, which is how its exactness is checked. The Heun-Euler pair remains, to reproduce Quokka's runs and to integrate laws that have no exact solver.

### 2.6 A cooling law of your own

A law is a subtype of [AbstractCoolingFunction](reference/cooling.qmd#AbstractCoolingFunction) with two methods, and runs with the Heun-Euler pair:

```julia
using Honghu
struct LinearCooling <: Honghu.AbstractCoolingFunction
    Lambda0::Float64                      # erg cm^3 s^-1 at T = 1e6 K
end
Honghu.net_heating_rate(f::LinearCooling, eos, rho, eint) =
    -(0.7 * rho / Honghu.CGS.m_p)^2 * f.Lambda0 * Honghu.temperature(eos, rho, eint) / 1e6
Honghu.hydrogen_mass_fraction(::LinearCooling) = 0.7

eos = IdealGas(gamma = 5/3, cv = cv_from_mu(0.6, 5/3))
sim = Simulation(n = (8, 1, 1), xhi = (1e20, 1e20, 1e20), eos = eos,
                 cooling = Cooling(LinearCooling(1e-22)))
set_initial_conditions!((x, y, z) -> (rho = Honghu.CGS.m_p / 0.7, T = 1e6), sim)
run!(sim; tmax = 1e12, verbose = false)
gas_temperature(sim)[1, 1, 1]           # K
```

A solver is a subtype of [AbstractCoolingSolver](reference/cooling.qmd#AbstractCoolingSolver) with one method, `integrate_cooling`, and `supports_cooling` if it integrates only some laws. `test/test_extensions.jl` defines one of each from their docstrings alone and runs a simulation with them.

## 3. Limitations

- A table is for one composition and one radiation field, the same in every cell: the default is for gas of Solar metallicity in the Haardt & Madau (2012) background at redshift 0, in the ionization state Grackle assumes. The script of §1.2 makes one for another metallicity, with self-shielding or without photoelectric heating. The species of the [photochemistry](photochemistry.md) do not enter it, and a simulation refuses cooling with chemistry, whose network carries its own heating and cooling.
- Outside the table the rates and temperatures are those of its edge: there is no extrapolation.
- The cooling does not limit the time step, so where the cooling time is short against the step, the splitting error of §2.1, not the solver, sets the accuracy.
- The heating $\Gamma$ is uniform in space and time.
- [TabulatedEOS](reference/hydro.qmd#TabulatedEOS) does not run with radiation (§1.3).
- Double precision only. A device run ([`on_backend`](reference/simulation.qmd#on_backend)) takes the cooling and [TabulatedEOS](reference/hydro.qmd#TabulatedEOS), whose tables move to the device with them: `cooling_step!` is a cell kernel there, with either solver, and its work counts are a device reduction. The device's `log1p` (in `ExactCooling`) and `^` (in a law such as `PowerLawCooling`) are its own library's and differ from Julia's in the last bit for some arguments. `ExactCooling` turns that into round-off. With `HeunEulerCooling` a last-bit difference in the law can flip the accept test of a substep and change the cell's substep sequence, so the difference is the pair's own error: small for a smooth law, but not bounded by round-off. After 500 steps of a supernova remnant on an AMD MI210 (`test/amdgpu/cooling_gpu.jl`), the table's cooling is the CPU's to the bit with either solver, a power law integrated by the pair is within $5\times10^{-13}$ of each variable's scale and within $2.9\times10^{-11}$ of each cell's internal energy, and with a magnetic field the table's cooling is within $1.3\times10^{-12}$, from `log1p` (the same run without cooling is the CPU's to the bit).

## References

- Haardt, F. & Madau, P. 2012, ApJ, 746, 125
- Smith, B. D., Bryan, G. L., Glover, S. C. O., et al. 2017, MNRAS, 466, 2217
- Townsend, R. H. D. 2009, ApJS, 181, 391
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430
- Wolfire, M. G., McKee, C. F., Hollenbach, D. & Tielens, A. G. G. M. 2003, ApJ, 587, 278
