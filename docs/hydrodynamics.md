# Hydrodynamics

The hydrodynamics module evolves the compressible Euler equations of an ideal gas with a finite-volume method of lines: a reconstruction, a Riemann solver at each face, and a strong-stability-preserving Runge-Kutta integrator. The scheme is Quokka's (Wibking & Krumholz 2022). The functions and types are on the reference page [Hydrodynamics](reference/hydro.qmd), and the test problems on [Hydrodynamics test problems](tests-hydrodynamics.md).

## 1. Governing equations

The conserved variables are the density $\rho$, the momentum density $\rho\mathbf{v}$ and the total energy density $E = E_\mathrm{int} + \rho v^2/2$:

$$\partial_t \rho + \nabla\cdot(\rho\mathbf{v}) = 0,$$

$$\partial_t (\rho\mathbf{v}) + \nabla\cdot(\rho\mathbf{v}\mathbf{v} + P\,\mathbb{I}) = \mathbf{f},$$

$$\partial_t E + \nabla\cdot[(E + P)\mathbf{v}] = \dot{e}.$$

The gas is ideal, $P = (\gamma - 1)E_\mathrm{int}$ with a constant $\gamma$, and its temperature is $T = E_\mathrm{int}/(\rho c_v)$. The force density $\mathbf{f}$ and the heating rate $\dot{e}$ come from the other modules: radiation, gravity, and user source terms. They are added by operator splitting ([Overview of the methods](overview.md)), so the hydrodynamic step itself solves the equations with $\mathbf{f} = 0$ and $\dot{e} = 0$.

Passive scalars, such as the species of a chemical network, are carried as mass densities $\rho X_s$:

$$\partial_t(\rho X_s) + \nabla\cdot(\rho X_s\mathbf{v}) = 0.$$

## 2. Numerical method

### 2.1 Finite volumes and the method of lines

Each cell holds the average $U_{ijk}$ of the conserved variables. Space and time are separated by the method of lines:

$$\frac{\mathrm{d}U_{ijk}}{\mathrm{d}t} = L(U)_{ijk} = -\sum_{d} \frac{F_{d,+1/2} - F_{d,-1/2}}{\Delta x_d},$$

with $F_{d,\pm1/2}$ the flux through the two faces of the cell along direction $d$. The scheme is unsplit: every stage sums the fluxes of all directions. A direction with one cell is inactive and skipped, so a 1D or 2D problem costs what it should.

### 2.2 Reconstruction

The flux at a face needs a state on each side. It is reconstructed from the cell averages of the primitive variables $(\rho, \mathbf{v}, P)$:

- PCM: piecewise constant, first order.
- PLM: piecewise linear with a TVD slope limiter, second order in smooth regions. The limiters are minmod, van Leer, monotonised central (the default) and Sweby's generalised minmod.
- PPM: piecewise parabolic (Colella & Woodward 1984), the default. The face values are clamped to the range of the neighbouring averages, and at a local extremum the parabola falls back to a limited line, as in Athena++ and Quokka (Mignone 2014). It is third order on smooth data away from extrema.

Shock flattening (Miller & Colella 2002), as Quokka applies it, can follow the reconstruction. A cell in a converging flow across a strong, steep pressure jump moves its two face states toward its average, by a coefficient between 1 (no change) and 0 (first order) set by the steepness and the strength of the jump in each direction. It damps the oscillations that PLM and PPM leave behind strong shocks.

### 2.3 Riemann solvers

- HLLC (the default) has three waves: the two acoustic waves and the contact, so a material interface stays sharp. It uses the wave speeds of Batten et al. (1997), the nonlinear wave-speed correction of Rider (1999), which damps oscillations behind slow shocks, and the carbuncle cure and low-dissipation pressure of Minoshima & Miyoshi (2021).
- LLF (local Lax-Friedrichs, or Rusanov) has one wave at the fastest signal speed $|u| + c_s$. It is the most diffusive and the most robust, and the useful control in a comparison.

### 2.4 Time integration

The stages are strong-stability-preserving Runge-Kutta updates in the Shu-Osher form,

$$U^{(k)} = a_k U^n + b_k U^{(k-1)} + c_k\,\Delta t\,L(U^{(k-1)}),$$

with forward Euler (first order), SSPRK2 (Heun's method, second order, the default) or SSPRK3 (Shu & Osher 1988, third order). SSPRK2 is the default, as in Quokka, because the operator splitting with radiation and sources limits the order of the whole step. No stage copies the state: $U^n$ stays in its array while the stages before the last are written to a spare one, and the last reads both and writes $U^{n+1}$ over $U^n$. The time step is

$$\Delta t = C \Big/ \max_\mathrm{cells} \sum_d \frac{|v_d| + c_s}{\Delta x_d},$$

with the Courant number $C = 0.3D$ by default, $D$ the number of active directions: 0.9 in 3D, 0.6 in 2D and 0.3 in 1D. That is for cubic cells; on others it is $C = 0.3\,\sum_d\Delta x_d^{-1}/\max_d\Delta x_d^{-1}$, the same 0.3 in the direction of the smallest cells in gas at rest. $C$ bounds a sum over directions, so $0.3D$ is 0.3 per direction where the gas is slow. Quokka's step, $C\,\Delta x/(|\mathbf v| + c_s)$, takes one signal speed, and its 0.3 is the same step in gas at rest. With a Boris correction the step takes one signal speed too, and its default is $0.9/D$ ([Boris correction](boris.md)).

The default follows $D$ because a wave along an axis puts the whole Courant number on one direction, where PPM with SSP-RK2 is unstable at 0.9. The RMS $L_1$ error of a sound wave after one period, over its amplitude of $10^{-6}$ ([`linear_wave`](reference/problems.qmd#linear_wave) in 1D, HLLC; `docs/make_figures.jl courant`):

| scheme | $C$ | 32 cells | 64 cells | 128 cells |
|:---|---:|---:|---:|---:|
| PPM, SSP-RK2 | 0.3 | $7.4\times10^{-2}$ | $2.0\times10^{-2}$ | $5.7\times10^{-3}$ |
| PPM, SSP-RK2 | 0.6 | $1.1\times10^{-1}$ | $5.7\times10^{-2}$ | $2.9\times10^{-2}$ |
| PPM, SSP-RK2 | 0.9 | $3.4\times10^{-1}$ | 430 | $6.6\times10^{4}$ |
| PLM, SSP-RK2 | 0.9 | $1.5\times10^{-1}$ | $1.0\times10^{-1}$ | $5.1\times10^{-2}$ |
| PPM, SSP-RK3 | 0.9 | $3.6\times10^{-2}$ | $7.9\times10^{-3}$ | $3.2\times10^{-3}$ |

In 3D a wave oblique to the grid stays bounded at 0.9, but PPM with SSP-RK2 loses its second order there: at $n = 128$ the error of the sound wave is 4.8 times that at 0.4 ([Linear sound wave in 3D](tests-hydrodynamics.md#linear-sound-wave-in-3d)), and a wave in gas that moves along an axis at up to Mach 100, where that direction carries 0.88, does not grow over 1000 steps, with MHD either (`notes/cfl-sweep/axis.jl` and `axis_mhd.jl`; the suite checks 500 steps). SSP-RK3 or `cfl = 0.4` buys the accuracy back.

### 2.5 Positivity

After every stage the state is projected onto the admissible set. A cell whose density falls below a floor is reset to the floor density at rest with the floor pressure, and a cell whose internal energy falls below the floor keeps its momentum and has only its thermal energy raised. A cell reset to the floor density keeps the mass fraction of each passive scalar, so that its composition survives the reset. Every repair is counted, and the test problems require zero repairs.

### 2.6 Boundaries

Ghost cells around the grid hold the boundary conditions: periodic, outflow (a copy of the adjacent interior cell), reflecting (the normal momentum reversed), a fixed state, or a user function.

### 2.7 Dual energy

In cold gas in fast bulk motion, or in a strong field, the internal energy $E - \rho v^2/2 - b^2/2$ is a small difference of large numbers. The truncation error of $E$ then appears as heat, or as a negative pressure that a floor has to repair. [`DualEnergy`](reference/hydro.qmd#DualEnergy), off by default, evolves a second thermal variable beside $E$, the modified entropy density of Ryu et al. (1993),

$$S = \frac{P}{\rho^{\gamma - 1}}, \qquad \frac{\partial S}{\partial t} + \nabla\cdot(S\mathbf v) = 0 \quad\text{away from shocks.}$$

Its flux is the mass flux times the upwind $K = S/\rho = P/\rho^{\gamma}$, reconstructed as the gas is (without shock flattening), so gas of one entropy keeps it to round-off. In every Runge-Kutta stage each cell takes its internal energy $e$ from one of the two:

- from $E$, if $e_E = E - \rho v^2/2 - b^2/2 > \eta\,\max E$, the maximum over the cell and its face neighbours at the start of the stage, whose fluxes the stage took; $S$ is then reset from $e_E$, so that shocks heat the entropy;
- from $S$ otherwise, and $E$ is rewritten as $S\rho^{\gamma-1}/(\gamma-1) + \rho v^2/2 + b^2/2$.

A source, a floor or a boundary changes $E$ alone. Before $S$ is advected again it is reset from $E$ in every cell where the two internal energies differ by more than the round-off of $E$.

Two choices differ from Quokka's method, which advects $e$ with the source $-P\,\nabla\cdot\mathbf v$ and compares $e_E$ with $10^{-3}$ of the cell's own $E$ (after Li et al. 2008). The entropy needs no source term, so compression is exact. The neighbours in the test are those of Enzo (Bryan et al. 2014): the error a cell receives through a face scales with the energy across it, so a cold cell beside an energetic one takes that error for heat if only its own energy is asked. In [cold gas that runs into itself](tests-hydrodynamics.md#cold-compression) at Mach 1000 Quokka's method, run on Honghu's fluxes and reconstruction, leaves 4 to 8 cells more than 10% wrong, one by a factor of 2300, and `DualEnergy` none. $\eta = 0.01$ is the default because $3\times10^{-3}$ still leaves wrong cells at 64 and 128 cells.

What it costs:

- Energy is not conserved exactly: a rewritten cell drops the error it would have held as heat, and with it the first of the heating at a strong shock that runs into cold gas. A [Sedov blast](tests-hydrodynamics.md#cold-compression) loses 1.1% of its energy at $32^3$, 2.0% at $64^3$ and 3.5% at $128^3$: the loss grows with the resolution, because every shell the shock crosses takes a part of what is left, so refine the grid with a smaller $\eta$ if the energy matters. With $\eta = 3\times10^{-3}$ it is 0.13% at $128^3$. Mass, momentum and magnetic flux are conserved as before.
- Heat that stays below $\eta$ of the total energy is dropped: that of a weak shock in gas in fast bulk motion and, with MHD at a plasma $\beta$ below about $2\eta/3 = 0.007$ ($\gamma = 5/3$), that of reconnection and any other numerical dissipation of the field.
- Sources that change the internal energy by less than the round-off of $E$ (eight units of it) in a step are dropped too. At Mach $M$ that is about $10^{-15}M^2$ of the internal energy in double precision, or 0.1% at Mach $10^6$, and $5\times10^{-7}M^2$ in single, or 1% at Mach 130: slow cooling or heating of cold gas needs double precision.
- $E$ is still what the state holds, so an internal energy below the round-off of $E$, a Mach number above about $10^7$ in double precision and $10^3$ in single, is out of reach.

$\eta = 0.01$ covers part of the range. In the same test at Mach 300 and above every cell is right; at Mach 100 4 to 10 cells are more than 10% wrong, by up to a factor of 17, where the total energy alone gets most cells wrong and needs floors; at Mach 30 and below it changes little ([table](tests-hydrodynamics.md#cold-compression)). There the error that a slow cell receives from its neighbours is above 1% of their energy. $\eta = 0.1$ removes it at Mach 100, but takes 70% of the energy of a $32^3$ Sedov blast and 91% at $64^3$, so it suits flows without strong shocks only.

A Runge-Kutta stage can take more entropy out of a cell beside a shock than it holds. The cell then gets the entropy per unit mass it had at the start of the step. A negative density is not repaired here: the floors do that, and count it.

## 3. Turbulence driving

`turbulence = TurbulentDriving(...)` adds a stochastic acceleration $\mathbf a(\mathbf x, t)$ that stirs the gas towards a target velocity dispersion $\sigma_v$: the force density is $\mathbf f = \rho(\mathbf a - \bar{\mathbf a})$, and the energy gains $\mathbf f\cdot\mathbf v$, so the internal energy is untouched. The method is that of Federrath et al. (2010) as TurbGen implements it (Federrath et al. 2022), which Quokka, FLASH and AREPO run; AthenaK's driver sums Ornstein-Uhlenbeck modes the same way. It was chosen because a sum of Fourier modes is periodic on the box by construction and needs no FFT, and because its Ornstein-Uhlenbeck process correlates the forcing over a turnover time, where white-noise forcing (Alvelius 1999) changes it every step and makes the energy injected depend on the step. The pattern is TurbGen's to round-off: with the same seed and parameters a Honghu run and a Quokka run drive their gas with the same field ([Hydrodynamics test problems](tests-hydrodynamics.md#driven-turbulence)). The reference entry is [`TurbulentDriving`](reference/hydro.qmd#TurbulentDriving).

### 3.1 The field

The acceleration is a sum over the wavevectors $\mathbf k$ of a shell $k_\mathrm{min} \le |\mathbf k| L/2\pi \le k_\mathrm{max}$, $L$ the box's length along $x$:

$$\mathbf a(\mathbf x, t) = \mathbf F \circ \sum_{\mathbf k} 2 N_\zeta A(k)\,\big[\mathbf a_{\mathbf k}(t)\cos(\mathbf k\cdot\mathbf x) - \mathbf b_{\mathbf k}(t)\sin(\mathbf k\cdot\mathbf x)\big],$$

with $\mathbf F$ an amplitude factor per direction. $A(k)$ is the spectrum: flat (`:band`), the paraboloid $A^2 = 1 - 4(k - k_c)^2/(k_\mathrm{max} - k_\mathrm{min})^2$ about the shell's middle $k_c$ (`:paraboloid`, the default), or a power law, $A^2 \propto k^{\alpha}$, for which the modes are sampled on $2^{N_d}\lceil k^{\beta}\rceil$ random directions per integer shell rather than on every lattice point (`:power_law`). A factor $(k_c/k)^{(N_d - 1)/2}$ makes $A^2$ the power per shell in $N_d$ dimensions. The coefficients are the projection of an Ornstein-Uhlenbeck vector $\mathbf u_{\mathbf k} = \mathbf u^r_{\mathbf k} + i\mathbf u^i_{\mathbf k}$ (Federrath et al. 2010, eq. 6),

$$\mathbf a_{\mathbf k} = \zeta\,(\mathbf u^r_{\mathbf k} - \hat{\mathbf k}\,\hat{\mathbf k}\cdot\mathbf u^r_{\mathbf k}) + (1 - \zeta)\,\hat{\mathbf k}\,\hat{\mathbf k}\cdot\mathbf u^r_{\mathbf k},$$

and $\mathbf b_{\mathbf k}$ the same of $\mathbf u^i_{\mathbf k}$: $\zeta = 1$ (`solenoidal_weight`) drives a divergence-free field, $\zeta = 0$ a curl-free one, and $\zeta = 1/2$ the natural mixture. $N_\zeta = \sqrt{3/N_d}\,\sqrt3/\sqrt{1 - 2\zeta + N_d\zeta^2}$ keeps the rms of the field independent of $\zeta$ (their eq. 9). The limits $\zeta = 1$ and 0 are exact while the amplitude factors $F_d$ of the directions are equal; `auto_amplitude` adjusts each to the dispersion of its own direction, as TurbGen does, and where they differ some of the other part is mixed in. `auto_amplitude = false` keeps them equal.

### 3.2 The Ornstein-Uhlenbeck process

Each component of $\mathbf u_{\mathbf k}$ follows an Ornstein-Uhlenbeck process with the turnover time $t_\mathrm{turb} = L/(k_\mathrm{driv}\sigma_v)$ as its correlation time, advanced in steps of $\Delta t_p = t_\mathrm{turb}/N_p$ (Federrath et al. 2010, eq. 4):

$$u_{n+1} = f\,u_n + \sigma\sqrt{1 - f^2}\,z_n, \qquad f = e^{-\Delta t_p/t_\mathrm{turb}},$$

with $z_n$ a unit Gaussian and $\sigma = \sqrt{\epsilon/t_\mathrm{turb}}$ its standard deviation, $\epsilon = (0.15\,\sigma_v)^3/L$ the energy injection rate. The pattern is constant between updates, $N_p$ = `updates_per_turnover` of them per turnover. With `auto_amplitude`, from $0.1\,t_\mathrm{turb}$ on, each update moves $F_d$ towards the value that would give the measured dispersion $\sigma_d$ the target, $F_d^\mathrm{new} = F_d\,\bigl(\sigma_v/(\sqrt{N_d}\,\sigma_d)\bigr)^{3/2}$, over a time $t_\mathrm{turb}(F_d^\mathrm{new}/F_d)^{1/2}$, which keeps it from overshooting. The dispersion measured is weighted by volume, by default, or by mass; the mass-weighted one is low in supersonic turbulence, whose dense post-shock gas is slow, so driving it to the target overdrives the flow.

### 3.3 In the step

The driving is a Strang-split source, applied for $\Delta t/2$ before the advance and $\Delta t/2$ after it, after the cooling on the way out and before it on the way back, as Quokka orders them ([Overview of the methods](overview.md#the-structure-of-a-step)). Each call kicks every cell with $\mathbf a - \bar{\mathbf a}$ through the same update as a gravity kick, so that with a Boris correction the impulse goes to $(\rho + \rho_A)\mathbf v$ ([Boris correction](boris.md)). The forcing has zero mean, but the momentum it gives, $\sum\rho\mathbf a$, does not when the density correlates with it; in strongly compressible turbulence that builds a bulk flow. With `remove_mean_flow`, the default, $\bar{\mathbf a} = \sum w\mathbf a/\sum w$, $w = \rho$ or $\rho^2/(\rho + \rho_A)$ with a Boris correction, so that the forcing adds no momentum, to round-off; without it, $\bar{\mathbf a} = 0$ and the net momentum is kept in `bias` and warned of past 10% of the dispersion, as in Quokka. A component of the dispersion that is zero or round-off, along a direction the forcing does not move the gas in, leaves its amplitude as it is.

The pattern is held constant over a step's two calls unless one falls due between them, so a new pattern starts at the first call at or after its time, up to one step late: the splitting is second order in $\Delta t$ while a pattern lasts, and first order across the changes of pattern.

The time step counts the speed the driving adds within it. With $S$ the largest sum over directions of the signal speeds over $\Delta x_d$, and $A$ the largest $\sum_d|a_d|/\Delta x_d$ of the pattern, the step is the root of

$$(S + A\,\Delta t)\,\Delta t = C,$$

which is close to the Courant step $C/S$ once the gas moves at the target dispersion, and shorter for gas at rest under strong driving, which would otherwise take its first steps far above $C$. Quokka has no such limit. $A$ is one maximum over the grid per pattern.

The mode sum costs 33 flops per mode and cell, and a shell from $k = 2$ to 3 has 96 modes. It is evaluated once per pattern into an array of three values per cell; a source call between patterns is a sum over the cells and a kick. Quokka evaluates the sum in every call, two per step. The sin and cos of each mode along each direction are tabulated once, as in Quokka, so the sum needs no transcendental function.

## 4. Limitations

- Ideal gas with constant $\gamma$: HLLC uses $\gamma$ as a scalar, so it does not suit a general equation of state.
- Without [`DualEnergy`](#dual-energy), the default, the internal energy is $E - \rho v^2/2$, so in a highly supersonic flow it holds the truncation error of the kinetic energy.
- No first-order flux correction, which Quokka has; a cell that a high-order stage leaves inadmissible is floored instead.
- Turbulence driving far above Mach 2 is not robust, whatever the time step. In a $32^3$ box driven from rest with the natural mix at $\gamma = 1.001$, starting with `amplitude = 1` and run for up to two turnover times, the default scheme needs no floor repair at Mach 2 with the default Courant number of 0.9, nor at Mach 3 with `cfl = 0.4` (9 repairs at 0.9). At Mach 5 to 50 every run, with PPM or PLM and at 0.4 or 0.9, needed 100 floor repairs or more or became non-finite. Check `nrepaired(sim)`.
- A uniform Cartesian grid on one shared-memory node: no adaptive mesh refinement and no MPI.

## References

- Alvelius, K. 1999, Phys. Fluids, 11, 1880.
- Batten, P., Clarke, N., Lambert, C. & Causon, D. M. 1997, SIAM J. Sci. Comput., 18, 1553.
- Bryan, G. L., Norman, M. L., O'Shea, B. W., et al. 2014, ApJS, 211, 19.
- Colella, P. & Woodward, P. R. 1984, J. Comput. Phys., 54, 174.
- Federrath, C., Klessen, R. S., Iapichino, L. & Beattie, J. R. 2022, TurbGen: Turbulence generator, Astrophysics Source Code Library, ascl:2204.001.
- Federrath, C., Roman-Duval, J., Klessen, R. S., Schmidt, W. & Mac Low, M.-M. 2010, A&A, 512, A81.
- Li, S., Li, H. & Cen, R. 2008, ApJS, 174, 1.
- Mignone, A. 2014, J. Comput. Phys., 270, 784.
- Miller, G. H. & Colella, P. 2002, J. Comput. Phys., 183, 26.
- Minoshima, T. & Miyoshi, T. 2021, J. Comput. Phys., 446, 110639.
- Rider, W. J. 1999, Comput. Fluids, 28, 741.
- Ryu, D., Ostriker, J. P., Kang, H. & Cen, R. 1993, ApJ, 414, 1.
- Shu, C.-W. & Osher, S. 1988, J. Comput. Phys., 77, 439.
- Toro, E. F. 2009, Riemann Solvers and Numerical Methods for Fluid Dynamics (Springer).
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
