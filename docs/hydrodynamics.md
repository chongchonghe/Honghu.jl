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

with forward Euler (first order), SSPRK2 (Heun's method, second order, the default) or SSPRK3 (Shu & Osher 1988, third order). SSPRK2 is the default, as in Quokka, because the operator splitting with radiation and sources limits the order of the whole step. The time step is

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

## 3. Limitations

- Ideal gas with constant $\gamma$: HLLC uses $\gamma$ as a scalar, so it does not suit a general equation of state.
- No dual energy: the internal energy is $E - \rho v^2/2$, so in a highly supersonic flow it is known only to the round-off of the kinetic energy.
- No first-order flux correction, which Quokka has; a cell that a high-order stage leaves inadmissible is floored instead.
- A uniform Cartesian grid on one shared-memory node: no adaptive mesh refinement and no MPI.

## References

- Batten, P., Clarke, N., Lambert, C. & Causon, D. M. 1997, SIAM J. Sci. Comput., 18, 1553.
- Colella, P. & Woodward, P. R. 1984, J. Comput. Phys., 54, 174.
- Mignone, A. 2014, J. Comput. Phys., 270, 784.
- Miller, G. H. & Colella, P. 2002, J. Comput. Phys., 183, 26.
- Minoshima, T. & Miyoshi, T. 2021, J. Comput. Phys., 446, 110639.
- Rider, W. J. 1999, Comput. Fluids, 28, 741.
- Shu, C.-W. & Osher, S. 1988, J. Comput. Phys., 77, 439.
- Toro, E. F. 2009, Riemann Solvers and Numerical Methods for Fluid Dynamics (Springer).
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
