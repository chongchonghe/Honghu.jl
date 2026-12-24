# Self-gravity

The self-gravity module adds the gravity of the gas to the momentum and energy equations: it solves the Poisson equation for the potential on the simulation's grid, by geometric multigrid, with periodic, fixed or isolated boundaries, and kicks the gas by $-\rho\nabla\phi$ for half a step before and after the rest of the step. A uniform external field $\mathbf g_{\rm ext}$, for a stratified atmosphere or a disc seen locally, is kicked in the same places by the same update, alone or added to $-\nabla\phi$. The solve and the kick follow Quokka (Wibking & Krumholz 2022), whose boundary rule, open-boundary solver and kick it transliterates; the placement of the kick differs. The functions and types are documented on the reference page [Self-gravity](reference/gravity.qmd). Its test problems and what the unit tests check are on [Self-gravity test problems](tests-gravity.md).

## 1. Governing equations

$$\nabla^2\phi = 4\pi G\rho, \qquad \frac{\partial(\rho\mathbf u)}{\partial t} + \dots = -\rho\nabla\phi, \qquad \frac{\partial E}{\partial t} + \dots = -\rho\mathbf u\cdot\nabla\phi .$$

$G$ is given in the simulation's units. With a uniform external field $\mathbf g_{\rm ext}$ the acceleration is $\mathbf g = -\nabla\phi + \mathbf g_{\rm ext}$, in both the momentum and the energy equation; without self-gravity it is $\mathbf g_{\rm ext}$ alone. Three boundary conditions, chosen from the hydrodynamic boundaries as Quokka chooses them:

- Periodic: if every active direction is periodic, the source is $4\pi G(\rho - \bar\rho)$ and $\phi$ has zero mean.
- Mixed: if some are, $\phi$ is periodic in those and $\phi = 0$ on the faces of the others.
- Isolated: if none is, $\phi$ is the potential of the gas in the box alone: $\phi = \mathcal G * 4\pi G\rho$ with the free-space Green's function $\mathcal G = -1/(4\pi r)$. In 2D the box is a section of infinite cylinders, $\mathcal G = \ln r/(2\pi)$, and in 1D of infinite slabs, $\mathcal G = |x|/2$; there $\phi$ grows at infinity, and its constant is the one of these $\mathcal G$.

## 2. Numerical method

### 2.1 Discretisation

$\phi$ is cell-centred on the hydrodynamic grid, and the Laplacian is the $(2D+1)$-point one over the active directions,

$$(L\phi)_i = \sum_d \frac{\phi_{i+e_d} - 2\phi_i + \phi_{i-e_d}}{\Delta x_d^2} .$$

On a face with $\phi = \phi_b$ the ghost cell is the polynomial through $\phi_b$ at the face and the first $p - 1$ cells inward, evaluated one cell outward, AMReX's `maxorder` $= p$: $\phi_g = 2\phi_b - \phi_1$ for $p = 2$, and $\frac{8}{3}\phi_b - 2\phi_1 + \frac13\phi_2$ for $p = 3$, the default. The scheme is second order for every $p$.

### 2.2 Multigrid

Geometric multigrid in correction form, as AMReX's MLMG on one level: the residual of $\phi$ is computed with the real boundary values, and a V-cycle solves for the correction with homogeneous ones. Each level smooths with two red-black Gauss-Seidel sweeps before and after the coarse correction, restricts the residual by averaging the $2^D$ children and prolongs the correction linearly, and the coarsest level is solved by BiCGStab to $10^{-4}$. Every active direction is coarsened by two while all of them are even and at least 4, so a size with a factor $2^k$ coarsens $k$ times and the rest is the bottom. The solve stops when $\|r\|_\infty \le \max(\epsilon_a, \epsilon_r\|f\|_\infty)$, with Quokka's $\epsilon_r = 10^{-5}$ and $\epsilon_a = 10^{-5}\,|\min f|$, $f$ the right-hand side solved (the initial residual $r_0$ takes the place of $f$ only when $f = 0$). AMReX's rule is $\epsilon_r\max(\|f\|_\infty, \|r_0\|_\infty)$: with boundary values, as in the second solve of James's method, a cold start's $r_0$ holds them over $\Delta x^2$, 1313 times $\|f\|_\infty$ for a uniform sphere on $128^3$, so the target loosens as the grid is refined, and at $\epsilon_r = 10^{-5}$ the solver's error in $g$ was 158% of the truncation error at $128^3$; relative to the source it is at most 0.2% at every resolution, for two to four more V-cycles ([Cost of a solve](tests-gravity.md#cost-of-a-solve)). The target is never below the residual's own round-off, $8\epsilon\,\|\phi\|_\infty\,2\sum_d\Delta x_d^{-2}$, which with boundary values scales with $\phi$ rather than $f$. On a periodic box $f$ is $4\pi G(\rho - \bar\rho)$; Quokka takes the minimum of $4\pi G\rho$ there too, which for a density perturbation of $10^{-4}$ allows a residual of a tenth of the right-hand side. On a device the bottom level is solved on the host, its right-hand side copied over and the answer back: BiCGStab is all reductions, each a wait for the device.

### 2.3 Isolated boundaries: James's method

Let $\phi_1$ solve $L\phi_1 = f$ with $\phi_1 = 0$ on the boundary $\partial\Omega$. Green's second identity, with $\phi_1 = 0$ on $\partial\Omega$, gives at any point outside $\Omega$

$$\phi(\mathbf x) = \oint_{\partial\Omega}\mathcal G(\mathbf x - \mathbf x')\,\frac{\partial\phi_1}{\partial n'}\,dS' :$$

the outward normal derivative of $\phi_1$ is a surface charge that screens the source from the outside (James 1977). The method, as AMReX's `OpenBCSolver`:

1. Solve for $\phi_1$ ($p = 4$), and take $\partial\phi_1/\partial n$ on each face cell.
2. In 3D, group the face cells into blocks of $b\times b$ ($b = 8$) and expand each block's charge in moments up to order 7 about its centre.
3. Evaluate the potential of all blocks at nodes $b$ cells apart on the boundary of a domain enlarged by $2b$ cells on each side, where every block is at least $2b$ cells away, and interpolate it to the face centres by 8-point Lagrange polynomials.
4. Solve $L\phi = f$ on the enlarged domain, $f = 0$ outside $\Omega$, with those boundary values ($p = 4$).

In 2D the boundary values are summed directly from every face charge, without moments or interpolation. In 1D the 3-point Laplacian's discrete Green's function is exactly $|x|/2$ at cell-centre separations, so the boundary values of the isolated discrete solution are two exact sums, and step 4 on $\Omega$ itself is the whole method. The cost in 3D is about $1 + (1 + 32/n)^3$ multigrid solves, 4.4 at $n = 64$.

### 2.4 The kick and the time step

$\mathbf g = -\nabla\phi + \mathbf g_{\rm ext}$, with $\nabla\phi$ by central differences, and over $\Delta t$ the kick is

$$\rho\mathbf u \leftarrow \rho\mathbf u + \Delta t\,\rho\,\mathbf g, \qquad E \leftarrow E + \Delta(\tfrac12\rho u^2),$$

Quokka's `applyPoissonGravityAtLevel`. It changes neither $\rho$ nor the internal energy, nor, with MHD, the field. Quokka has no built-in uniform field; its problems with an external one (`TallBoxSf`) kick it in `addStrangSplitSources` by the same update. Gravitating particles feel $\mathbf g_{\rm ext}$ too. A step is

$$K_{\Delta t/2}\;S^{\rm user}_{\Delta t/2}\;A_{\Delta t}\;S^{\rm user}_{\Delta t/2}\;K_{\Delta t/2},$$

$A$ the advance of hydrodynamics and radiation and $S^{\rm user}$ the `strang_sources`, a palindrome and so second order. The kicks change no density, so the potential of the closing kick of one step is the potential of the opening kick of the next: the solver keeps the density it solved for and solves again only when the density differs, so a step costs one solve. By default (`warm_start = :auto`) a solve starts from the previous potential, unless the simulation has gravitating particles, where it starts from zero ([Particles](particles.md), §2.2).

Quokka solves once after the advance and kicks a full step, $K_{\Delta t}(\phi^{n+1})\,A_{\Delta t}$. Since $K_{\Delta t} = K_{\Delta t/2}K_{\Delta t/2}$ for a fixed density,

$$(K A)^N = K_{\Delta t/2}\,\big(K_{\Delta t/2} A K_{\Delta t/2}\big)^{N-1} K_{\Delta t/2}\,A :$$

Quokka's sequence is the Strang one without its first half-kick and with an extra one at the end. The two differ by $O(\Delta t)$ at the end of a run, a difference that does not accumulate.

## 3. Limitations

- On a GPU (`on_backend`, [Performance](performance.md#on-a-gpu)) every part of the solve but the bottom level's is a cell kernel: the levels, the smoother, the restriction and prolongation, the ghost layers, James's moments, node potentials and interpolation, and the kicks; the bottom level is solved on the host, as in [Multigrid](#multigrid). The norms of the stopping test and the mean of a periodic right-hand side are the device's own reductions, which add in an order of their own, so the potential agrees with the CPU's to the solver's tolerance rather than to the bit, and the number of V-cycles may differ (in every run measured it was the same). Gravitating particles run there too, their deposit and kicks as kernels over the particles ([Particles](particles.md#limitations)).
- Sizes: a grid without a factor $2^k$ in $n$ has a large bottom level and solves slowly; isolated 3D needs every $n$ to be a multiple of 8.
- Hydrostatic equilibrium is not kept exactly. The kick and the pressure gradient of the Godunov scheme balance only to the truncation error, and the gas at rest develops a spurious flow that converges at second order ([Isothermal atmosphere](tests-gravity.md#isothermal-atmosphere)). With PPM, HLLC and SSP-RK2 together, a stratified atmosphere instead grows a flow of Mach numbers up to 0.03 that does not converge; SSP-RK3 or PLM remove it.
- The external field is uniform; a field that varies in space or time uses a `strang_sources` hook.
- No gravitational time-step limit. The Courant condition keeps the step below the free-fall time where the grid resolves the Jeans length ($\Delta t/t_\mathrm{ff} \lesssim 3.3\,C\,\Delta x/\lambda_J$), but a gas whose Jeans length is not resolved, such as a nearly pressureless one, can take a longer step, and such a run passes its own step to `step!`. Particles are in their own guide, [Particles](particles.md).

## References

- Hockney, R. W. & Eastwood, J. W. 1988, Computer Simulation Using Particles (Bristol: Hilger).
- James, R. A. 1977, J. Comput. Phys., 25, 71.
- Trottenberg, U., Oosterlee, C. W. & Schuller, A. 2001, Multigrid (Academic Press).
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
- AMReX, `Src/LinearSolvers/OpenBC/` and `Src/LinearSolvers/MLMG/`; Quokka, `src/simulation.hpp` (`calculateGpotAllLevels`) and `src/QuokkaSimulation.hpp` (`applyPoissonGravityAtLevel`).
