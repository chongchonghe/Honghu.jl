# Self-gravity

The self-gravity module adds the gravity of the gas to the momentum and energy equations: it solves the Poisson equation for the potential on the simulation's grid, by geometric multigrid, with periodic, fixed or isolated boundaries, and kicks the gas by $-\rho\nabla\phi$ for half a step before and after the rest of the step. The solve and the kick follow Quokka (Wibking & Krumholz 2022), whose boundary rule, open-boundary solver and kick it transliterates; the placement of the kick differs. The functions and types are documented on the reference page [Self-gravity](reference/gravity.qmd).

## 1. Governing equations

$$\nabla^2\phi = 4\pi G\rho, \qquad \frac{\partial(\rho\mathbf u)}{\partial t} + \dots = -\rho\nabla\phi, \qquad \frac{\partial E}{\partial t} + \dots = -\rho\mathbf u\cdot\nabla\phi .$$

$G$ is given in the simulation's units. Three boundary conditions, chosen from the hydrodynamic boundaries as Quokka chooses them:

- **Periodic.** If every active direction is periodic, the source is $4\pi G(\rho - \bar\rho)$ and $\phi$ has zero mean.
- **Mixed.** If some are, $\phi$ is periodic in those and $\phi = 0$ on the faces of the others.
- **Isolated.** If none is, $\phi$ is the potential of the gas in the box alone: $\phi = \mathcal G * 4\pi G\rho$ with the free-space Green's function $\mathcal G = -1/(4\pi r)$. In 2D the box is a section of infinite cylinders, $\mathcal G = \ln r/(2\pi)$, and in 1D of infinite slabs, $\mathcal G = |x|/2$; there $\phi$ grows at infinity, and its constant is the one of these $\mathcal G$.

## 2. Numerical method

### 2.1 Discretisation

$\phi$ is cell-centred on the hydrodynamic grid, and the Laplacian is the $(2D+1)$-point one over the active directions,

$$(L\phi)_i = \sum_d \frac{\phi_{i+e_d} - 2\phi_i + \phi_{i-e_d}}{\Delta x_d^2} .$$

On a face with $\phi = \phi_b$ the ghost cell is the polynomial through $\phi_b$ at the face and the first $p - 1$ cells inward, evaluated one cell outward, AMReX's `maxorder` $= p$: $\phi_g = 2\phi_b - \phi_1$ for $p = 2$, and $\frac{8}{3}\phi_b - 2\phi_1 + \frac13\phi_2$ for $p = 3$, the default. The scheme is second order for every $p$.

### 2.2 Multigrid

Geometric multigrid in correction form, as AMReX's MLMG on one level: the residual of $\phi$ is computed with the real boundary values, and a V-cycle solves for the correction with homogeneous ones. Each level smooths with two red-black Gauss-Seidel sweeps before and after the coarse correction, restricts the residual by averaging the $2^D$ children and prolongs the correction linearly, and the coarsest level is solved by BiCGStab to $10^{-4}$. Every active direction is coarsened by two while all of them are even and at least 4, so a size with a factor $2^k$ coarsens $k$ times and the rest is the bottom. The solve stops when $\|r\|_\infty \le \max(\epsilon_a, \epsilon_r\max(\|f\|_\infty, \|r_0\|_\infty))$, AMReX's rule, with Quokka's $\epsilon_r = 10^{-5}$ and $\epsilon_a = 10^{-5}\,|\min f|$, $f$ the right-hand side solved. On a periodic box that is $4\pi G(\rho - \bar\rho)$; Quokka takes the minimum of $4\pi G\rho$ there too, which for a density perturbation of $10^{-4}$ allows a residual of a tenth of the right-hand side.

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

$\mathbf g = -\nabla\phi$ by central differences, and over $\Delta t$ the kick is

$$\rho\mathbf u \leftarrow \rho\mathbf u + \Delta t\,\rho\,\mathbf g, \qquad E \leftarrow E + \Delta(\tfrac12\rho u^2),$$

Quokka's `applyPoissonGravityAtLevel`. It changes neither $\rho$ nor the internal energy, nor, with MHD, the field. A step is

$$K_{\Delta t/2}\;S^{\rm user}_{\Delta t/2}\;A_{\Delta t}\;S^{\rm user}_{\Delta t/2}\;K_{\Delta t/2},$$

$A$ the advance of hydrodynamics and radiation and $S^{\rm user}$ the `strang_sources`, a palindrome and so second order. The kicks change no density, so the potential of the closing kick of one step is the potential of the opening kick of the next: the solver keeps the density it solved for and solves again only when the density differs, so a step costs one solve. By default (`warm_start = :auto`) a solve starts from the previous potential, unless the simulation has gravitating particles, where it starts from zero ([Particles](particles.md), §2.2).

Quokka solves once after the advance and kicks a full step, $K_{\Delta t}(\phi^{n+1})\,A_{\Delta t}$. Since $K_{\Delta t} = K_{\Delta t/2}K_{\Delta t/2}$ for a fixed density,

$$(K A)^N = K_{\Delta t/2}\,\big(K_{\Delta t/2} A K_{\Delta t/2}\big)^{N-1} K_{\Delta t/2}\,A :$$

Quokka's sequence is the Strang one without its first half-kick and with an extra one at the end. The two differ by $O(\Delta t)$ at the end of a run, a difference that does not accumulate.

## 3. Test problems

The figures and the numbers in the tables are made by `julia --project=. -t 8 docs/make_figures.jl gravity`, a few minutes on 8 threads, most of them the collapse.

### 3.1 Analytic potentials

The potential and the acceleration against analytic ones, with $f = 4\pi G\rho$: a periodic sinusoid, an isolated uniform sphere and an isolated uniform slab.

| Setup | |
|:---|:---|
| Physics | the Poisson solve alone |
| Domain | the unit box, $n^3$ cells (sphere, sinusoid) or $n$ cells (slab) |
| Source | periodic: $f = -3(2\pi)^2\sin 2\pi(x + y + z)$; sphere: $f = 1$ inside $r = 0.3$ about the centre, from volume fractions; slab: $f = 1$ for $\lvert x - 0.5\rvert < 1/4$ |
| Boundary conditions | periodic; isolated; isolated |
| Reference | $\phi = \sin 2\pi(x + y + z)$; $\phi = r^2/6 - R^2/2$ inside and $-R^3/(3r)$ outside; $\phi = (x^2 + a^2)/2$ inside and $a\lvert x\rvert$ outside |
| Run | `MultigridPoisson` or `OpenBoundaryPoisson`, `poisson_solve!(s; reltol = 1e-12)` |

![The $L_1$ error of $\phi$ (solid) and of $\lvert\mathbf g\rvert$ (dashed) against resolution.](figures/gravity_convergence.png)

| $n$ | sinusoid $\phi$ | sinusoid $\mathbf g$ | sphere $\phi$ | sphere $\mathbf g$ | slab $\phi$ |
|---:|---:|---:|---:|---:|---:|
| 16 | $8.30\times10^{-3}$ | $8.98\times10^{-2}$ | $1.30\times10^{-5}$ | $6.40\times10^{-4}$ | $2.44\times10^{-4}$ |
| 32 | $2.05\times10^{-3}$ | $2.23\times10^{-2}$ | $3.52\times10^{-6}$ | $1.57\times10^{-4}$ | $6.10\times10^{-5}$ |
| 64 | $5.12\times10^{-4}$ | $5.57\times10^{-3}$ | $8.75\times10^{-7}$ | $3.77\times10^{-5}$ | $1.53\times10^{-5}$ |
| 128 | | | | | $3.81\times10^{-6}$ |
| order | 2.00 | 2.00 | 2.01 | 2.06 | 2.00 |

$L_1$ errors; the order is from the last two resolutions. The slab's $\mathbf g$ is exact to round-off (below $2\times10^{-10}$): its discrete potential is the exact sum of the discrete Green's function, whose central difference between cells is exact.

All three converge at second order. The tests also check the multigrid against FFTW, which solves the same discrete equations: on periodic boxes by FFT with the discrete eigenvalues, and with sine transforms along faces with $\phi = 0$ for $p = 2$; the two agree to $10^{-10}$. The isolated solver converges to the Hockney & Eastwood (1988) FFT solution at second order (their Green's function is the continuum one, not the inverse of $L$), and James's moment expansion and interpolation alone, against the exact potential of the same face charges, cost less than $10^{-5}$ of $\max\lvert\phi\rvert$.

### 3.2 Jeans wave

A small adiabatic wave in a uniform self-gravitating gas, which oscillates or grows by the Jeans dispersion relation $\omega^2 = c_s^2k^2 - 4\pi G\rho_0$.

| Setup | |
|:---|:---|
| Physics | hydrodynamics (PPM, HLLC, SSPRK2), self-gravity, $\gamma = 5/3$ |
| Domain | the unit box, 32 or 128 cells in 1D, $64^2$ in 2D with the wave along the diagonal; periodic |
| Initial condition | $\rho = 1 + 10^{-4}\cos\mathbf k\cdot\mathbf x$, $p = \rho^\gamma/\gamma$, at rest; one wavelength across the box; $c_s = 1$ |
| Evolution | $k_J/k = 1/2$: half a period; $k_J/k = 2$: to $\gamma t = 2$; Courant number 0.4 |
| Reference | linear theory, $\cos\omega t$ or $\cosh\gamma t$ |
| Run | [`jeans_wave`](reference/problems.qmd#jeans_wave)`(n = 128, kJ_over_k = 2.0)` |

![The amplitude of the density mode against linear theory.](figures/gravity_jeans.png)

| relative error of the amplitude at the end | 1D, 32 | 1D, 128 | 2D, $64^2$ |
|:---|---:|---:|---:|
| $k_J/k = 1/2$, half a period | $1.4\times10^{-4}$ | $5.4\times10^{-6}$ | $1.2\times10^{-5}$ |
| $k_J/k = 2$, $\gamma t = 2$ | $5.4\times10^{-3}$ | $3.5\times10^{-4}$ | $1.2\times10^{-3}$ |

The growing wave converges at second order; the oscillating one is within $1.4\times10^{-4}$ at every resolution. The tests also check that the time integration is second order on a fixed grid.

### 3.3 Spherical collapse against Quokka

Quokka's `SphericalCollapse`: a cold sphere falling in on itself, with isolated boundaries.

| Setup | |
|:---|:---|
| Physics | hydrodynamics (PCM, SSPRK2), self-gravity, $G = 1$, $\gamma = 5/3$ |
| Domain | $[-0.6, 0.6]^3$, $32^3$ cells; reflecting walls, so isolated gravity |
| Initial condition | $\rho = \max(10^{-5},\,5[1 + \tanh((0.5 - r)/0.025)])$, $p = 0.1$, at rest |
| Evolution | $t = 0$ to 0.05 in steps of $5\times10^{-5}$ |
| Reference | Quokka's `SphericalCollapse` with `problem.num_particles = 0`, `hydro.reconstruction_order = 1`, `hydro.use_dual_energy = 0`, `poisson_reltol = 1e-12`, in `test/data/quokka`; and cold free fall, $\rho_c = \rho_0/\cos^6\beta$ with $t = (\beta + \sin\beta\cos\beta)/\sqrt{2GM/r_0^3}$ |
| Run | [`spherical_collapse`](reference/problems.qmd#spherical_collapse)`(n = 32, reconstruction = PCM(), integrator = SSPRK2())` |

![The central line at $t = 0.05$: Quokka (line), Honghu with Quokka's HLLC and with its own.](figures/gravity_collapse.png)

| max relative difference from Quokka on the central line, cells 2-31 | $\rho$ | $u_x$ | $\phi$ |
|:---|---:|---:|---:|
| Strang, Honghu's HLLC | $5.5\times10^{-3}$ | $3.7\times10^{-3}$ | $1.1\times10^{-4}$ |
| Strang, Quokka's HLLC | $3.5\times10^{-4}$ | $4.9\times10^{-3}$ | $5.6\times10^{-5}$ |
| Quokka's order, Quokka's HLLC | $3.6\times10^{-4}$ | $5.0\times10^{-3}$ | $4.1\times10^{-6}$ |

| $16^3$, $t = 0.004$, Strang against Quokka, $u_x$ | $\Delta t = 10^{-4}$ | $5\times10^{-5}$ | $2.5\times10^{-5}$ |
|:---|---:|---:|---:|
| max relative difference | $7.29\times10^{-6}$ | $3.61\times10^{-6}$ | $1.79\times10^{-6}$ |
| ratio | | 2.02 | 2.01 |

The central density at $t = 0.05$ is 12.19 against 11.79 for cold free fall: at $32^3$ with PCM the sphere's edge, two cells wide, is smeared into the falling core.

The potential of the initial state agrees with Quokka's to $2.2\times10^{-11}$, which checks the transliteration of James's method. Run in Quokka's order and with Quokka's current HLLC, which differs from Honghu's in its carbuncle blending and its Roe-averaged sound speed, Honghu reproduces Quokka to round-off for the first 10 steps (the tests hold it to $10^{-11}$ at $16^3$). After that a difference starts in the near-vacuum cells at the walls and grows there; its cause is not found yet (`future.md`). With Honghu's own HLLC the HLLC difference dominates. The difference of the Strang kicks from Quokka's ordering alone, measured at $16^3$ and $t = 0.004$ before the wall cells matter, is first order in $\Delta t$, as section 2.4 says.

### 3.4 Cost of a solve

The same sequence of 40 densities from a run, solved starting from the previous potential (warm, the default without particles) and from zero (cold, Quokka's way and the default with particles), at $64^3$ on 8 threads (Apple M5 Max):

| | warm: V-cycles | ms per solve | cold: V-cycles | ms per solve |
|:---|---:|---:|---:|---:|
| Jeans wave, periodic | 4.4 | 10.6 | 6.0 | 14.0 |
| spherical collapse, isolated | 0.3 | 7.1 | 11.0 | 47.4 |

A warm start helps most when the density changes little per step: in the collapse the step is set by the hot ambient gas (sound speed 129), and the previous potential usually already meets the tolerance, so most solves take no cycle at all.

## 4. Verification

The unit tests check properties rather than tuned numbers:

- multigrid equal to FFTW's solution of the same discrete equations, periodic and with $\phi = 0$ faces, and the same to the bit on one thread and many;
- second-order convergence for every boundary order $p$, the sphere, the 2D disk, the 1D slab equal to its discrete Green's function sum, and a symmetric source giving a symmetric potential;
- the kick changes only momentum and kinetic energy (density, scalars, field and pressure untouched), and on a periodic box conserves momentum to the solver's residual;
- one solve per step, and a new one after any change of density between steps, a floor included;
- a restart from a checkpoint repeats an uninterrupted run to the bit with a cold start and to the tolerance with a warm one;
- the Jeans wave against linear theory, second order in time, and the collapsing sphere's centre against free fall;
- the comparisons with Quokka of section 3.3, and allocation per cell in every new kernel.

## 5. Limitations

- **CPU only.** The kernels go through `launch!`, but the solver runs on the CPU threads.
- **Sizes.** A grid without a factor $2^k$ in $n$ has a large bottom level and solves slowly; isolated 3D needs every $n$ to be a multiple of 8.
- **No gravitational time-step limit** (Quokka has none either). Particles are in their own guide, [Particles](particles.md).

## References

- Hockney, R. W. & Eastwood, J. W. 1988, Computer Simulation Using Particles (Bristol: Hilger).
- James, R. A. 1977, J. Comput. Phys., 25, 71.
- Trottenberg, U., Oosterlee, C. W. & Schuller, A. 2001, Multigrid (Academic Press).
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
- AMReX, `Src/LinearSolvers/OpenBC/` and `Src/LinearSolvers/MLMG/`; Quokka, `src/simulation.hpp` (`calculateGpotAllLevels`) and `src/QuokkaSimulation.hpp` (`applyPoissonGravityAtLevel`).
