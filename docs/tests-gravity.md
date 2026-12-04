# Self-gravity test problems

The test problems of the self-gravity module, each with its setup, its reference solution and its results, then the properties the unit tests check. The equations and the method are in [Self-gravity](gravity.md). All the test problems are listed in [Test problems](verification.md).

The figures and the numbers in the tables are made by `julia --project=. -t 8 docs/make_figures.jl gravity`, a few minutes on 8 threads, most of them the collapse.

## 1. Analytic potentials

The potential and the acceleration against analytic ones, with $f = 4\pi G\rho$: a periodic sinusoid, an isolated uniform sphere and an isolated uniform slab. These are not functions of `Problems`: the unit tests and the figure set up the Poisson problem directly.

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

## 2. Jeans wave

A small adiabatic wave in a uniform self-gravitating gas, which oscillates or grows by the Jeans dispersion relation $\omega^2 = c_s^2k^2 - 4\pi G\rho_0$.

| Setup | |
|:---|:---|
| Physics | hydrodynamics (PPM, HLLC, SSPRK2), self-gravity with $G = (k_J/k)^2k^2/4\pi$, $\gamma = 5/3$ |
| Domain | the unit box, 32 or 128 cells in 1D, $64^2$ in 2D with the wave along the diagonal |
| Initial condition | $\rho = 1 + 10^{-4}\cos\mathbf k\cdot\mathbf x$, $p = \rho^\gamma/\gamma$, at rest; $\mathbf k = 2\pi(1, 1)$ in 2D and $2\pi$ in 1D, one wavelength across the box; $\rho_0 = c_s = 1$ |
| Boundary conditions | periodic |
| Evolution | $k_J/k = 1/2$: half a period, $t = \pi/\omega$; $k_J/k = 2$: to $\gamma t = 2$; Courant number 0.4 |
| Reference | linear theory, $\cos\omega t$ or $\cosh\gamma t$ |
| Run | [`jeans_wave`](reference/problems.qmd#jeans_wave)`(n = 128, kJ_over_k = 2.0)`; `n = (64, 64, 1)` for 2D |

On a periodic box the source of the Poisson equation is $4\pi G(\rho - \bar\rho)$, so the uniform state is an equilibrium ([Self-gravity](gravity.md#governing-equations)). Linearising the continuity, momentum and Poisson equations about it, with $\delta = \rho/\rho_0 - 1$, gives

$$\partial_t^2\delta = c_s^2\nabla^2\delta + 4\pi G\rho_0\,\delta, \qquad \omega^2 = c_s^2k^2 - 4\pi G\rho_0 = c_s^2\left(k^2 - k_J^2\right),$$

with $k_J^2 = 4\pi G\rho_0/c_s^2$. The initial pressure $p = \rho^\gamma/\gamma$ makes the perturbation adiabatic, with $c_s^2 = \gamma p/\rho = 1$ at $\rho_0$. A mode that starts at rest then evolves as $\delta_k(t) = A\cos\omega t$ for $k > k_J$, and as $A\cosh\gamma t$, $\gamma = c_s\sqrt{k_J^2 - k^2}$, for $k < k_J$. The problem chooses $G$ so that $k_J/k$ has the requested value: $G = \pi/4$ and $4\pi$ in 1D for $k_J/k = 1/2$ and 2, and twice that in 2D, where $k = 2\pi\sqrt2$. [`jeans_amplitude`](reference/problems.qmd#jeans_amplitude) measures the mode as $(2/N)\sum(\rho - 1)\cos\mathbf k\cdot\mathbf x$ over the $N$ cells and returns it with the linear value.

![The amplitude of the density mode against linear theory.](figures/gravity_jeans.png)

| relative error of the amplitude at the end | 1D, 32 | 1D, 128 | 2D, $64^2$ |
|:---|---:|---:|---:|
| $k_J/k = 1/2$, half a period | $1.4\times10^{-4}$ | $5.4\times10^{-6}$ | $1.2\times10^{-5}$ |
| $k_J/k = 2$, $\gamma t = 2$ | $5.4\times10^{-3}$ | $3.5\times10^{-4}$ | $1.2\times10^{-3}$ |

The growing wave converges at second order; the oscillating one is within $1.4\times10^{-4}$ at every resolution. The tests also check that the time integration is second order on a fixed grid.

## 3. Spherical collapse against Quokka

Quokka's `SphericalCollapse`: a cold sphere falling in on itself, with isolated boundaries.

| Setup | |
|:---|:---|
| Physics | hydrodynamics (PCM, SSPRK2), self-gravity, $G = 1$, $\gamma = 5/3$ |
| Domain | $[-0.6, 0.6]^3$, $32^3$ cells |
| Initial condition | $\rho = \max(10^{-5},\,5[1 + \tanh((0.5 - r)/0.025)])$, $p = 0.1$, at rest |
| Boundary conditions | reflecting walls for the gas; the potential is isolated |
| Evolution | $t = 0$ to 0.05 in fixed steps of $5\times10^{-5}$, as Quokka's run (the problem's own Courant number is 0.25); Poisson solve to `reltol = 1e-12` |
| Reference | Quokka's `SphericalCollapse` with `problem.num_particles = 0`, `hydro.reconstruction_order = 1`, `hydro.use_dual_energy = 0`, `poisson_reltol = 1e-12`, in `test/data/quokka`; and cold free fall, $\rho_c = \rho_0/\cos^6\beta$ with $t = (\beta + \sin\beta\cos\beta)/\sqrt{2GM/r_0^3}$ |
| Run | [`spherical_collapse`](reference/problems.qmd#spherical_collapse)`(n = 32, reconstruction = PCM(), integrator = SSPRK2(), gravity = SelfGravity(G = 1.0, reltol = 1e-12, abstol = 0.0))`, stepped with `step!(sim, 5e-5)` |

**Cold free fall.** The sphere has $\rho_0 = 10$ and radius $r_0 = 0.5$; its pressure is small, $c_s^2/(GM/r_0) \approx 2\times10^{-3}$. Without pressure, a shell of a uniform sphere feels only the mass $M$ inside it, which does not change while shells do not cross, so every shell falls on the same time scale and the sphere stays uniform. A shell that starts at rest at $r_0$ obeys $\ddot r = -GM/r^2$, whose solution is

$$r = r_0\cos^2\beta, \qquad t = \frac{\beta + \sin\beta\cos\beta}{\sqrt{2GM/r_0^3}}, \qquad \rho_c = \rho_0\left(\frac{r_0}{r}\right)^3 = \frac{\rho_0}{\cos^6\beta},$$

with $2GM/r_0^3 = 8\pi G\rho_0/3$. The shell reaches the centre at $\beta = \pi/2$, the free-fall time $t_{\rm ff} = \sqrt{3\pi/32G\rho_0} = 0.172$. The run stops at $0.29\,t_{\rm ff}$, where the cold-collapse central density is 11.79. Quokka's run, with the same scheme, steps and tolerance, is the stricter reference.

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

The potential of the initial state agrees with Quokka's to $2.2\times10^{-11}$, which checks the transliteration of James's method. Run in Quokka's order and with Quokka's current HLLC, which differs from Honghu's in its carbuncle blending and its Roe-averaged sound speed, Honghu reproduces Quokka to round-off for the first 10 steps (the tests hold it to $10^{-11}$ at $16^3$). After that a difference starts in the near-vacuum cells at the walls and grows there; its cause is not found yet (`future.md`). With Honghu's own HLLC the HLLC difference dominates. The difference of the Strang kicks from Quokka's ordering alone, measured at $16^3$ and $t = 0.004$ before the wall cells matter, is first order in $\Delta t$, as [section 2.4 of Self-gravity](gravity.md#the-kick-and-the-time-step) says.

## 4. Cost of a solve

The same sequence of 40 densities from a run, solved starting from the previous potential (warm, the default without particles) and from zero (cold, Quokka's way and the default with particles), at $64^3$ on 8 threads (Apple M5 Max):

| | warm: V-cycles | ms per solve | cold: V-cycles | ms per solve |
|:---|---:|---:|---:|---:|
| Jeans wave, periodic | 4.4 | 10.6 | 6.0 | 14.0 |
| spherical collapse, isolated | 0.3 | 7.1 | 11.0 | 47.4 |

A warm start helps most when the density changes little per step: in the collapse the step is set by the hot ambient gas (sound speed 129), and the previous potential usually already meets the tolerance, so most solves take no cycle at all.

## 5. What the unit tests check

The unit tests check properties rather than tuned numbers:

- multigrid equal to FFTW's solution of the same discrete equations, periodic and with $\phi = 0$ faces, and the same to the bit on one thread and many;
- second-order convergence for every boundary order $p$, the sphere, the 2D disk, the 1D slab equal to its discrete Green's function sum, and a symmetric source giving a symmetric potential;
- the kick changes only momentum and kinetic energy (density, scalars, field and pressure untouched), and on a periodic box conserves momentum to the solver's residual;
- one solve per step, and a new one after any change of density between steps, a floor included;
- a restart from a checkpoint repeats an uninterrupted run to the bit with a cold start and to the tolerance with a warm one;
- the Jeans wave against linear theory, second order in time, and the collapsing sphere's centre against free fall;
- the comparisons with Quokka of section 3, and allocation per cell in every new kernel.

## References

- Hockney, R. W. & Eastwood, J. W. 1988, Computer Simulation Using Particles (Bristol: Hilger).
- James, R. A. 1977, J. Comput. Phys., 25, 71.
- Jeans, J. H. 1902, Phil. Trans. R. Soc. Lond. A, 199, 1.
- Trottenberg, U., Oosterlee, C. W. & Schuller, A. 2001, Multigrid (Academic Press).
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
- AMReX, `Src/LinearSolvers/OpenBC/` and `Src/LinearSolvers/MLMG/`; Quokka, `src/simulation.hpp` (`calculateGpotAllLevels`) and `src/QuokkaSimulation.hpp` (`applyPoissonGravityAtLevel`).
