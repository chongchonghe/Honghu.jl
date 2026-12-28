# Self-gravity test problems

The test problems of the self-gravity module, each with its setup, its reference solution and its results, then the properties the unit tests check. The equations and the method are in [Self-gravity](gravity.md). All the test problems are listed in [Test problems](verification.md).

The figures and the numbers in the tables are made by `julia --project=. -t 8 docs/make_figures.jl gravity`, about twenty minutes on 8 threads, most of it the collapse at $64^3$; those of sections 4 and 5 by `julia --project=. -t 8 docs/make_figures.jl hydrostatic`, about a minute and a half, most of it the $64^3$ sphere.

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
| Evolution | $k_J/k = 1/2$: half a period, $t = \pi/\omega$; $k_J/k = 2$: to $\gamma t = 2$; Courant number 0.3 in 1D and 0.6 in 2D |
| Reference | linear theory, $\cos\omega t$ or $\cosh\gamma t$ |
| Run | [`jeans_wave`](reference/problems.qmd#jeans_wave)`(n = 128, kJ_over_k = 2.0)`; `n = (64, 64, 1)` for 2D |

On a periodic box the source of the Poisson equation is $4\pi G(\rho - \bar\rho)$, so the uniform state is an equilibrium ([Self-gravity](gravity.md#governing-equations)). Linearising the continuity, momentum and Poisson equations about it, with $\delta = \rho/\rho_0 - 1$, gives

$$\partial_t^2\delta = c_s^2\nabla^2\delta + 4\pi G\rho_0\,\delta, \qquad \omega^2 = c_s^2k^2 - 4\pi G\rho_0 = c_s^2\left(k^2 - k_J^2\right),$$

with $k_J^2 = 4\pi G\rho_0/c_s^2$. The initial pressure $p = \rho^\gamma/\gamma$ makes the perturbation adiabatic, with $c_s^2 = \gamma p/\rho = 1$ at $\rho_0$. A mode that starts at rest then evolves as $\delta_k(t) = A\cos\omega t$ for $k > k_J$, and as $A\cosh\gamma t$, $\gamma = c_s\sqrt{k_J^2 - k^2}$, for $k < k_J$. The problem chooses $G$ so that $k_J/k$ has the requested value: $G = \pi/4$ and $4\pi$ in 1D for $k_J/k = 1/2$ and 2, and twice that in 2D, where $k = 2\pi\sqrt2$. [`jeans_amplitude`](reference/problems.qmd#jeans_amplitude) measures the mode as $(2/N)\sum(\rho - 1)\cos\mathbf k\cdot\mathbf x$ over the $N$ cells and returns it with the linear value.

![The amplitude of the density mode against linear theory.](figures/gravity_jeans.png)

| relative error of the amplitude at the end | 1D, 32 | 1D, 128 | 2D, $64^2$ |
|:---|---:|---:|---:|
| $k_J/k = 1/2$, half a period | $5.0\times10^{-5}$ | $7.9\times10^{-6}$ | $3.4\times10^{-5}$ |
| $k_J/k = 2$, $\gamma t = 2$ | $4.6\times10^{-3}$ | $3.0\times10^{-4}$ | $1.5\times10^{-3}$ |

The growing wave converges at second order; the oscillating one is within $5.0\times10^{-5}$ at every resolution. The tests also check that the time integration is second order on a fixed grid.

## 3. Spherical collapse

Quokka's `SphericalCollapse`: a cold sphere falling in on itself, with isolated boundaries. The central density is compared with cold free fall, an exact solution, at three resolutions; Quokka's run at $32^3$ checks the transliteration.

| Setup | |
|:---|:---|
| Physics | hydrodynamics (PCM, and PPM against free fall; SSPRK2), self-gravity, $G = 1$, $\gamma = 5/3$ |
| Domain | $[-0.6, 0.6]^3$; $16^3$, $32^3$ and $64^3$ cells against free fall, $32^3$ against Quokka |
| Initial condition | $\rho = \max(10^{-5},\,5[1 + \tanh((0.5 - r)/0.025)])$, $p = 0.1$, at rest |
| Boundary conditions | reflecting walls for the gas; the potential is isolated |
| Evolution | $t = 0$ to 0.05 in fixed steps of $5\times10^{-5}\,(32/n)$ on $n^3$ cells, so $5\times10^{-5}$ at $32^3$, as Quokka's run (the problem's own Courant number is 0.25), and with PPM also in half these steps, to separate the time error; Poisson solve to `reltol = 1e-12` |
| Reference | cold free fall, $\rho_c = \rho_0/\cos^6\beta$ with $t = (\beta + \sin\beta\cos\beta)/\sqrt{2GM/r_0^3}$; and, as the cross-check of the transliteration, Quokka's `SphericalCollapse` with `problem.num_particles = 0`, `hydro.reconstruction_order = 1`, `hydro.use_dual_energy = 0`, `poisson_reltol = 1e-12`, in `test/data/quokka` |
| Run | [`spherical_collapse`](reference/problems.qmd#spherical_collapse)`(; n, reconstruction = PCM(), integrator = SSPRK2(), gravity = SelfGravity(G = 1.0, reltol = 1e-12, abstol = 0.0, solver = :multigrid))`, or `reconstruction = PPM()`, stepped with `step!(sim, 5e-5 * 32 / n)` |

For cold free fall, the sphere has $\rho_0 = 10$ and radius $r_0 = 0.5$; its pressure is small, $c_s^2/(GM/r_0) \approx 2\times10^{-3}$. Without pressure, a shell of a uniform sphere feels only the mass $M$ inside it, which does not change while shells do not cross, so every shell falls on the same time scale and the sphere stays uniform. A shell that starts at rest at $r_0$ obeys $\ddot r = -GM/r^2$, whose solution is

$$r = r_0\cos^2\beta, \qquad t = \frac{\beta + \sin\beta\cos\beta}{\sqrt{2GM/r_0^3}}, \qquad \rho_c = \rho_0\left(\frac{r_0}{r}\right)^3 = \frac{\rho_0}{\cos^6\beta},$$

with $2GM/r_0^3 = 8\pi G\rho_0/3$. The shell reaches the centre at $\beta = \pi/2$, the free-fall time $t_{\rm ff} = \sqrt{3\pi/32G\rho_0} = 0.172$. The run stops at $0.29\,t_{\rm ff}$, where the cold-collapse central density is 11.79.

This is the exact central density of the problem as set up, pressure and smooth edge included. The tanh edge is outside the inner shells, which feel only the uniform mass inside them. The pressure is uniform inside the sphere, so it exerts no force there; it rises above the ambient pressure as the core is compressed, and the rarefaction this drives in from the edge moves no faster than the sound speed of the core, 0.129 at the start and 0.136 at $t = 0.05$, so it travels at most 0.0068 by $t = 0.05$ (0.022 with the tenfold pressure below), far from the centre. Quokka's run, with the same scheme and steps, checks the transliteration; free fall checks the physics.

![The central line at $t = 0.05$ on $32^3$ cells with PCM: Quokka (line), cold free fall of the shells that start inside $r = 0.4$ (dashed), Honghu with Quokka's HLLC and with its own.](figures/gravity_collapse.png)

| central density at $t = 0.05$, relative error against cold free fall | $16^3$ | $32^3$ | $64^3$ |
|:---|---:|---:|---:|
| PCM | $4.42\times10^{-2}$ | $2.88\times10^{-2}$ | $1.82\times10^{-2}$ |
| order | | 0.62 | 0.67 |
| PPM | $5.67\times10^{-6}$ | $4.44\times10^{-8}$ | $-6.48\times10^{-10}$ |
| PPM, step halved | $5.69\times10^{-6}$ | $4.96\times10^{-8}$ | $6.41\times10^{-10}$ |
| PPM, time error removed | $5.69\times10^{-6}$ | $5.13\times10^{-8}$ | $1.07\times10^{-9}$ |
| order | | 6.79 | 5.58 |

With PPM the error at the centre is so small that the time error of SSPRK2 is a part of it, so each grid runs again with the step halved and the time error is removed by Richardson extrapolation, $e_x = [4e(\Delta t/2) - e(\Delta t)]/3$. The time error is of second order: at $16^3$, steps of $10^{-4}$, $5\times10^{-5}$ and $2.5\times10^{-5}$ give errors whose differences are in the ratio 4.00. At the steps of the first PPM row it is $-2.8\times10^{-8}$, $-6.9\times10^{-9}$ and $-1.7\times10^{-9}$. At $64^3$ it is larger than the spatial error, $1.07\times10^{-9}$, and of the opposite sign, so the error of the first row there, $-6.5\times10^{-10}$, is what is left when the two partly cancel, and it does not measure the scheme.

PPM's parabolas reproduce the uniform density and the linear velocity $u = -\alpha x$ of the falling core exactly, so the faces between core cells carry no jump. The spatial error left at the centre, $5.7\times10^{-6}$ at $16^3$, therefore does not arise at those faces; its source is not identified here. It falls by factors of 111 and 48 per doubling of the grid (orders 6.8 and 5.6), faster than any truncation error of the scheme, so its order does not measure the scheme either.

With PCM, the scheme of Quokka's run, the central density is too high, by 4.4, 2.9 and 1.8 per cent, and converges at order about 0.65, not 1. The error is spatial: halving the step at $16^3$ leaves it at $4.42\times10^{-2}$. It is set by the velocity jump between neighbouring cells, $\Delta u = \alpha\Delta x$ with $\alpha = 2.29$ at $t = 0.05$, against the sound speed of the core, $c_s = 0.136$: with PCM each face between core cells carries this jump, and $\Delta u/c_s$ is 1.26, 0.63 and 0.32 on the three grids. Raising the pressure tenfold, to $p = 1$, leaves free fall unchanged (the argument above holds for any uniform pressure) and raises $c_s$ by $\sqrt{10}$; at $16^3$ this gives $\Delta u/c_s = 0.40$ and an error of $2.13\times10^{-2}$, between those of $32^3$ and $64^3$, where $\Delta u/c_s$ is 0.63 and 0.32. So the four errors lie on one curve of $\Delta u/c_s$; a least-squares fit of the four gives $(\Delta u/c_s)^{0.64}$. On these grids the jumps are not small compared with the sound speed. No run here reaches $\Delta u/c_s \ll 1$, so these runs do not test whether the order rises to PCM's first order on finer grids.

The check of the transliteration, on the central line at $32^3$:

| max relative difference from Quokka's run on the central line, cells 2-31 | $\rho$ | $u_x$ | $\phi$ |
|:---|---:|---:|---:|
| Strang, Honghu's HLLC | $5.5\times10^{-3}$ | $3.7\times10^{-3}$ | $1.1\times10^{-4}$ |
| Strang, Quokka's HLLC | $3.5\times10^{-4}$ | $4.9\times10^{-3}$ | $5.6\times10^{-5}$ |
| Quokka's order, Quokka's HLLC | $3.6\times10^{-4}$ | $5.0\times10^{-3}$ | $4.1\times10^{-6}$ |

| $16^3$, $t = 0.004$, Strang against Quokka, $u_x$ | $\Delta t = 10^{-4}$ | $5\times10^{-5}$ | $2.5\times10^{-5}$ |
|:---|---:|---:|---:|
| max relative difference | $7.29\times10^{-6}$ | $3.61\times10^{-6}$ | $1.79\times10^{-6}$ |
| ratio | | 2.02 | 2.01 |

The potential of the initial state agrees with Quokka's to $2.2\times10^{-11}$, which checks the transliteration of James's method. Run in Quokka's order and with Quokka's current HLLC, which differs from Honghu's in its carbuncle blending and its Roe-averaged sound speed, Honghu reproduces Quokka to round-off for the first 10 steps (the tests hold it to $10^{-11}$ at $16^3$). After that a difference starts in the near-vacuum cells at the walls and grows there; its cause is not found yet (`future.md`). With Honghu's own HLLC the HLLC difference dominates. The difference of the Strang kicks from Quokka's ordering alone, measured at $16^3$ and $t = 0.004$ before the wall cells matter, is first order in $\Delta t$, as [section 2.5 of Self-gravity](gravity.md#the-kick-and-the-time-step) says.

## 4. Isothermal atmosphere

An isothermal atmosphere at rest in a uniform external field, stratified along an axis or obliquely. It measures the spurious flow of a Godunov scheme in hydrostatic equilibrium against the exact equilibrium.

| Setup | |
|:---|:---|
| Physics | hydrodynamics (PLM, HLLC, SSP-RK2), a uniform external field, $\gamma = 5/3$ |
| Domain | $[0, 4]$ with 32 to 256 cells in 1D, along $x$, $y$ or $z$; $[0, 4]^2$ with $32^2$ to $128^2$ cells in 2D |
| Initial condition | $\rho = \rho_0 e^{-h/H}$, $p = \rho g H$, at rest, with $\rho_0 = g = H = 1$; the height is $h = x$ along an axis (or $y$, $z$) and $h = (x + y)/\sqrt2$ in 2D |
| Boundary conditions | every face: the ghost cells hold the initial state at their centres ([`FunctionBC`](reference/simulation.qmd#FunctionBC)) |
| Source | the uniform field $\mathbf g = -g\,\hat{\mathbf h}$, `external_gravity`: $(-1, 0, 0)$ in 1D along $x$, $-(1, 1, 0)/\sqrt2$ in 2D |
| Evolution | to $t = 3L_h/\sqrt{\gamma gH}$, three crossings of the box height $L_h$ ($4$ in 1D, $4\sqrt2$ in 2D) at the adiabatic sound speed, $t = 9.30$ and $13.1$; Courant number 0.3 in 1D and 0.6 in 2D |
| Reference | the initial state |
| Run | [`isothermal_atmosphere`](reference/problems.qmd#isothermal_atmosphere)`(n = 128)`; `n = (1, 128, 1)` along $y$; `n = (64, 64, 1)` in 2D |

A gas at rest in the field obeys $dp/dh = -\rho g$. With $p = \rho c_i^2$ at a constant isothermal sound speed $c_i^2 = gH$, this is $d\rho/dh = -\rho/H$, so $\rho = \rho_0e^{-h/H}$ with scale height $H$. The gas itself is adiabatic, with $\gamma = 5/3$; the isothermal profile is still an equilibrium of its equations, and a stable one, because its entropy $p\rho^{-\gamma} \propto \rho^{1-\gamma}$ rises with height (the Schwarzschild criterion). Any flow is then the scheme's: the kick of a cell and the difference of the pressures at its two faces balance only to the truncation error, so the gas at rest starts to move at the order of the scheme.

An outflow boundary copies the last cell, which removes the pressure gradient across the face, and the atmosphere drains through it. Here the ghost cells hold the equilibrium itself, $\rho$ and $p$ of the formula at their centres, at rest. They stay in balance exactly, so the measured flow is that of the interior scheme. The faces of the 2D box cut the stratification obliquely, and the same condition holds there.

![Left: the largest mean Mach number over the run (solid) and the $L_1$ density error at the end (dashed) against resolution. Right: the mean Mach number against time at 128 cells.](figures/hydrostatic_atmosphere.png)

| cells | 1D PLM: largest mean Mach | density $L_1$ | 1D PPM, SSP-RK3: largest mean Mach | density $L_1$ | 1D PPM, SSP-RK2: largest mean Mach | density $L_1$ | 2D oblique PLM: largest mean Mach | density $L_1$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | $2.05\times10^{-3}$ | $1.01\times10^{-3}$ | $1.97\times10^{-3}$ | $1.03\times10^{-3}$ | $2.56\times10^{-3}$ | $8.57\times10^{-4}$ | $1.06\times10^{-3}$ | $6.56\times10^{-4}$ |
| 64 | $5.28\times10^{-4}$ | $1.99\times10^{-4}$ | $5.03\times10^{-4}$ | $2.10\times10^{-4}$ | $1.56\times10^{-3}$ | $5.56\times10^{-4}$ | $2.59\times10^{-4}$ | $1.66\times10^{-4}$ |
| 128 | $1.34\times10^{-4}$ | $4.30\times10^{-5}$ | $1.28\times10^{-4}$ | $4.53\times10^{-5}$ | $1.88\times10^{-3}$ | $1.28\times10^{-3}$ | $6.73\times10^{-5}$ | $4.30\times10^{-5}$ |
| 256 | $3.39\times10^{-5}$ | $9.88\times10^{-6}$ | $3.28\times10^{-5}$ | $1.02\times10^{-5}$ | $1.40\times10^{-3}$ | $1.25\times10^{-3}$ | | |
| order | 1.99 | 2.12 | 1.97 | 2.15 | | | 1.95 | 1.95 |

The mean Mach number is the average over the cells, taken at 30 times during the run, and the table gives the largest; the density error is $\sum\lvert\rho - \rho_{\rm eq}\rvert/\sum\rho_{\rm eq}$ at the end ([`atmosphere_errors`](reference/problems.qmd#atmosphere_errors)). No cell is floored.

With PLM, or with PPM and SSP-RK3, the flow and the density error converge at second order, along an axis and obliquely. The flow is an acoustic mode set off by the initial truncation error, and its mean Mach number rises and falls (right panel); the largest value over the run is the measure, because the value at one time depends on the phase. In 1D the largest Mach number in any cell, at the boundaries, converges at order 1.9 from 128 to 256 cells, $6.1\times10^{-4}$ to $1.6\times10^{-4}$. Along $x$, $y$ and $z$ the profiles are the same to the bit.

With PPM, HLLC and SSP-RK2 together, the default scheme of [`Simulation`](reference/simulation.qmd#Simulation), the flow instead grows over the whole run, to a mean Mach number of 1 to 3 times $10^{-3}$ and to 0.01 in a cell, and does not converge. Each of SSP-RK3, the LLF solver or a Courant number of 0.1 removes the growth; shock flattening does not; a uniform gas does not show it. The problem therefore uses PLM unless told otherwise.

## 5. Bonnor-Ebert sphere

A stable Bonnor-Ebert sphere: an isothermal gas held up by its pressure against its own gravity, confined by a hotter medium. It tests the balance of the self-gravity kick and the pressure gradient in 3D, with isolated boundaries.

| Setup | |
|:---|:---|
| Physics | hydrodynamics (PLM, HLLC, SSP-RK2), self-gravity with $G = 1$ and the default tolerances, $\gamma = 1.001$ |
| Domain | $[-1.25R, 1.25R]^3 = [-1.763, 1.763]^3$ with $16^3$, $32^3$ and $64^3$ cells |
| Initial condition | $\rho_c = c_s = 1$; inside $R$, $\rho = \rho_c e^{-\psi(\xi)}$ and $p = \rho c_s^2$, $\psi$ the solution of the isothermal Lane-Emden equation below with $\xi_{\max} = 5$, so $R = 1.411$ and $\rho_c/\rho(R) = 7.72$; outside, the medium below, $\kappa = 10$ times hotter, $p = \kappa\rho c_s^2$; at rest |
| Boundary conditions | every face: the ghost cells hold the initial state at their centres ([`FunctionBC`](reference/simulation.qmd#FunctionBC)); isolated for gravity |
| Evolution | two sound-crossing times, $t = 2R/c_s = 2.82$; Courant number 0.9 |
| Reference | the initial state |
| Run | [`bonnor_ebert`](reference/problems.qmd#bonnor_ebert)`(n = 64)` |

An isothermal gas at rest in its own potential obeys $c_s^2\nabla\rho = -\rho\nabla\phi$, so $\rho = \rho_c e^{-\psi}$ with $\psi = (\phi - \phi_c)/c_s^2$ and $\rho_c$ the central density. Poisson's equation, $\nabla^2\phi = 4\pi G\rho$, then becomes for a sphere the isothermal Lane-Emden equation

$$\frac{1}{\xi^2}\frac{d}{d\xi}\left(\xi^2\frac{d\psi}{d\xi}\right) = e^{-\psi}, \qquad \psi(0) = \psi'(0) = 0, \qquad \xi = \frac{r}{a}, \quad a = \frac{c_s}{\sqrt{4\pi G\rho_c}} .$$

It has no closed-form solution; near the centre $\psi = \xi^2/6 - \xi^4/120 + O(\xi^6)$. The problem integrates it at setup by fourth-order Runge-Kutta in $\xi$, with step $10^{-3}$, from that series, and interpolates $\psi$ linearly to the cell centres. With $G = c_s = \rho_c = 1$, $a = 1/\sqrt{4\pi}$.

The sphere cut at $\xi_{\max}$ has radius $R = a\xi_{\max}$, mass $M = 4\pi\rho_c a^3\xi_{\max}^2\psi'(\xi_{\max})$ and edge pressure $p_R = \rho_c c_s^2e^{-\psi(\xi_{\max})}$. At fixed mass and temperature, the edge pressure rises with the density contrast $\rho_c/\rho(R)$ up to $\xi_{\max} = 6.451$, where $\rho_c/\rho(R) = 14.04$, and falls past it (Ebert 1955; Bonnor 1956). Below that point a compressed sphere pushes back harder than the medium and returns; past it, it cannot, and it collapses. So $\xi_{\max} = 5$ is stable, and the gas should stay at rest.

Outside $R$ the confining medium has the same pressure and $\kappa = 10$ times the temperature, so its density jumps down by $\kappa$, and it is isothermal at sound speed $\sqrt\kappa\,c_s$. In hydrostatic equilibrium in the same potential,

$$\frac{\rho}{\rho_c} = \frac{e^{-\psi_R}}{\kappa}\,e^{-(\psi - \psi_R)/\kappa}, \qquad \psi_R = \psi(\xi_{\max}) .$$

Its own mass is part of the potential: the Lane-Emden equation is integrated on past $\xi_{\max}$ with this density on the right-hand side, out to the corners of the ghost cells. That is exact for a spherical box; the gas in the corners of the cube, outside its inscribed sphere, is not spherically distributed, and is in this balance only approximately. The gas is an ideal gas with $\gamma = 1.001$: its temperature changes by a thousandth of the relative change of its density, so it is isothermal to that accuracy without an isothermal equation of state.

![Left: the spherically averaged density after two sound-crossing times against the Lane-Emden profile. Right: the relative change of the central density (solid) and of the radius (dashed) against time.](figures/hydrostatic_bonnor_ebert.png)

| cells | central density | radius | largest Mach in the sphere | mean Mach in the sphere |
|---:|---:|---:|---:|---:|
| $16^3$ | $-2.97\times10^{-1}$ | $+8.8\times10^{-2}$ | $1.30\times10^{-1}$ | $6.89\times10^{-2}$ |
| $32^3$ | $-1.42\times10^{-1}$ | $+4.2\times10^{-2}$ | $7.01\times10^{-2}$ | $3.12\times10^{-2}$ |
| $64^3$ | $-3.42\times10^{-2}$ | $+1.7\times10^{-2}$ | $5.50\times10^{-2}$ | $1.28\times10^{-2}$ |
| order | 2.05 | 1.31 | 0.35 | 1.29 |

Relative changes after two sound-crossing times ([`bonnor_ebert_measures`](reference/problems.qmd#bonnor_ebert_measures)). The central density is the largest in the box; the radius is that of the sphere with the volume of the cells denser than the geometric mean of the two densities at the edge; the Mach numbers are over the cells inside the initial radius. No cell is floored.

The sphere stays: at $64^3$ the central density has fallen by 3.4% and the radius grown by 1.7% after two sound-crossing times, and both converge, the central density at second order. The core, of scale $a = R/\xi_{\max}$, is 2.6 cells across at $32^3$ and 5.1 at $64^3$, which is why the coarse grids drift so far. The largest Mach number sits at the surface, a jump of 10 in density on a staircase of cells, and converges slowly; the mean converges at first order.

## 6. Cost of a solve

The same sequence of 40 densities from a run, solved starting from the previous potential (warm, what `solver = :multigrid` does without particles) and from zero (cold, Quokka's way and what it does with particles), at $64^3$ on 8 threads (AMD EPYC 7763, Setonix), in ns of wall time per cell and solve:

| | warm: V-cycles | ns per cell | cold: V-cycles | ns per cell |
|:---|---:|---:|---:|---:|
| Jeans wave, periodic, Courant number 0.4 | 4.4 | 63 | 6.0 | 114 |
| spherical collapse, isolated | 0.2 | 46 | 15.0 | 379 |

At the default Courant number, 0.9, the Jeans wave's warm solves take 4.9 cycles. A warm start helps most when the density changes little per step: in the collapse the step is set by the hot ambient gas (sound speed 129), and the previous potential usually already meets the tolerance, so most solves take no cycle at all.

What the tolerance buys: the solver's share of the error, the $L_1$ norm of the difference between the answer of a solve to `reltol` and that of one to $10^{-10}$ ($10^{-8}$ in 1D, near round-off), as a percentage of the truncation error, the error of that converged answer against the exact one; V-cycles in brackets, `abstol = 0`. The isolated uniform sphere of [§1](#analytic-potentials), solved from zero, under the stopping rule Honghu uses, relative to the source, and under AMReX's, relative to the larger of the source and the initial residual; and the Jeans wave of [§2](#jeans-wave) in 1D ($k_J/k = 1/2$, half a period, warm):

| | rule | `reltol = 1e-4` | `1e-5` (default) | `1e-6` |
|:---|:---|---:|---:|---:|
| sphere $32^3$ | AMReX | 14.6% (9) | 2.8% (11) | 0.1% (14) |
| | source-relative | 0.5% (11) | 0.1% (13) | 0.0% (16) |
| sphere $64^3$ | AMReX | 154.6% (9) | 32.6% (11) | 1.2% (14) |
| | source-relative | 1.2% (12) | 0.2% (14) | 0.0% (16) |
| sphere $128^3$ | AMReX | 726.5% (9) | 158.1% (11) | 5.9% (14) |
| | source-relative | 1.1% (13) | 0.2% (15) | 0.0% (17) |
| Jeans wave, $n = 32$ | source-relative | 7.0% (4.8) | 1.1% (6.2) | 0.0% (7.7) |
| Jeans wave, $n = 128$ | source-relative | 61.6% (4.7) | 6.7% (6.4) | 0.5% (8.2) |

Under AMReX's rule the sphere's solver error grows with the resolution: the second solve of James's method has boundary values, and a cold start's residual carries them over $\Delta x^2$, 52, 274 and 1313 times the source at $32^3$, $64^3$ and $128^3$, so the target loosens as the grid is refined. Relative to the source it is at most 0.2% of the truncation error at `reltol = 1e-5`, for two to four more V-cycles. A periodic box has no boundary values, and a warm start a residual below the source, so there the two rules are the same. The default `reltol = 1e-5` is the loosest of these that keeps the solver's share at or below 10% of the truncation error on both problems at both resolutions.

These are the multigrid's errors. The default solver, `:auto`, solves to round-off when it solves, and its error is that of the potentials it keeps. The table compares it with a run that solves for every density (`:fft`): the $L_1$ difference at the end, in density and in momentum, as a share of the truncation error, which is the difference from a run with cells half as wide. The collapse is isolated, over the first twentieth of its usual time, where the density changes least and most potentials are kept; the sheet is a self-gravitating layer in a box periodic along $x$ with $\phi = 0$ on the $y$ faces:

| Problem | `reltol` | steps that keep the potential | density | momentum |
|:---|---:|---:|---:|---:|
| collapse, $32^3$ | $10^{-5}$ | 35% | 0.00001% | 0.005% |
| | $10^{-4}$ | 91% | 0.0001% | 0.1% |
| | $10^{-3}$ | 99% | 0.0004% | 0.8% |
| collapse, $64^3$ | $10^{-5}$ | 59% | 0.00003% | 0.03% |
| | $10^{-4}$ | 95% | 0.0003% | 0.4% |
| | $10^{-3}$ | 100% | 0.001% | 2.9% |
| sheet, $64^2$ | $10^{-5}$ | 0 | 0 | 0 |
| | $10^{-4}$ | 0 | 0 | 0 |
| | $10^{-3}$ | 4% | 0.08% | 0.03% |

At `reltol = 1e-5` the kept potentials add at most 0.03% of the truncation error. The share grows with the resolution, as the truncation error falls and more potentials are kept: the same collapse at $128^3$, run once on a GPU, keeps 76% and adds 0.15% in momentum. The sheet's density changes by more than the tolerance in every step until `reltol = 1e-3`, so at the default it is a run of `:fft`. `docs/make_figures.jl gravity_auto` makes the table.

## 7. The solvers compared

The three choices of [`SelfGravity`](reference/gravity.qmd#SelfGravity)`(solver = ...)` ([The FFT solver and the choice of solver](gravity.md#the-fft-solver-and-the-choice-of-solver)). First the isolated uniform sphere of [§1](#analytic-potentials), at the default tolerance, by James's method with multigrid, and by FFT with the lattice's Green's function, which Honghu uses, and with the continuum's $-1/(4\pi r)$ sampled at the cell separations (Hockney & Eastwood 1988; at zero separation, its average over the cell):

| | $L_1$ error of $\phi$, $32^3$ | $64^3$ | $128^3$ | $L_1$ error of $\lvert\mathbf g\rvert$, $32^3$ | $64^3$ | $128^3$ | $\max\lvert L\phi - f\rvert$, $128^3$ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| James, multigrid (Quokka's method) | $3.61\times10^{-6}$ | $8.67\times10^{-7}$ | $1.99\times10^{-7}$ | $1.58\times10^{-4}$ | $3.78\times10^{-5}$ | $9.77\times10^{-6}$ | $1.3\times10^{-6}$ |
| FFT, lattice Green's function | $3.40\times10^{-6}$ | $9.54\times10^{-7}$ | $2.09\times10^{-7}$ | $1.57\times10^{-4}$ | $3.74\times10^{-5}$ | $9.56\times10^{-6}$ | $2.0\times10^{-12}$ |
| FFT, continuum Green's function | $9.21\times10^{-6}$ | $2.54\times10^{-6}$ | $5.79\times10^{-7}$ | $2.52\times10^{-4}$ | $6.26\times10^{-5}$ | $1.61\times10^{-5}$ | $1.1\times10^{-1}$ |

All three converge at second order. With the lattice's Green's function the FFT has the errors of the multigrid, and satisfies the difference equations to round-off. The continuum's gives 2.5 to 2.9 times the error in $\phi$ and 1.6 to 1.7 times that in $\mathbf g$ on this problem, and a potential that is not a solution of $L\phi = f$ ($f = 1$ in the sphere), so a run would depend on the solver chosen.

What is left between James's method and the FFT, both converged, is the approximation in James's boundary values. For a Gaussian clump of width 0.1 off the centre of the unit box, with `reltol = 1e-12`, the largest difference over the largest potential:

| 1D, 64 | 2D, $32^2$ | 2D, $64^2$ | 3D, $16^3$ | 3D, $32^3$ | 3D, $64^3$ |
|---:|---:|---:|---:|---:|---:|
| $1.2\times10^{-13}$ | $1.2\times10^{-5}$ | $7.3\times10^{-6}$ | $7.1\times10^{-6}$ | $6.3\times10^{-6}$ | $4.8\times10^{-6}$ |

What gravity adds to a step, over 20 steps at $64^3$ on 8 threads (AMD EPYC 7413), FFTW on 8 threads too, in ns of wall time per cell update:

| | step without gravity | multigrid | FFT | auto | solves per step, auto |
|:---|---:|---:|---:|---:|---:|
| Jeans wave, periodic | 85 | 75 | 16 | 17 | 1 |
| spherical collapse, isolated | 105 | 36 | 22 | -6 | 0.05 |
| Sedov blast, isolated | 68 | 268 | 45 | 45 | 1 |

What gravity adds is one difference of two timings, so it can be off by 4 to 8 ns, and a cost near zero can come out negative. `:auto` is the cheapest on each to that accuracy: it skips the solves that the multigrid finds already converged, without computing a residual, and takes the FFT where the density has changed. The times are for this machine; [On a GPU](performance.md#on-a-gpu) has those of an MI210. `docs/make_figures.jl gravity_solvers` makes these tables, and prints the error of the lattice's Green's function against half the integration step, at most $7\times10^{-14}$ on six grids up to 2048 cells long and 100 times flatter along one direction.

## 8. What the unit tests check

The unit tests check:

- multigrid equal to FFTW's solution of the same discrete equations, periodic and with $\phi = 0$ faces, and the same to the bit on one thread and many;
- the FFT solver equal to a converged multigrid solve, periodic, mixed (`maxorder = 2`) and in 1D, 2D and 3D; isolated, its potential solving the difference equations to round-off, and James's method within a bound of it; the lattice's Green's function against its defining equation and known values;
- a run with `:multigrid`, `:fft` and `:auto` giving the same state to the tolerance, and `:auto` solving exactly when the density has moved by more than the tolerance since the last solve, small changes adding up;
- second-order convergence for every boundary order $p$, the sphere, the 2D disk, the 1D slab equal to its discrete Green's function sum, and a symmetric source giving a symmetric potential;
- the kick changes only momentum and kinetic energy (density, scalars, field and pressure untouched), and on a periodic box conserves momentum to the solver's residual;
- with `:multigrid` and `:fft`, one solve per step, and a new one after any change of density between steps, a floor included;
- a restart from a checkpoint repeats an uninterrupted run to the bit with a cold start and to the tolerance with a warm one, `:auto` with a kept potential included;
- the Jeans wave against linear theory, second order in time, and the collapsing sphere's centre against free fall;
- the comparisons with Quokka of section 3, and allocation per cell in every new kernel;
- the uniform external field: a uniform gas falls freely, $\mathbf u = \mathbf g t$, with its pressure untouched; with self-gravity the kick and the fields `:gx`, `:gy`, `:gz` are those of self-gravity plus $\mathbf g_{\rm ext}$, for the gas and for the particles; the errors of its construction;
- the isothermal atmosphere: the largest mean Mach number and the density error converge at second order in 1D and oblique in 2D, along $x$, $y$ and $z$ to the same bits, with no floor;
- the Bonnor-Ebert sphere: the Lane-Emden integration gives $\rho_c/\rho(R) = 14.04$ at the critical $\xi_{\max} = 6.451$; at $32^3$ over one sound-crossing time the central density and the radius change by less than 10% and 5%, less than at $16^3$ (the central density by less than half), and the mean Mach number falls.

## References

- Bonnor, W. B. 1956, MNRAS, 116, 351.
- Ebert, R. 1955, Z. Astrophys., 37, 217.
- Hockney, R. W. & Eastwood, J. W. 1988, Computer Simulation Using Particles (Bristol: Hilger).
- James, R. A. 1977, J. Comput. Phys., 25, 71.
- Jeans, J. H. 1902, Phil. Trans. R. Soc. Lond. A, 199, 1.
- Trottenberg, U., Oosterlee, C. W. & Schuller, A. 2001, Multigrid (Academic Press).
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
- AMReX, `Src/LinearSolvers/OpenBC/` and `Src/LinearSolvers/MLMG/`; Quokka, `src/simulation.hpp` (`calculateGpotAllLevels`) and `src/QuokkaSimulation.hpp` (`applyPoissonGravityAtLevel`).
