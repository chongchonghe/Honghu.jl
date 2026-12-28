# Magnetohydrodynamics test problems

The test problems of the MHD module and of the Boris correction, each with its setup, its reference solution and its results, then the properties the unit tests check. The equations and the method are in [Magnetohydrodynamics](mhd.md). All the test problems are listed in [Test problems](verification.md).

Every problem here solves ideal MHD with constrained transport and an ideal gas; the field is in units in which the magnetic pressure is $|\mathbf b|^2/2$. Unless a row says otherwise, the scheme is the default of [`Simulation`](reference/simulation.qmd#Simulation) with `mhd = true`: the HLLD Riemann solver, PPM reconstruction of the primitive variables, SSP-RK2 in time, Quokka's EMF with LD04 averaging, and a Courant number of 0.3 per active direction (0.9 in 3D, 0.6 in 2D, 0.3 in 1D).

The figures and the numbers in the tables are made by `julia --project=. -t auto docs/make_figures.jl mhd`, about half a minute on 8 threads.

## 1. Brio-Wu shock tube

A Riemann problem with every MHD wave but the rotational one, compared against Quokka run with the same scheme and the same time step. The solution has a fast rarefaction, a slow compound wave, a contact, a slow shock and a fast rarefaction; with the compound wave it has no closed-form solution, so this is a cross-check against another code running the same scheme: it measures agreement, not accuracy.

| Setup | |
|:---|:---|
| Physics | MHD, HLLD, $\gamma = 2$ |
| Domain | $[0, 1]$, 256 cells (Quokka: a $256\times16\times16$ box periodic across) |
| Initial condition | $(\rho, p, b_y) = (1, 1, 1)$ for $x < 0.5$ and $(0.125, 0.1, -1)$ for $x > 0.5$, at rest, $b_x = 0.75$ |
| Boundary conditions | outflow (Quokka: the initial states) |
| Evolution | $t = 0$ to 0.1 in steps of $2.5\times10^{-4}$; SSPRK2; PCM, PLM (Sweby, $\beta = 1.5$, Quokka's default) or PPM |
| Reference | Quokka's `MHDBrioWuShockTube` with `emf_compute_scheme = Quokka2026`, `emf_averaging_scheme = LondrilloDelZanna2004`, `rk_integrator_order = 2`, in `test/data/quokka` |
| Run | [`brio_wu`](reference/problems.qmd#brio_wu)`(n = 256, reconstruction = PLM(Sweby(1.5)), integrator = SSPRK2())` |

![Brio-Wu at t = 0.1 with PLM: Honghu (dots) against Quokka (line).](figures/mhd_bw.png)

| $L_1$ difference from Quokka | $\rho$ | $u_x$ | $u_y$ | $p$ | $b_y$ |
|:---|---:|---:|---:|---:|---:|
| PCM | $2.4\times10^{-13}$ | $1.8\times10^{-11}$ | $9.9\times10^{-12}$ | $5.8\times10^{-12}$ | $2.8\times10^{-12}$ |
| PLM | $1.9\times10^{-3}$ | $1.7\times10^{-2}$ | $7.5\times10^{-3}$ | $2.3\times10^{-3}$ | $1.9\times10^{-3}$ |
| PPM | $2.8\times10^{-3}$ | $2.7\times10^{-2}$ | $1.6\times10^{-2}$ | $3.6\times10^{-3}$ | $3.1\times10^{-3}$ |

With PCM the two codes run the same scheme and agree to round-off. With PLM and PPM they agree to round-off too ($3\times10^{-12}$) once this code applies Quokka's shock flattening and reconstructs the specific internal energy, as Quokka does (`flattening = true, reconstruct_eint = true`); with the defaults they differ by these two choices. The PLM limiters are the same.

## 2. Ryu-Jones 2a shock tube

All seven MHD waves, with a field out of the plane of the jump. Every wave is regular, so an exact solution exists and an exact MHD Riemann solver (Torrilhon 2002) would give it; Honghu has none, so this too is a cross-check against Quokka running the same scheme: it measures agreement, not accuracy.

| Setup | |
|:---|:---|
| Physics | MHD, HLLD, $\gamma = 5/3$ |
| Domain, boundary conditions, reference | as Brio-Wu, with Quokka's `MHDRyuJones2aShockTube`, compared on $x < 0.9$ |
| Initial condition | $(\rho, p, \mathbf u, b_y) = (1.08, 0.95, (1.2, 0.01, 0.5), 3.6/\sqrt{4\pi})$ for $x < 0.5$ and $(1, 1, \mathbf 0, 4/\sqrt{4\pi})$ for $x > 0.5$, $b_x = b_z = 2/\sqrt{4\pi}$ |
| Evolution | as Brio-Wu, to $t = 0.2$ |
| Run | [`ryu_jones_2a`](reference/problems.qmd#ryu_jones_2a)`(n = 256, reconstruction = PLM(Sweby(1.5)), integrator = SSPRK2())` |

![Ryu-Jones 2a at t = 0.2 with PLM: Honghu (dots) against Quokka (line).](figures/mhd_rj.png)

| $L_1$ difference, $x < 0.9$ | $\rho$ | $u_x$ | $u_y$ | $u_z$ | $p$ | $b_y$ | $b_z$ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| PCM | $9.0\times10^{-16}$ | $1.1\times10^{-15}$ | $7.6\times10^{-15}$ | $8.0\times10^{-16}$ | $1.1\times10^{-15}$ | $6.8\times10^{-16}$ | $8.6\times10^{-16}$ |
| PLM | $2.7\times10^{-4}$ | $2.3\times10^{-4}$ | $2.1\times10^{-3}$ | $3.1\times10^{-4}$ | $2.4\times10^{-4}$ | $1.4\times10^{-4}$ | $2.7\times10^{-4}$ |
| PPM | $5.7\times10^{-4}$ | $8.1\times10^{-4}$ | $3.2\times10^{-3}$ | $3.6\times10^{-4}$ | $7.2\times10^{-4}$ | $4.7\times10^{-4}$ | $5.5\times10^{-4}$ |

By $t = 0.2$ the fast shock reaches $x = 1$, where the two boundary conditions differ, hence the window.

## 3. Circularly polarised Alfven wave

An exact nonlinear solution of ideal MHD (Toth 2000), oblique to the grid, which measures the order of accuracy.

| Setup | |
|:---|:---|
| Physics | MHD, HLLD, $\gamma = 5/3$ |
| Domain | $[0, 2]\times[0, 1]$, $2n \times n$ cells with $n$ = 16, 32, 64 and 128, periodic |
| Initial condition | along $\mathbf k = 2\pi(1/2, 1)$: $\rho = 1$, $p = 0.1$, $b_\parallel = 1$, $u_\parallel = 0$; across it $\mathbf b_\perp = 0.1(\sin\phi, \cos\phi)$, $\mathbf u_\perp = -\mathbf b_\perp$, $\phi = \mathbf k\cdot\mathbf x$; $\mathbf b_\perp$ from a vector potential |
| Evolution | one period, $t = 2/\sqrt5$; SSPRK2; PLM (Sweby, $\beta = 1.5$) or PPM; Courant number 0.6 |
| Reference | the initial condition |
| Run | [`alfven_wave`](reference/problems.qmd#alfven_wave)`(n = 64, reconstruction = PLM(Sweby(1.5)), integrator = SSPRK2())` |

A circularly polarised Alfvén wave is an exact solution of ideal MHD at any amplitude. Along $\mathbf k$ the field is uniform, and across it $\mathbf b_\perp$ rotates at the fixed magnitude $A = 0.1$, so $|\mathbf b|^2$ and the total pressure are uniform and nothing drives a compression. With $\mathbf u_\perp = -\mathbf b_\perp/\sqrt\rho$ (the Walén relation of a wave moving along $+\mathbf k$), the transverse momentum and induction equations reduce to the advection of $\mathbf u_\perp$ and $\mathbf b_\perp$ at $v_A = b_\parallel/\sqrt\rho = 1$. The wave vector $\mathbf k = 2\pi(1/2, 1)$, at $\arctan 2 = 63.4^\circ$ to $x$, puts one wavelength $\lambda = 2/\sqrt5$ across each side of the box, so after one period, $t = \lambda/v_A$, the state equals the initial one, and the error measures the order of the scheme on a problem that is not aligned with the grid.

![The $L_1$ error of $b_z$ after one period, over the amplitude.](figures/mhd_alfven.png)

| $n$ | PLM | order | PPM | order |
|---:|---:|---:|---:|---:|
| 16 | $7.52\times10^{-2}$ |  | $5.46\times10^{-2}$ |  |
| 32 | $2.70\times10^{-2}$ | 1.48 | $1.49\times10^{-2}$ | 1.88 |
| 64 | $7.46\times10^{-3}$ | 1.86 | $4.22\times10^{-3}$ | 1.82 |
| 128 | $1.88\times10^{-3}$ | 1.98 | $1.28\times10^{-3}$ | 1.72 |

PLM converges at second order, the order of SSPRK2; PPM at 1.7 to 1.9, with the smaller error at every resolution.

## 4. Linear fast wave in 3D

AthenaK's linear-wave test with MHD, the fast wave: as the [sound wave](tests-hydrodynamics.md#linear-sound-wave-in-3d), with a magnetic field, the face-centred field set from a vector potential. It measures the order of the MHD scheme in 3D, and is the MHD problem of AthenaK's performance table.

| Setup | |
|:---|:---|
| Physics | MHD, $\gamma = 5/3$ |
| Domain | as the sound wave: $[0, 3]\times[0, 1.5]\times[0, 1.5]$, $2n\times n\times n$ cubic cells, $n$ = 16, 32, 64 and 128, periodic |
| Initial condition | $\mathbf W = \mathbf W_0 + A\sin(\mathbf k\cdot\mathbf x)\,\mathbf R_0$, $\mathbf W = (\rho, u_\parallel, u_{\perp 1}, u_{\perp 2}, p, b_{\perp 1}, b_{\perp 2})$ in the frame of the wave, $\mathbf k = 2\pi(1, 2, 2)/3$ as for the sound wave; background $\rho_0 = 1$, $p_0 = 0.6$, $\mathbf u_0 = 0$, $(b_\parallel, b_{\perp 1}, b_{\perp 2}) = (1, \sqrt2, 0.5)$; $\mathbf R_0 = \left(\tfrac{1}{\sqrt5}, -\tfrac{2}{\sqrt5}, \tfrac{2\sqrt2}{3\sqrt5}, \tfrac{1}{3\sqrt5}, \tfrac{1}{\sqrt5}, \tfrac{4\sqrt2}{3\sqrt5}, \tfrac{2}{3\sqrt5}\right)$, the left-going fast wave; $A = 10^{-6}$; the field from the vector potential below |
| Evolution | one period, $t = \lambda/c_f = 0.5$; SSPRK2; PLM of the primitive variables with the van Leer limiter, `LLFMHD` and a Courant number of 0.9 (AthenaK's 0.3); or Honghu's default, PPM and HLLD, at the same 0.9 and at 0.4; Q26 EMF with LD04 averaging in both |
| Reference | the initial condition |
| Run | [`linear_wave`](reference/problems.qmd#linear_wave)`(n = 64, mhd = true, amplitude = 1e-6, reconstruction = PLM(VanLeer()), riemann = LLFMHD(), cfl = 0.9)` |

With $a^2 = \gamma p_0/\rho_0 = 1$, $v_A^2 = b_\parallel^2/\rho_0 = 1$ and $b_\perp^2/\rho_0 = 2.25$, the fast and slow speeds along $\mathbf k$ are $c_{f,s}^2 = \tfrac12\left[a^2 + b^2/\rho_0 \pm \sqrt{(a^2 + b^2/\rho_0)^2 - 4a^2v_A^2}\right]$, so $c_f = 2$, $v_A = 1$ and $c_s = 1/2$, well separated. $\mathbf R_0$ is the left fast eigenvector of the primitive system of Stone et al. (2008, eq. A12): $(\rho\alpha_f, -c_f\alpha_f, Q_s\beta_2, Q_s\beta_3, \rho a^2\alpha_f, A_s\beta_2, A_s\beta_3)$ with $\alpha_f^2 = (a^2 - c_s^2)/(c_f^2 - c_s^2) = 1/5$, $\alpha_s^2 = (c_f^2 - a^2)/(c_f^2 - c_s^2) = 4/5$, $Q_s = c_s\alpha_s\,\mathrm{sign}(b_\parallel)$, $A_s = a\alpha_s\sqrt\rho$, and $(\beta_2, \beta_3) = (b_{\perp 1}, b_{\perp 2})/b_\perp = (2\sqrt2, 1)/3$. AthenaK's input file gives $b_{\perp 1} = 1.4142136$, which Honghu takes too; it moves the speeds by $3\times10^{-8}$.

The field comes from AthenaK's vector potential, in the frame of the wave $\mathbf A = (0, A_{\perp 1}, A_{\perp 2})$ with $A_{\perp 1} = b_{\perp 2}x_\parallel - (\delta b_{\perp 2}/k)\cos(kx_\parallel)$ and $A_{\perp 2} = -b_{\perp 1}x_\parallel + (\delta b_{\perp 1}/k)\cos(kx_\parallel) + b_\parallel x_{\perp 1}$, where $x_\parallel = \hat{\mathbf k}\cdot\mathbf x$, $x_{\perp 1} = -x\sin\alpha_3 + y\cos\alpha_3$ and $\delta b_{\perp i} = A R_{0, b_{\perp i}}$, rotated to the grid as $A_x = -A_{\perp 1}\sin\alpha_3 - A_{\perp 2}\sin\alpha_2\cos\alpha_3$, $A_y = A_{\perp 1}\cos\alpha_3 - A_{\perp 2}\sin\alpha_2\sin\alpha_3$, $A_z = A_{\perp 2}\cos\alpha_2$. Each face takes the discrete curl of $\mathbf A$ from the edge centres, uniform part included, so $\nabla\cdot\mathbf b$ is round-off from the start: $6\times10^{-14}$ of $\max|\mathbf b|/\Delta x$ at $n = 32$, set by the part of $\mathbf A$ linear in $x_\parallel$, which reaches 5 across the box. The error is that of the sound wave with three more terms, the $L_1$ errors of the three components of the cell-centred field.

| $n$ | PLM (van Leer), LLF, 0.9 | order | Honghu's default (PPM, HLLD, 0.9) | order | PPM, HLLD, 0.4 | order |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | $2.57\times10^{-1}$ |  | $1.79\times10^{-1}$ |  | $1.21\times10^{-1}$ |  |
| 32 | $9.15\times10^{-2}$ | 1.49 | $5.54\times10^{-2}$ | 1.69 | $2.94\times10^{-2}$ | 2.04 |
| 64 | $2.61\times10^{-2}$ | 1.81 | $2.38\times10^{-2}$ | 1.22 | $7.05\times10^{-3}$ | 2.06 |
| 128 | $6.89\times10^{-3}$ | 1.92 | $1.85\times10^{-2}$ | 0.37 | $1.77\times10^{-3}$ | 1.99 |

The last figure of each column head is the Courant number. PLM with LLF at 0.9, and PPM with HLLD at 0.4, converge at second order. The default, PPM at 0.9, has the smaller error of the two at 0.9 up to $n = 64$, but its order falls to 0.37 between the two finest grids, where its error is 10 times that at 0.4. As for the [sound wave](tests-hydrodynamics.md#linear-sound-wave-in-3d), the wave does not run away: over 30 periods at $n = 128$ the error builds up no faster than in proportion to time, to 0.15 of the amplitude, and the largest density deviation rises from 0.45 to 0.51 of it (over 5 periods at 0.4 it stays at 0.45). `cfl = 0.4` buys the accuracy back. No run has a floor repair. $\nabla\cdot\mathbf b$ stays at its initial round-off (the unit test checks it at $n = 16$ and 32).

## 5. Orszag-Tang vortex

Interacting MHD shocks in 2D; the test of robustness and of $\nabla\cdot\mathbf b$.

| Setup | |
|:---|:---|
| Physics | MHD, HLLD, $\gamma = 5/3$ |
| Domain | $[0, 1]^2$, $256^2$ cells, periodic |
| Initial condition | $\rho = 25/(36\pi)$, $p = 5/(12\pi)$, $\mathbf u = (-\sin 2\pi y, \sin 2\pi x)$, $\mathbf b = (-\sin 2\pi y, \sin 4\pi x)/\sqrt{4\pi}$ |
| Evolution | $t = 0$ to 0.5; SSPRK2; PPM; Courant number 0.6 |
| Reference | none; Quokka's `OrszagTang` is the same vortex shifted by half the box |
| Run | [`orszag_tang`](reference/problems.qmd#orszag_tang)`(n = 256, integrator = SSPRK2())` |

![Orszag-Tang at t = 0.5: density, pressure and magnetic pressure.](figures/mhd_orszag_tang.png)

| steps | $\max\lvert\nabla\cdot\mathbf b\rvert\,\Delta x/\max\lvert\mathbf b\rvert$ | mass drift | energy drift | floor repairs |
|---:|---:|---:|---:|---:|
| 960 | $1.2\times10^{-14}$ | $2.4\times10^{-13}$ | $1.3\times10^{-14}$ | 0 |

## 6. Boris correction

The test problems of the Boris correction ([Boris correction](boris.md); [He 2026](https://scixplorer.org/abs/2026arXiv261200378H/abstract)). Each takes `boris`: "ideal" is `GlobalBoris(Inf)`, ideal MHD by the step rule of the corrected runs; "global" is `GlobalBoris(c_B0)`; "adaptive" is `AdaptiveBoris(c_B0)`. Unless a row says otherwise, the settings are PPM of the specific internal energy with shock flattening (`reconstruct_eint = true, flattening = true`, as Quokka), SSP-RK2, HLLD, a Courant number of 0.3 and $\gamma = 5/3$. Where the problem has no exact solution, the reference is ideal MHD on the same grid. With the specific internal energy reconstructed, a corrected contact with a transverse field is unstable (the fast pulse); such runs reconstruct the pressure instead. The Alfvén pulse has no transverse field at the contact, so both reconstructions are safe for it.

The figures and the numbers in the tables are made by `julia --project=. -t auto docs/make_figures.jl boris`.

### Boris: a magnetised low-density region at rest

The case the adaptive correction is built for: the light gas sets the step of ideal MHD while the dynamics happens in the dense gas.

| Setup | |
|:---|:---|
| Physics | MHD; ideal, global and adaptive correction at $c_{B0} = 2$ |
| Domain | $[0, 3]$, 256 cells per unit length (768 cells) |
| Initial condition | $\rho = 1$ for $x < 0.5$ and $\rho_\mathrm{low} = 10^{-4}$ above (Alfvén speed 1 and 100); $b_x = B_0 = 1$, at rest, uniform $p = c_s^2/\gamma$ with $c_s = 0.1$ the sound speed of the dense gas; an Alfvén pulse $b_y = 10^{-6}\exp[-(x - 0.15)^2/(2\cdot0.03^2)]$, the right-going eigenmode of the dense gas: $u_y = -\lambda b_y/B_0$, $\lambda = B_0/\sqrt{\gamma_A}$, with $\gamma_A$ the dense gas's value under the correction (1 for ideal MHD and the adaptive correction, $1 + 1/c_{B0}^2$ for the global one) |
| Boundary conditions | outflow |
| Evolution | to $t = 0.2$, before the pulse reaches the light gas; the problem's own end, $t = 0.55$, is after the pulse has met the contact |
| Reference | to $t = 0.2$, the pulse moved at $v_A = 1$; after the contact, the linear reflection and transmission, [`jump_exact`](reference/problems.qmd#jump_exact) |
| Run | [`boris_pulse`](reference/problems.qmd#boris_pulse)`(rho_low = 1e-4, boris = AdaptiveBoris(2.0))` |

The test has two stages. Until $t = 0.2$ the pulse crosses the dense gas while the light gas sets the step of ideal MHD; the exact solution is the initial pulse moved at the ideal speed. The pulse then meets the contact at $x = 0.5$, a jump in $\rho$ and in $\gamma_A$, and splits into a reflected and a transmitted pulse, clear of the contact at $t = 0.55$. For the linearised time-weighted system with $\gamma_A = g_1$ in the dense gas and $g_2$ in the light gas, the contact of an Alfvén pulse moves with the flow and the jump conditions are $[u_y] = [b_y] = 0$. At rest they give, for $b_y$,

$$R = \frac{\lambda_1 - \lambda_2}{\lambda_1 + \lambda_2}, \qquad T = 1 + R, \qquad \lambda_i = \frac{B_0}{\sqrt{\rho_i g_i}},$$

so ideal MHD at $\rho_\mathrm{low} = 10^{-4}$ reflects $R = -0.98$ and transmits $T = 0.02$; a correction in the light gas lowers $\lambda_2$ and changes both. `jump_exact` also gives the amplitudes with a flow along $x$ (`U0 = 1.5`: the box is $[0, 5]$ and the end $t = 0.62$) and for the fast pulse (`kind = :fast`, the field along $y$ and the pulse in $\rho$, $p$, $b_y$, $u_x$), whose velocity reflects with $R = (Z_1 - Z_2)/(Z_1 + Z_2)$ for the impedances $Z = \sqrt{\rho\gamma_A(B^2 + \gamma p)}$. The page shows the first stage only.

![The pulse at t = 0.2.](figures/boris_pulse.png)

| Run | Steps | $L_1$ error of $b_y$ in the dense gas |
|:---|---:|---:|
| ideal | 17152 | 0.83% |
| global | 343 | 54.9% |
| adaptive | 343 | 0.83% |

The adaptive correction leaves the dense gas ideal ($\gamma_A = 1$ there) and has the error of ideal MHD at the step count of the global correction, 50 times fewer steps than ideal MHD. The global correction slows the pulse in the dense gas, where no Boris inertia is needed.

### Boris: Brio-Wu shock tube

The shock tube of Brio & Wu (1988) with $\gamma = 5/3$, as Matsumoto, Miyoshi & Takasao (2019) run it: the light right half ($v_A = 3.5$) needs the correction, the dense left half less.

| Setup | |
|:---|:---|
| Physics | MHD; ideal, global and adaptive correction at $c_{B0} = 2$ |
| Domain | $[0, 1]$, outflow, 256 cells |
| Initial condition | $(\rho, p, b_y) = (1, 1, 1)$ for $x < 0.5$ and $(0.125, 0.1, -1)$ above, $b_x = 0.75$ |
| Evolution | to $t = 0.1$ |
| Reference | ideal MHD on the same grid |
| Run | [`brio_wu`](reference/problems.qmd#brio_wu)`(n = 256, gamma = 5/3, boris = AdaptiveBoris(2.0))` |

![Brio-Wu at t = 0.1.](figures/boris_tube.png)

| Run | Steps | $\langle\lvert\Delta\rho\rvert\rangle$ | $\langle\lvert\Delta b_y\rvert\rangle$ | Cells corrected |
|:---|---:|---:|---:|---:|
| ideal | 362 | | | 0% |
| global | 258 | $2.4\times10^{-2}$ | $6.4\times10^{-2}$ | 100% |
| adaptive | 269 | $1.1\times10^{-2}$ | $2.8\times10^{-2}$ | 48% |

Differences are the mean absolute differences from ideal MHD on the same grid. The adaptive correction is about 2.3 times closer to ideal MHD than the global one at nearly the same number of steps, and corrects only the light half, where $\gamma_A$ (right panel, last full step) rises to about 1.7, against up to 4.1 for the global correction.

### Boris: linear waves on a moving background

Linear waves of the corrected system on a uniform background that moves along the wave vector. Their speeds are known in closed form and are not symmetric about the flow speed, so the test checks the moving-frame terms of the corrected fluxes and the order of accuracy with a correction.

| Setup | |
|:---|:---|
| Physics | MHD; global correction at $c_{B0} = 1$, so $\gamma_A = 1 + v_A^2/c_{B0}^2 = 10$ on the background |
| Domain | $[0, 1]$, periodic, 32 to 256 cells |
| Initial condition | $\rho = 1$, $p = c_s^2/\gamma$ with $c_s = 0.5$, $\mathbf u = (u_0, 0, 0)$ with $u_0 = 1.5$, $|\mathbf b| = v_A = 3$, and $\delta = 10^{-6}\sin 2\pi x$. Alfvén wave: $\mathbf b = (v_A, v_A\delta, 0)$, $u_y = -(\lambda - u_0)\delta$. Fast wave: $\mathbf b = (0, v_A(1 + \delta), 0)$, $\rho = 1 + \delta$, $p = (c_s^2/\gamma)(1 + \gamma\delta)$, $u_x = u_0 + (\lambda - u_0)\delta$ |
| Boundary conditions | periodic |
| Evolution | $t = 0$ to 0.5 |
| Reference | the eigenmode at time $t$, with $\delta = 10^{-6}\sin 2\pi(x - \lambda t)$, returned by the problem as `exact(x, t)` |
| Run | [`boris_wave`](reference/problems.qmd#boris_wave)`(n = 64, kind = :alfven, boris = GlobalBoris(1.0))`, or `kind = :fast` |

Linearised about the moving background, the corrected system has the speeds $\lambda$ given by

$$(\gamma_A\lambda - u_0)(\lambda - u_0) = c_k^2,$$

with $c_k = v_A$ for the Alfvén wave and $c_k = \sqrt{c_s^2 + v_A^2}$ for the fast wave across the field. The right-going roots are $\lambda = 1.989$ and $2.000$, against $u_0 + c_k = 4.5$ and $4.54$ in ideal MHD; the eigenvectors above follow from the linearised continuity, momentum and induction equations. With `noise` the problem adds cell-to-cell noise to the velocity, which projects on the fastest modes and measures the stability boundary of a scheme; `standing = true` (with `u0 = 0`) gives the sum of the two counter-propagating modes.

### Boris: Orszag-Tang vortex with a strong field

The Orszag-Tang vortex in the setup of Matsumoto, Miyoshi & Takasao (2019, their Sect. 3.5), scaled to the unit square: shocks and a strong field together, with $c_{B0}$ from well above to well below the flow speed.

| Setup | |
|:---|:---|
| Physics | MHD; ideal, and global and adaptive correction at $c_{B0}$ = 10, 2, 1, 0.5, 0.1 and 0.01 |
| Domain | $[0, 1]^2$, $128^2$ cells, periodic |
| Initial condition | $\rho = \gamma^2 = 25/9$, $p = \gamma = 5/3$, $\mathbf u = (-\sin 2\pi y, \sin 2\pi x)$, $\mathbf b = (-\sin 2\pi y, \sin 4\pi x)$ |
| Boundary conditions | periodic |
| Evolution | $t = 0$ to 0.5 (their $t = \pi$) |
| Reference | ideal MHD on the same grid |
| Run | [`orszag_tang_mmt19`](reference/problems.qmd#orszag_tang_mmt19)`(n = 128, boris = AdaptiveBoris(1.0))` |

The sound speed starts at 1 everywhere and the flow speed at up to $\sqrt2$. Unlike [`orszag_tang`](reference/problems.qmd#orszag_tang) the field is not divided by $\sqrt{4\pi}$, so the Alfvén speed reaches 2.24 by the end, and with $c_{B0} \le 1$ the flow is faster than $c_{B0}$ in part of the box. A correction slows the waves but not the flow, so at small $c_{B0}$ the test is one of robustness: the run must stay stable and positive and keep $\nabla\cdot\mathbf b$ at round-off, and its difference from ideal MHD is the measure.

### Boris: coronal loop

Dynamics through the corrected region, in 3D: two dense layers joined by a light corona along a uniform vertical field, where the corona sets the step of ideal MHD but the motion is in the layers.

| Setup | |
|:---|:---|
| Physics | MHD; ideal, and global and adaptive correction at $c_{B0}$ = 2, 4, 8 and 30 ($\rho_c = 10^{-2}$) or 2 and 4 ($\rho_c = 10^{-3}$) |
| Domain | $[0, 1]^3$, $64^3$ cells, periodic |
| Initial condition | see below |
| Boundary conditions | periodic |
| Evolution | $t = 0$ to 1 |
| Reference | ideal MHD on the same grid; measured with [`loop_measures`](reference/problems.qmd#loop_measures) |
| Run | [`coronal_loop`](reference/problems.qmd#coronal_loop)`(n = 64, rho_c = 1e-2, boris = AdaptiveBoris(4.0))` |

Layer A is centred at $z = 0$ (across the periodic boundary) and layer B at $z = 1/2$, each of half thickness $h = 0.1$, with weights

$$f_A = \tfrac12\left[1 - \tanh\frac{\min(|z|, |1 - z|) - h}{w}\right], \qquad f_B = \tfrac12\left[1 - \tanh\frac{|z - 1/2| - h}{w}\right], \qquad w = 0.015.$$

The density is $\rho = \rho_c^{\,1 - f_A - f_B}$, 1 in the layers and $\rho_c$ in the corona; the field is $\mathbf b = (0, 0, B_0)$ with $B_0 = 1$, and the pressure is uniform, $p = c_s^2/\gamma$ with $c_s = 0.25$ the sound speed of the layers. Layer A turns about the axis $x = y = 1/2$, with $r$ the distance from it:

$$u_\phi = f_A\,u_0\frac{r}{r_0}\exp\!\left[\frac12\left(1 - \frac{r^2}{r_0^2}\right)\right], \qquad u_0 = 0.1,\ r_0 = 0.1.$$

The vortex twists the field lines, and torsional Alfvén waves carry its angular momentum through the corona to layer B. The Alfvén speed is 1 in the layers and $\rho_c^{-1/2}$ = 10 or 32 in the corona, which therefore sets the step of ideal MHD. The measures are the angular momenta $\sum\rho\,(Xu_y - Yu_x)\,\Delta V$ of the cells within $h$ of the centre of each layer, and the energy of the twist field, $\sum (b_x^2 + b_y^2)/2\,\Delta V$, over the run.

### Boris: waves up a stratified layer

Waves driven up a layer in which the Alfvén speed rises by a factor of 100, without gravity, in 1D: the test of how a correction changes the reflection and transmission of waves by a gradient.

| Setup | |
|:---|:---|
| Physics | MHD; ideal, and global and adaptive correction at $c_{B0}$ = 2 and 8; PPM of the pressure (`reconstruct_eint = false`) |
| Domain | $[0, 15]$, 480 cells |
| Initial condition | $b_x = B_0 = 1$, at rest, uniform $p = c_s^2/\gamma$ with $c_s = 0.1$ (Alfvén wave) or 0.5 (slow wave); $\log_{10}\rho = -4\,(6s^5 - 15s^4 + 10s^3)$ with $s = \min[1, \max(0, (x - 2)/9.375)]$, so $\rho$ falls from 1 below $x = 2$ to $10^{-4}$ above $x = 11.375$ and $v_A$ rises from 1 to 100 |
| Boundary conditions | outflow; a driver at the bottom and a sponge at the top, applied after every step (below) |
| Evolution | 30 periods of the driver, $P = 1$ (Alfvén), or 20, $P = 2$ (slow) |
| Reference | ideal MHD on the same grid |
| Run | `sim, tmax, after! = `[`stratified_layer`](reference/problems.qmd#stratified_layer)`(kind = :alfven, amplitude = 1e-3, boris = AdaptiveBoris(2.0), reconstruct_eint = false)`, and `after!(sim)` after every `step!` |

For the driver, in the cells below $x = 0.125$ the density is reset to its initial value, the pressure to $p_0 = c_s^2/\gamma$, and the velocity to $v_d(t)$ across the field, $u_z$ (Alfvén wave), or along it, $u_x$ (slow wave); the field evolves freely. The driven velocity, [`strat_driver`](reference/problems.qmd#strat_driver), is

$$v_d(t) = A\sin\frac{2\pi t}{P}\times\begin{cases}\sin^2(\pi t/2P) & t < P\\ 1 & t \ge P\end{cases}, \qquad A = 10^{-3}\ \text{or}\ 0.1.$$

For the sponge, above $x_s = 13.5$, with $\ell = 1.5$, $\xi = (x - x_s)/\ell$ and $\rho' = \rho + \rho_A$, it removes the fraction $w = 1 - \exp(-20\,\xi^2 v\,\Delta t/\ell)$ of the downward-moving part of each wave pair, where $v$ is the cell's corrected Alfvén speed $|b_x|/\sqrt{\rho'}$ or sound speed $\sqrt{\gamma p_0/\rho'}$. The downward parts are $\mathbf d_\perp = [\mathbf u_\perp + \mathrm{sgn}(b_x)\,\mathbf b_\perp/\sqrt{\rho'}]/2$ and $d_\parallel = [u_x - (p - p_0)/Z]/2$ with $Z = \sqrt{\gamma p_0\rho'}$; the sponge subtracts $w\mathbf d_\perp$ from $\mathbf u_\perp$ and $w\,\mathrm{sgn}(b_x)\sqrt{\rho'}\,\mathbf d_\perp$ from $\mathbf b_\perp$, subtracts $wd_\parallel$ from $u_x$ and adds $wZd_\parallel$ to $p$. An upward wave has no downward part, so the top absorbs at any wavelength.

The gradient reflects part of each wave. A correction in the light gas changes the impedance there, and so the reflection; the measures are the energy fluxes, split into upward and downward characteristic parts at $x = 1$, where the gas is uniform, and the net flux at $x = 13$, averaged over the last periods, against ideal MHD.

### Boris: momentum sources

Gravity on a gas with Boris inertia ([Boris correction](boris.md#momentum-sources)): a stratified atmosphere must stay in hydrostatic equilibrium, and a Jeans wave along the field must follow the dispersion relation of the time-weighted system. Each is run three ways: no Boris; with Boris, where gravity kicks $(\rho + \rho_A)\mathbf u$ (the method); and with Boris and the old kick, where gravity kicks $\rho\mathbf u$.

| Setup | |
|:---|:---|
| Physics | MHD (PLM, HLLD, SSP-RK2, Courant number 0.4; 0.9, the default, for the Jeans wave with the Boris correction), $\gamma = 5/3$. Atmosphere: no Boris, or the adaptive Boris correction `AdaptiveBoris(2.0)`; gravity $g = -4\pi\sin 2\pi x$ through `strang_sources`. Jeans wave: self-gravity; no Boris, or the Boris correction `GlobalBoris(1.0)`. Old kick: the same gravity applied by hand before and after each step, into $\rho\mathbf u$ |
| Domain | $[0, 1]$, periodic. Atmosphere: 32 and 64 cells; Jeans wave: 64 cells |
| Initial condition | Atmosphere: $\rho = p = \exp[2(\cos 2\pi x - 1)]$, from 1 at $x = 0$ to $e^{-4}$ at $x = 1/2$ (isothermal sound speed 1), at rest, $b_x = 1$; the adaptive Boris correction gives $\gamma_A = 1$ in the dense gas and up to 14.6 in the light gas. Jeans wave: $\rho = 1 + 10^{-4}\cos kx$, $p = \rho^\gamma/\gamma$, at rest, $b_x = 2$, with $k = 2\pi$, $\rho_0 = 1$, $c_s = 1$, and $G = \pi/4$ ($k_J/k = 1/2$, oscillating) or $4\pi$ ($k_J/k = 2$, growing); the Boris correction gives $\rho_A = b_x^2/c_{B0}^2 = 4$, so $\gamma_A = 5$ |
| Boundary conditions | periodic |
| Evolution | Atmosphere: three sound crossings, $t = 3/\sqrt{5/3} = 2.32$, or to the first floor repair. Jeans wave: to the first zero of the amplitude (oscillating), or to growth $\gamma t = 2$ of the relation (growing) |
| Reference | Atmosphere: hydrostatic equilibrium, the initial state. Jeans wave: $\omega^2 = (c_s^2k^2 - 4\pi G\rho_0)/\gamma_A$ |
| Run | `julia --project=. -t 8 docs/make_figures.jl boris_sources` (`table_boris_sources`, 20 s) |

The extra inertia multiplies only $\partial_t\mathbf u$, and the pressure force and the gravitational force both enter $(\rho + \rho_A)\partial_t\mathbf u$, so both are divided by $\gamma_A$: the frequency falls by $\sqrt{\gamma_A}$ and the Jeans length is that of ideal MHD. The old kick divides only the pressure force, which gives $\omega^2 = c_s^2k^2/\gamma_A - 4\pi G\rho_0$.

| Atmosphere | $n$ | Steps | Largest Mach number over the run | Relative $L_1$ density error at the end |
|:---|---:|---:|---:|---:|
| no Boris | 32 | 1394 | $1.48\times10^{-2}$ | $1.49\times10^{-2}$ |
| adaptive Boris correction | 32 | 380 | $1.18\times10^{-2}$ | $1.59\times10^{-2}$ |
| adaptive Boris correction, old kick | 32 | 555 | 2.08 | 0.295 |
| no Boris | 64 | 2760 | $3.93\times10^{-3}$ | $2.37\times10^{-3}$ |
| adaptive Boris correction | 64 | 740 | $2.95\times10^{-3}$ | $2.14\times10^{-3}$ |
| adaptive Boris correction, old kick | 64 | 159 | $2.0\times10^{6}$ | 0.185 |

The Mach number is the largest over 20 samples of the run; the density error is $\sum\lvert\rho - \rho_{\rm eq}\rvert/\sum\rho_{\rm eq}$. The 64-cell run with the old kick stops at $t = 0.33$, its first floor repair, and its row is at that time. With the adaptive Boris correction the atmosphere drifts as little as with no Boris, in about a quarter of the steps, and both drifts fall by a factor of 4 or more from 32 to 64 cells.

| Jeans wave | $k_J/k$ | dispersion relation | measured |
|:---|---:|---:|---:|
| no Boris | 1/2 | $\omega = 5.4414$ | $\omega = 5.4447$ |
| Boris correction | 1/2 | $\omega = 2.4335$ | $\omega = 2.4355$ |
| Boris correction, old kick | 1/2 | $\omega = 2.4335$ | grows at 1.4002 |
| no Boris | 2 | grows at 10.883 | grows at 10.876 |
| Boris correction | 2 | grows at 4.8669 | grows at 4.8632 |
| Boris correction, old kick | 2 | grows at 4.8669 | grows at 12.228 |

$\omega = \pi/(2t_0)$, with $t_0$ the first zero of the mode amplitude (interpolated between steps); a growth rate is $\cosh^{-1}(A/A_0)/t$, at $\gamma t = 2$ of the relation, or, for the old kick at $k_J/k = 1/2$, whose amplitude never crosses zero, at the time the relation puts the zero. The mode amplitude is that of [`jeans_amplitude`](reference/problems.qmd#jeans_amplitude). With the Boris correction the wave is as close to its relation as with no Boris; with the old kick the stable wave grows, at the rate of $\omega^2 = c_s^2k^2/\gamma_A - 4\pi G\rho_0$ (1.405 and 12.25).

### Boris: radiation force

The radiation drag on a gas with Boris inertia ([Boris correction](boris.md#the-radiation-force)): a uniform magnetised gas moves along its field through radiation at rest, and the gas velocity must relax with the inertia $\rho + \rho_A$. It is run three ways: no Boris; with the Boris correction, where the radiation's impulse goes to $(\rho + \rho_A)\mathbf u$ (the method); and with the impulse given to $\rho\mathbf u$. Nothing varies in space, so the hydrodynamics changes nothing, and the third run is the run with no Boris, measured against the corrected solution.

| Setup | |
|:---|:---|
| Physics | MHD (PPM, HLLD, SSP-RK2) and grey radiation transport (M1 closure, IMEX PD-ARS, `beta_order = 1`), $c = \hat c = 10$, $a_r = 37.5$, $\kappa_P = \kappa_E = \kappa_F = 1$; ideal gas, $\gamma = 5/3$, $c_v = 1$; no Boris, or the Boris correction `GlobalBoris(1.0)` |
| Domain | $[0, 1]$, 4 cells |
| Initial condition | $\rho = 1$, $T = 1$ ($p = 2/3$), $u_x = u_0 = 0.1$, $b_x = 1$, $E = 37.5$ (so $a_rT^4 = E$), $\mathbf F = 0$; the Boris correction gives $\rho_A = b_x^2/c_{B0}^2 = 1$, so $\gamma_A = 2$ |
| Boundary conditions | periodic |
| Evolution | to $t = 0.4$ with a fixed step $\Delta t = 2\times10^{-3}$ or $10^{-3}$ (one radiation substep each) |
| Reference | $u(t) = [M + r e^{-\lambda t}]\,u_0/(M + r)$, with $M = \rho + \rho_A$, $r = 4E/(3c\hat c) = 0.5$ and $\lambda = \hat c\rho\kappa(1 + r/M)$ |
| Run | `julia --project=. -t 8 docs/make_figures.jl boris_radiation` (`table_boris_radiation`, 10 s); the setup is [`boris_radiation_drag`](reference/problems.qmd#boris_radiation_drag) |

The gas shares its momentum with the radiation, whose inertia is $r$ here, so it slows from $u_0$ to $u_0 M/(M + r)$: to $2/3$ of $u_0$ with no Boris and to $4/5$ with $\gamma_A = 2$.

| Run | $M$ of the reference | $u/u_0$ at $t = 0.4$ | reference | largest error$/u_0$, $\Delta t = 2\times10^{-3}$ | $\Delta t = 10^{-3}$ | change of $\sum[\mathbf m_B + \mathbf F/(c\hat c)]$ | of $\sum[E_B + (c/\hat c)E]$ | of $\sum[E + (c/\hat c)E]$ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| no Boris | 1 | 0.66750 | 0.66749 | $8.99\times10^{-4}$ | $4.45\times10^{-4}$ | $7\times10^{-16}$ | $1.8\times10^{-8}$ | $1.8\times10^{-8}$ |
| Boris correction | 2 | 0.80137 | 0.80135 | $6.30\times10^{-4}$ | $3.12\times10^{-4}$ | $-2.1\times10^{-15}$ | $3.9\times10^{-8}$ | $4.5\times10^{-5}$ |
| Boris correction, impulse to $\rho\mathbf u$ | 2 | 0.66750 | 0.80135 | 0.134 | 0.134 | $-0.16$ | $-7.0\times10^{-5}$ | $1.8\times10^{-8}$ |

The error is the largest $\lvert u - u_{\rm ref}\rvert/u_0$ over the steps; the changes are relative, from the end of the first step to $t = 0.4$, with $\rho_A = 1$ in the last two rows. With the Boris correction the velocity follows the solution with $M = \rho + \rho_A$ as closely as the run with no Boris follows its own, and halves its error when the step is halved (the flux update reads the velocity of the start of each solve, so the coupling is first order). The Boris momentum and the radiation momentum together are conserved to round-off, and $E_B$ with the radiation energy to the tolerance of the energy iteration ($10^{-9}$ relative per solve), less the kinetic energy that the IMEX stage combination drops ([Boris correction](boris.md#the-radiation-force)); the lag of the work term changes neither; the physical energy is not, by $\tfrac12\rho_A(u_0^2 - u^2)$, the share of the work that goes to $\tfrac12\rho_A u^2$. Given to $\rho\mathbf u$, the impulse makes the corrected gas slow as if it had no extra inertia.

### What the Boris unit tests check

- the characteristic speeds against the roots of $(\gamma_A\lambda - u_n)(\lambda - u_n) = c_k^2$, and the adaptive rule: never above the floor, finite for any step, no inertia without a field;
- the two-inertia HLL, LLF and HLLD fluxes: the physical flux for a uniform state with any pair of inertias, the ideal flux with no inertia, HLLD equal to HLL with its blending weight at zero, a stationary contact and rotational discontinuity kept exact;
- $c_{B0} = \infty$ equal to ideal MHD to the bit, a uniform flow at $\rho_A/\rho = 10^{16}$ that keeps its velocity, a contact between dense ideal gas and light gas at $\gamma_A \sim 10^3$ that moves with velocity, pressure and field uniform to round-off, and one step that conserves the Boris variables on a periodic box;
- no cell above the step's budget, and a fast wave that is stable at $0.98$ times the stability boundary and grows at $1.02$;
- 2D equal to the thin periodic 3D box, $\nabla\cdot\mathbf b$ at round-off and no repair with every reconstruction and integrator, outflow boundaries, and a checkpoint from which a run continues to the bit;
- waves on a moving background at their closed-form speeds, converging at second order;
- momentum sources: a magnetised periodic isothermal atmosphere with $\gamma_A$ up to 15 in its light half drifts no more than 1.5 times as much as with no Boris (kicking $\rho\mathbf u$ drives Mach numbers of 2); a Jeans wave along the field follows $\omega^2 = (c_s^2k^2 - 4\pi G\rho_0)/\gamma_A$; $c_{B0} = \infty$ with gravity or a user's source equals the run with no Boris to the bit; a constant acceleration through `strang_sources` equals `external_gravity`; each kick keeps the internal energy and adds its work to $E_B$; a run with gravity continues from a checkpoint to the bit;
- Brio-Wu against Quokka's Boris branch with both corrections, to $10^{-11}$;
- radiation: the drag of the problem above in two groups as in grey; over 200 steps $\sum[\mathbf m_B + \mathbf F/(c\hat c)]$ conserved to $10^{-14}$ and $\sum[E_B + (c/\hat c)E]$ to $10^{-7}$, grey, in two groups and with dust; $c_{B0} = \infty$ with radiation equal to the run with no Boris to the bit, grey with the stability-bound $\hat c$ and the terms of order $v/c$, and in two groups with and without them; a radiating Orszag-Tang vortex with the adaptive correction, about half its cells corrected, with no repair and every step conserving $\sum[\mathbf m_B + \mathbf F/(c\hat c)]$ to $10^{-13}$; the momentum block of the stability-bound $\hat c$ with the gas inertia $\rho + \rho_A$: at $\rho_A = \infty$ equal to a gas that cannot move, and at $\rho_A = 1$ equal to the limiter's formula with the inertia ratio taken at $\rho + \rho_A$, not at $\rho + 2\rho_A$;
- photoionization chemistry with the correction: $c_{B0} = \infty$ equal to the run with no Boris to the bit, and a box with $\gamma_A$ from 85 to 124 that burns with no repair;
- the refusal of a correction without MHD or with $c_{B0} \le 0$.

## 7. Cold compression in a strong field

The [cold compression](tests-hydrodynamics.md#cold-compression) with MHD: gas at a plasma $\beta$ of $10^{-7}$, whose internal energy is lost in the magnetic energy, with the [dual energy formalism](hydrodynamics.md#dual-energy) and without.

| Setup | |
|:---|:---|
| Physics | MHD, HLLD, PPM, SSP-RK2, $\gamma = 5/3$, with and without `DualEnergy` and an adaptive Boris correction with $c_{B0} = 5$ |
| Domain | $[0, 1]$, 64 cells |
| Initial condition | $\rho = 1$, $u = \sin 2\pi x$, $p = 6\times10^{-7}$, $\mathbf b = (3, 3, 0)/\sqrt2$ |
| Boundary conditions | periodic |
| Evolution | $t = 0$ to 0.1; Courant number 0.3, and 0.9 with the Boris correction |
| Reference | $K = p/\rho^\gamma$ stays at its initial value $K_0$ in every cell: there is no shock |
| Run | [`cold_compression`](reference/problems.qmd#cold_compression)`(n = 64, field = 3, dual_energy = DualEnergy())` |

| method | Boris | range of $K/K_0$ | floor repairs | energy change |
|:---|:---|---:|---:|---:|
| total energy only | no Boris | $10^{-9}$ to 1260 | 1984 | $5.5\times10^{-5}$ |
| total energy only | adaptive Boris correction | 757 to 3320 | 732 | $7.2\times10^{-3}$ |
| `DualEnergy()` | no Boris | $1 \pm 1.3\times10^{-9}$ | 0 | $-3.4\times10^{-5}$ |
| `DualEnergy()` | adaptive Boris correction | $1 \pm 6.2\times10^{-10}$ | 0 | $6.9\times10^{-3}$ |

The energy change with the Boris correction is the correction's own, which does not conserve the physical energy ([Boris correction](boris.md)).

## 8. What the unit tests check

The unit tests check:

- $\nabla\cdot\mathbf b$ below $10^{-13}$ after many steps, with the three solvers and every reconstruction and tableau, in 2D and in 3D;
- conservation of mass, momentum and energy on a periodic box, and a uniform oblique state preserved;
- periodic face images that stay equal to the bit, and the same shock tube along $x$, $y$ and $z$;
- 1D and 2D runs equal to thin periodic 3D boxes, and periodic face images that stay equal to the bit with noisy 2D data, which pins how far into the ghost cells the Riemann solves reach;
- a static current-free field at rest in an outflow box, and an Orszag-Tang run at plasma $\beta \approx 0.3$ that needs the floors;
- HLLD's flux exact at a stationary contact and a rotational discontinuity, a contact that stays sharp with HLLD and smears with HLL and LLF, HLL equal to HLLD with its blending weight at zero, and LD04 equal to the HLL flux of $b_t$ in 1D;
- radiation and chemistry steps in a magnetised cell that give the internal energy of the same run without a field;
- a checkpoint, which holds the face-centred field as well as the cells, from which a run continues to the bit;
- the cold compression of section 7 with HLLD and LLF, `reconstruct_eint`, flattening and both Boris corrections: with `DualEnergy` $K$ within $10^{-6}$ of $K_0$ and no floor repair;
- the comparisons with Quokka and the convergence of sections 1 to 4 (section 4 from $n = 16$ to 32 with the default scheme at a Courant number of 0.4, and its error at the default 0.9), and a 2D comparison: Quokka's `OrszagTang` with PCM for 40 steps, which this code reproduces to $2\times10^{-15}$ (with PPM they differ by $2\times10^{-3}$; the PPM kernels are the same, and Quokka's flattening, whose shock detector can fire at pressure extrema at this resolution, is the likely cause; `flattening = true` has not been compared with Quokka in 2D).

## References

- Brio, M. & Wu, C. C. 1988, J. Comput. Phys., 75, 400.
- Felker, K. G. & Stone, J. M. 2018, J. Comput. Phys., 375, 1365.
- Gardiner, T. A. & Stone, J. M. 2005, J. Comput. Phys., 205, 509.
- Gardiner, T. A. & Stone, J. M. 2008, J. Comput. Phys., 227, 4123.
- He, C.-C. 2026, An adaptive Boris correction for magnetohydrodynamics, arXiv:2612.00378.
- Matsumoto, T., Miyoshi, T. & Takasao, S. 2019, ApJ, 874, 37.
- Kriel, N., Cole-Kodikara, E., Wibking, B., Krumholz, M. R., He, C.-C., Sarkar, A. & Li, P. S. 2026, arXiv:2609.10816 (Quokka's MHD module).
- Londrillo, P. & Del Zanna, L. 2004, J. Comput. Phys., 195, 17.
- Mignone, A. & Del Zanna, L. 2021, J. Comput. Phys., 424, 109748.
- Minoshima, T. & Miyoshi, T. 2021, J. Comput. Phys., 446, 110639.
- Miyoshi, T. & Kusano, K. 2005, J. Comput. Phys., 208, 315.
- Orszag, S. A. & Tang, C.-M. 1979, J. Fluid Mech., 90, 129.
- Ryu, D. & Jones, T. W. 1995, ApJ, 442, 228.
- Stone, J. M., Gardiner, T. A., Teuben, P., Hawley, J. F. & Simon, J. B. 2008, ApJS, 178, 137.
- Stone, J. M., Mullen, P. D., Fielding, D., et al. 2024, AthenaK: a performance-portable version of the Athena++ AMR framework, arXiv:2409.16053.
- Torrilhon, M. 2002, Exact solver and uniqueness conditions for Riemann problems of ideal magnetohydrodynamics, Research Report 2002-06, Seminar for Applied Mathematics, ETH Zürich.
- Toth, G. 2000, J. Comput. Phys., 161, 605.
- AthenaK, `src/pgen/tests/linear_wave.cpp` and `inputs/tests/linear_wave_mhd.athinput`, commit c5a0d7f (github.com/IAS-Astrophysics/athenak).
- Quokka, `src/hydro/mhd_system.hpp`, `src/hydro/HLLD.hpp` and `src/hydro/LLF_mhd.hpp`.
