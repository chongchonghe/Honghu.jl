# Hydrodynamics test problems

The test problems of the hydrodynamics module, each with its setup, its reference solution and its results, then the properties the unit tests check. The equations and the method are in [Hydrodynamics](hydrodynamics.md). All the test problems are listed in [Test problems](verification.md).

Every problem here solves the Euler equations of an ideal gas, $p = (\gamma - 1)\rho e$, with no source terms. Unless a row says otherwise, the scheme is the default of [`Simulation`](reference/simulation.qmd#Simulation): the HLLC Riemann solver, PPM reconstruction of the primitive variables, SSP-RK2 in time, and a Courant number of 0.3 per active direction (0.9 in 3D, 0.6 in 2D, 0.3 in 1D).

## 1. Sod shock tube

The shock tube of Sod (1978): a left-moving rarefaction, a contact and a right-moving shock, against the exact solution.

| Setup | |
|:---|:---|
| Physics | hydrodynamics, HLLC, PPM, SSP-RK2, $\gamma = 1.4$ |
| Domain | $[0, 1]$, 64, 128 and 256 cells |
| Initial condition | $(\rho, u, p) = (1, 0, 1)$ for $x < 0.5$ and $(0.125, 0, 0.1)$ for $x > 0.5$ |
| Boundary conditions | outflow |
| Evolution | $t = 0$ to 0.2; Courant number 0.3 |
| Reference | the exact solution of the Riemann problem (Toro 2009, ch. 4), [`sod_exact`](reference/problems.qmd#sod_exact) |
| Run | [`sod_shock_tube`](reference/problems.qmd#sod_shock_tube)`(n = 256)` |

![Sod at t = 0.2 with 256 cells: Honghu (dots) against the exact solution (line).](figures/sod.png)

| $n$ | relative $L_1$ error of $\rho$ | floor repairs |
|---:|---:|---:|
| 64 | $9.97\times10^{-3}$ | 0 |
| 128 | $4.77\times10^{-3}$ | 0 |
| 256 | $2.46\times10^{-3}$ | 0 |

The error halves when the resolution doubles: with discontinuities in the solution, first order is the best any scheme can do.

## 2. Smooth advection: order of accuracy

A sine wave in density carried once across a periodic box. It measures the order of accuracy of each reconstruction.

| Setup | |
|:---|:---|
| Physics | hydrodynamics, HLLC, PCM, PLM (monotonised central limiter) or PPM, SSP-RK3 (so that the time error does not limit the order), $\gamma = 5/3$ |
| Domain | $[0, 1]$, 16 to 256 cells |
| Initial condition | $\rho = 1 + 0.5\sin 2\pi x$, $u = 1$, $p = 1$ |
| Boundary conditions | periodic |
| Evolution | one crossing, $t = 0$ to 1; Courant number 0.3 |
| Reference | the initial condition |
| Run | [`smooth_advection`](reference/problems.qmd#smooth_advection)`(n = 64, reconstruction = PPM(), integrator = SSPRK3())` |

With $u$ and $p$ uniform, the momentum and energy equations hold identically, and the continuity equation becomes $\partial_t\rho + u\,\partial_x\rho = 0$. So the exact solution is the initial profile carried at speed $u$, $\rho(x, t) = \rho(x - ut, 0)$, a contact wave with no pressure jump. After $t = 1/u$ the state equals the initial one, and on a smooth profile the $L_1$ error of a scheme of order $q$ falls as $\Delta x^q$.

![The $L_1$ error of $\rho$ against resolution, with reference slopes of order 1, 2 and 3.](figures/convergence.png)

| $n$ | PCM | PLM | PPM |
|---:|---:|---:|---:|
| 16 | $2.27\times10^{-1}$ | $2.78\times10^{-2}$ | $2.43\times10^{-2}$ |
| 32 | $1.47\times10^{-1}$ | $9.96\times10^{-3}$ | $5.42\times10^{-3}$ |
| 64 | $8.45\times10^{-2}$ | $3.01\times10^{-3}$ | $1.31\times10^{-3}$ |
| 128 | $4.55\times10^{-2}$ | $8.08\times10^{-4}$ | $2.94\times10^{-4}$ |
| 256 | $2.36\times10^{-2}$ | $2.05\times10^{-4}$ | $6.19\times10^{-5}$ |
| order, last two | 0.95 | 1.98 | 2.25 |

Relative $L_1$ errors. PCM and PLM converge at first and second order. PPM stops below third order because its monotonicity constraint, that of Colella & Woodward (1984), flattens the parabola at the two extrema of the sine wave, a known property of that limiter at smooth extrema (Colella & Sekora 2008).

## 3. Kelvin-Helmholtz instability

A dense slab sheared against the gas around it, in 2D. There is no reference solution: the test is that the two shear layers roll up into vortices from a single seeded mode, with mass, momentum and energy conserved exactly on the periodic box.

| Setup | |
|:---|:---|
| Physics | hydrodynamics, HLLC, PPM, SSP-RK2, $\gamma = 1.4$ |
| Domain | $[0, 1]^2$, $256^2$ cells |
| Initial condition | see below |
| Boundary conditions | periodic |
| Evolution | $t = 0$ to 2; Courant number 0.6 |
| Reference | none |
| Run | [`kelvin_helmholtz`](reference/problems.qmd#kelvin_helmholtz)`(n = 256)` |

The initial condition is the smoothly seeded form of Springel (2010). The slab $\lvert y - 1/2\rvert < 1/4$ moves to the right and the gas around it to the left, at uniform pressure:

$$\rho = \begin{cases} 2 & \lvert y - 1/2\rvert < 1/4 \\ 1 & \text{otherwise}\end{cases}, \qquad u_x = \begin{cases} +1/2 & \lvert y - 1/2\rvert < 1/4 \\ -1/2 & \text{otherwise}\end{cases}, \qquad p = 2.5.$$

The two interfaces are sharp. A single mode of wavelength $1/2$ is seeded in the transverse velocity, confined to the interfaces by Gaussians of width $\sigma = 0.05$:

$$u_y = 0.1\,\sin(4\pi x)\left[\exp\!\left(-\frac{(y - 1/4)^2}{2\sigma^2}\right) + \exp\!\left(-\frac{(y - 3/4)^2}{2\sigma^2}\right)\right].$$

The sound speed is 1.3 in the slab and 1.9 outside, so the shear flow, with a velocity jump of 1, is subsonic.

![The density of the Kelvin-Helmholtz instability at t = 0.8, 1.4 and 2.0, on 256^2 cells.](figures/kh.png)

Each interface rolls up into two vortices, one per wavelength of the seed, with smaller secondary vortices on their arms; by $t = 2$ each layer has mixed the two gases over a width of about $1/4$.

## 4. Sedov blast

A point explosion in 3D, whose shock must stay spherical on a Cartesian grid and follow the similarity solution.

| Setup | |
|:---|:---|
| Physics | hydrodynamics, HLLC, PPM, SSP-RK2, $\gamma = 5/3$ |
| Domain | $[-0.5, 0.5]^3$, $96^3$ cells |
| Initial condition | $\rho_0 = 1$, at rest, $p = 10^{-5}$; in the cells whose centre lies within $r_0 = 3.5\,\Delta x$ of the origin, $p = (\gamma - 1)E/V_0$ with $E = 1$ and $V_0$ the volume of those cells (160 cells at $96^3$), so that the energy deposited is $E$ exactly |
| Boundary conditions | outflow |
| Evolution | $t = 0$ to 0.05; Courant number 0.9 |
| Reference | the Sedov-Taylor radius $R = \xi_0\,(E t^2/\rho_0)^{1/5}$, $\xi_0 = 1.152$ |
| Run | [`sedov_blast`](reference/problems.qmd#sedov_blast)`(n = 96)` |

Once the shock has swept up much more mass than the explosion held, and while it is still strong, the flow forgets $r_0$ and the ambient pressure. It then depends on two parameters only, the energy $E$ and the ambient density $\rho_0$, besides $r$ and $t$. The only length made from $E$, $\rho_0$ and $t$ is $(Et^2/\rho_0)^{1/5}$, so the shock radius must be

$$R(t) = \xi_0\left(\frac{E t^2}{\rho_0}\right)^{1/5}, \qquad \dot R = \frac{2}{5}\frac{R}{t},$$

with $\xi_0$ a number that depends on $\gamma$ alone (Taylor 1950; Sedov 1959). Every profile is a function of $r/R(t)$ only. Just behind the shock the strong-shock jump conditions hold:

$$\rho_2 = \frac{\gamma + 1}{\gamma - 1}\,\rho_0 = 4\rho_0, \qquad u_2 = \frac{2\dot R}{\gamma + 1}, \qquad p_2 = \frac{2\rho_0\dot R^2}{\gamma + 1}.$$

The number $\xi_0$ follows from energy conservation. The energy inside the shock, $\int_0^R(\tfrac12\rho u^2 + p/(\gamma - 1))\,4\pi r^2\,\mathrm{d}r$, scales as $\rho_0 R^5/t^2$ for self-similar profiles, and equating it to $E$ gives $\xi_0 = 1.152$ for $\gamma = 5/3$ (1.033 for $\gamma = 1.4$).

At $t = 0.05$ the shock is at $R = 0.347$, 33 cells from the centre and inside the box. It moves at $\dot R = 2.8$, about 700 times the ambient sound speed of $4\times10^{-3}$, so the strong-shock limit holds. The measured radius is the distance from the origin to the centre of the densest cell on the line of cells along $+x$ through the centre of the box.

![The density in the mid-plane, and the density of every cell against its radius, with the Sedov-Taylor radius.](figures/sedov.png)

| $n$ | relative error of the shock radius | floor repairs |
|---:|---:|---:|
| 96 | $4.2\times10^{-3}$ | 0 |

The density peak lies 0.4% inside the similarity radius, a seventh of a cell. Every cell falls on one radial profile, so the grid leaves no visible imprint on the blast. The peak density is about 3.1, below the jump value of 4, because the scheme spreads the shock over a few cells while the post-shock density falls steeply behind it.

## 5. Linear sound wave in 3D

The linear-wave convergence test of Athena (Stone et al. 2008; Gardiner & Stone 2008) as AthenaK sets it up: an exact eigenmode of the linearised equations travelling obliquely to all three axes, compared after one period with the initial condition. It is also the problem of AthenaK's performance table (Stone et al. 2024), on which [Performance](performance.md#speed-against-athenak) measures Honghu.

| Setup | |
|:---|:---|
| Physics | hydrodynamics, ideal gas, $\gamma = 5/3$ |
| Domain | $[0, 3]\times[0, 1.5]\times[0, 1.5]$, $2n\times n\times n$ cubic cells, $n$ = 16, 32, 64 and 128 |
| Initial condition | $\mathbf W(\mathbf x) = \mathbf W_0 + A\sin(\mathbf k\cdot\mathbf x)\,\mathbf R_0$ at each cell centre, in the primitive variables $\mathbf W = (\rho, u_\parallel, u_{\perp 1}, u_{\perp 2}, p)$ of the frame of the wave; background $\rho_0 = 1$, $p_0 = 0.6$, $\mathbf u_0 = 0$ (sound speed $a = 1$); $\mathbf R_0 = (1, -a/\rho_0, 0, 0, a^2) = (1, -1, 0, 0, 1)$, the left-going sound wave; $A = 10^{-6}$; $\mathbf k = 2\pi(1, 2, 2)/3$ |
| Boundary conditions | periodic |
| Evolution | one period, $t = \lambda/a = 1$; SSPRK2; PLM of the primitive variables with the van Leer limiter, LLF and a Courant number of 0.9 in Honghu's sum over directions (AthenaK's 0.3 of the minimum over directions, on cubic cells); or Honghu's default, PPM and HLLC, at the same 0.9 and at 0.4 |
| Reference | the initial condition |
| Run | [`linear_wave`](reference/problems.qmd#linear_wave)`(n = 64, amplitude = 1e-6, reconstruction = PLM(VanLeer()), riemann = LLF(), cfl = 0.9)` |

The wave vector is AthenaK's: the unit vector $\hat{\mathbf k} = (\cos\alpha_2\cos\alpha_3, \cos\alpha_2\sin\alpha_3, \sin\alpha_2)$ with $\tan\alpha_3 = L_x/L_y = 2$ and $\tan\alpha_2 = (L_x\cos\alpha_3 + L_y\sin\alpha_3)/(2L_z) = 2/\sqrt5$, which gives $\hat{\mathbf k} = (1, 2, 2)/3$, and the wavelength $\lambda$ the smallest projection of a side of the box on $\hat{\mathbf k}$, here $\lambda = 1$ on all three. So $\mathbf k\cdot\mathbf x/2\pi = x/3 + 2y/3 + 2z/3$, one wavelength across each side, and the mode is periodic in the box. A primitive vector of the frame of the wave is rotated to the grid by $u_x = u_\parallel\cos\alpha_2\cos\alpha_3 - u_{\perp 1}\sin\alpha_3 - u_{\perp 2}\sin\alpha_2\cos\alpha_3$, $u_y = u_\parallel\cos\alpha_2\sin\alpha_3 + u_{\perp 1}\cos\alpha_3 - u_{\perp 2}\sin\alpha_2\sin\alpha_3$, $u_z = u_\parallel\sin\alpha_2 + u_{\perp 2}\cos\alpha_2$.

The wave moves along $-\hat{\mathbf k}$ at $a$, and after one period the exact solution is the initial state again. The error is AthenaK's: for each conserved variable $q$ (density, three momenta, total energy) the $L_1$ norm $\epsilon_q = N^{-1}\sum_{\rm cells}|q - q_0|$ over the $N$ cells, and the RMS of these, $(\sum_q\epsilon_q^2)^{1/2}$, here divided by $A$. AthenaK's input file has $A = 10^{-3}$; then the nonlinear steepening of the wave in one period, of relative order $\tfrac12(\gamma + 1)Aka t = \tfrac43\cdot 2\pi A \approx 8\times10^{-3}$, is as large as the truncation error at $n = 128$, so the convergence runs take $A = 10^{-6}$. The performance runs keep $10^{-3}$, which costs the same.

![The RMS of the $L_1$ errors after one period, over the amplitude, against $n$; left the sound wave, right the fast wave of [the MHD version](tests-mhd.md#linear-fast-wave-in-3d).](figures/linear_wave.png)

| $n$ | PLM (van Leer), LLF, 0.9 | order | Honghu's default (PPM, HLLC, 0.9) | order | PPM, HLLC, 0.4 | order |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | $2.22\times10^{-1}$ |  | $1.89\times10^{-1}$ |  | $1.54\times10^{-1}$ |  |
| 32 | $7.88\times10^{-2}$ | 1.49 | $6.93\times10^{-2}$ | 1.45 | $4.32\times10^{-2}$ | 1.84 |
| 64 | $2.24\times10^{-2}$ | 1.81 | $2.96\times10^{-2}$ | 1.23 | $1.22\times10^{-2}$ | 1.82 |
| 128 | $6.11\times10^{-3}$ | 1.88 | $1.65\times10^{-2}$ | 0.84 | $3.42\times10^{-3}$ | 1.83 |

The last figure of each column head is the Courant number. PLM with LLF at 0.9, and PPM with HLLC at 0.4, converge at close to second order, the order of SSPRK2. The default does not: at 0.9 its error is the smaller of the two at 0.9 up to $n = 32$, but its order falls to 0.84 between the two finest grids, where its error is 4.8 times that at 0.4 and 2.7 times that of PLM. The wave does not run away: over ten periods at $n = 32$ and 128 its amplitude decays and the error at 0.9 builds up no faster than in proportion to time, as it does at 0.4 (`notes/cfl-sweep/periods.jl`). For a smooth flow whose accuracy matters, use `cfl = 0.4`, or `integrator = SSPRK3()`, whose error at 0.9 is $2.5\times10^{-3}$ at $n = 128$, below that of SSP-RK2 at 0.4. No run has a floor repair.

## 6. Driven turbulence

Quokka's driven-turbulence test: gas at rest in a periodic box, stirred by [turbulence driving](hydrodynamics.md#turbulence-driving), whose velocity dispersion must settle at the target. It checks the forcing pattern against TurbGen, Quokka's generator, and the momentum the forcing gives the gas.

| Setup | |
|:---|:---|
| Physics | hydrodynamics, ideal gas with $\gamma = 1.001$ (Quokka's gas is isothermal; the heat of the dissipated turbulence raises the sound speed by at most 0.1%), turbulence driving |
| Domain | $[0, 1]^3$, $32^3$ cells |
| Initial condition | $\rho = 1$, $\mathbf v = 0$, $p = 1/\gamma$, so that the sound speed is 1 |
| Boundary conditions | periodic |
| Source | `TurbulentDriving`: target dispersion $\sigma_v = 0.2$ (Mach 0.2), paraboloid spectrum between $k = 2$ and 3 (in $2\pi/L$, 96 modes), $k_\mathrm{driv} = 2$, solenoidal weight 0.5, amplitude factor starting at 0.2 and adjusted from the volume-weighted dispersion, 10 patterns per turnover, seed 140281: Quokka's `inputs/Turbulence.toml` |
| Evolution | $t = 0$ to $4\,t_\mathrm{turb} = 10$, $t_\mathrm{turb} = L/(k_\mathrm{driv}\sigma_v)$ |
| Reference | the target, within Quokka's tolerance of 7.5%; the dispersion against time of Quokka's own run of the test (commit ee7e2ed80, `test/data/quokka/turbulence_vdisp.txt`); TurbGen's pattern, from `TurbGen.h` compiled on its own |
| Run | [`turbulent_box`](reference/problems.qmd#turbulent_box)`(n = 32)` |

![Top: the volume-weighted velocity dispersion against time, in turnover times, of Honghu and of Quokka, with the target and Quokka's tolerance. Bottom: the relative difference of the two.](figures/turbulence_vdisp.png)

The dispersion rises over the first turnover and overshoots, to 0.27 at $1.4\,t_\mathrm{turb}$: the amplitude is adjusted from $0.1\,t_\mathrm{turb}$ on, over a time of order $t_\mathrm{turb}$, and the gas responds over a turnover time too, so the adjustment lags the flow. It then relaxes towards the target. At $t = 4\,t_\mathrm{turb}$ it is 0.1921, 3.9% below the target and inside Quokka's 7.5%, after 1314 steps with no floor repair.

Quokka's run follows the same curve, through the same overshoot (0.261 against 0.266), and ends at 0.1916 against 0.1921. Until the first change of pattern, at $0.1\,t_\mathrm{turb}$, the two agree to better than 0.01%: at the default Courant number Honghu's step in gas at rest is Quokka's. Up to $t_\mathrm{turb}$ they stay within 0.6%. The steps matter there, because each code starts a new pattern, the first one nearly five times stronger, at its first call after the pattern's time, up to a step late, and with an amplitude adjusted from the dispersion of that moment: at $0.108\,t_\mathrm{turb}$ the difference is 0.2%, and 3.0% with half of Honghu's time step. After $t_\mathrm{turb}$ the curves stay within 2.1% of each other. The codes share the forcing but not the rest: Quokka's gas is isothermal, its hydrodynamics has an artificial viscosity of 0.1 in this test, and it takes 1524 steps.

The forcing is density-weighted, $\rho\mathbf a$, and its pattern has zero mean but its momentum does not, where the density correlates with it. The table runs the box for four turnover times at Mach 0.2 with the natural mix, and at Mach 2 with compressive driving, with and without `remove_mean_flow`, and gives the mean velocity of the gas, its momentum over its mass, against the dispersion:

| driving | `remove_mean_flow` | dispersion at $4\,t_\mathrm{turb}$ | mean gas velocity / dispersion | floor repairs |
|:---|:---|---:|---:|---:|
| Mach 0.2, natural mix | `false` (Quokka's default) | 0.192 | $3.6\times10^{-3}$ | 0 |
| Mach 0.2, natural mix | `true` (Honghu's default) | 0.192 | $1.1\times10^{-16}$ | 0 |
| Mach 2, compressive | `false` (Quokka's default) | 2.209 | $9.4\times10^{-2}$ | 0 |
| Mach 2, compressive | `true` (Honghu's default) | 2.183 | $2.8\times10^{-16}$ | 0 |

In weakly compressible turbulence the forcing gives the gas a bulk flow of 0.4% of its dispersion in four turnover times; in compressive driving at Mach 2, 9%, close to the 10% at which Quokka warns. Removing it leaves round-off, and changes the dispersion by 2% or less.

The cost, at $64^3$ with 96 modes on 8 threads of the CPU: a source call takes 0.8 ns of wall time per cell with the field kept, 51 ns when it evaluates the mode sum, as Quokka's does in every call; a step, with its two calls, takes 99 ns per cell with the field kept. On a GPU, `test/amdgpu/turbulence_gpu.jl` measures the same costs and the driving's share of a step ([its README](https://github.com/chongchonghe/Honghu.jl/tree/main/test/amdgpu)).

## 7. Cold compression

Cold gas that runs into itself at Mach 1000: a test of the [dual energy formalism](hydrodynamics.md#dual-energy), with a reference that is exact at every resolution.

| Setup | |
|:---|:---|
| Physics | hydrodynamics, HLLC, PPM, SSP-RK2, $\gamma = 5/3$, with and without `DualEnergy` |
| Domain | $[0, 1]$, 64, 128 and 256 cells |
| Initial condition | $\rho = 1$, $u = \sin 2\pi x$, $p = 1/(\gamma M^2) = 6\times10^{-7}$ with $M = 1000$ |
| Boundary conditions | periodic |
| Evolution | $t = 0$ to 0.1; Courant number 0.3 |
| Reference | $K = p/\rho^\gamma$ stays at its initial value $K_0$ in every cell |
| Run | [`cold_compression`](reference/problems.qmd#cold_compression)`(n = 128, dual_energy = DualEnergy())` |

The pressure is too small to act, so each parcel keeps its velocity and moves from $x_0$ to $x_0 + t\sin 2\pi x_0$. The parcels first meet at $t = 1/2\pi = 0.159$, at $x = 0.5$. Until then there is no shock, and the entropy of every parcel, the same at the start, is constant. At $t = 0.1$ the gas at the centre is compressed by $1/(1 - 0.2\pi) = 2.7$. The internal energy is about $10^{-6}$ of the peak kinetic energy, below the truncation error of $E$.

"Quokka's method" is the internal energy advected with the source $-p\,\partial_x u$ and used where $E - \rho u^2/2 \le 10^{-3}E$ in the cell. The step is Quokka's, whose second Runge-Kutta stage starts again from the old state with the mean fluxes and the old pressure; the fluxes are Honghu's, and the internal energy is reconstructed per volume, where Quokka's default is per mass; Quokka's flux correction is left out. The columns give the extremes of $K/K_0$, the cells where it is more than 10% off, the floor repairs and the relative change of the total energy.

| method | $n$ | min $K/K_0$ | max $K/K_0$ | wrong cells | floor repairs | energy change |
|:---|---:|---:|---:|---:|---:|---:|
| total energy only | 64 | 0.455 | $1.7\times10^{26}$ | 64 | 886 | $5.5\times10^{-6}$ |
| total energy only | 128 | 0.0449 | $1.7\times10^{26}$ | 128 | 1778 | $1.2\times10^{-5}$ |
| total energy only | 256 | 0.00227 | $1.7\times10^{26}$ | 252 | 3604 | $3.8\times10^{-6}$ |
| Quokka's method | 64 | 0.953 | $2.3\times10^{3}$ | 6 | 0 | $3.9\times10^{-4}$ |
| Quokka's method | 128 | 0.958 | 603 | 4 | 0 | $-7.8\times10^{-5}$ |
| Quokka's method | 256 | 0.0621 | 156 | 8 | 0 | $-4.5\times10^{-5}$ |
| `DualEnergy(eta = 1e-3)` | 64 | 1 | $2.1\times10^{3}$ | 4 | 0 | $1.2\times10^{-4}$ |
| `DualEnergy(eta = 1e-3)` | 128 | 1 | 432 | 2 | 0 | $-1.8\times10^{-4}$ |
| `DualEnergy(eta = 1e-3)` | 256 | 0.394 | 111 | 6 | 0 | $-5.9\times10^{-5}$ |
| `DualEnergy(eta = 3e-3)` | 64 | 1 | $1.6\times10^{3}$ | 2 | 0 | $-3.1\times10^{-4}$ |
| `DualEnergy(eta = 3e-3)` | 128 | 1 | 303 | 2 | 0 | $-2.1\times10^{-4}$ |
| `DualEnergy(eta = 3e-3)` | 256 | 1 | 1 | 0 | 0 | $-7.3\times10^{-5}$ |
| `DualEnergy()` | 64 | 1 | 1 | 0 | 0 | $-1.1\times10^{-3}$ |
| `DualEnergy()` | 128 | 1 | 1 | 0 | 0 | $-2.9\times10^{-4}$ |
| `DualEnergy()` | 256 | 1 | 1 | 0 | 0 | $-7.3\times10^{-5}$ |

With the total energy alone every cell is wrong at 64 and 128 cells, and 252 of 256 at the finest grid. Quokka's method and small thresholds fail where the velocity is close to zero: there the gas has little energy of its own, and the error that comes through the face from its faster neighbour passes the test as heat. The default threshold leaves no cell wrong at this Mach number, and the largest error of $K$ is round-off.

At lower Mach numbers the default is not enough. The range of $K/K_0$, and in brackets the cells more than 10% wrong:

| Mach | $n$ | total energy only | `DualEnergy()` | `DualEnergy(eta = 0.1)` |
|---:|---:|---:|---:|---:|
| 10 | 64 | 0.952 to 1.23 (4) | 0.952 to 1.23 (4) | 0.952 to 1.23 (4) |
| 10 | 128 | 0.988 to 1.06 (0) | 0.988 to 1.06 (0) | 0.988 to 1.06 (0) |
| 30 | 64 | 0.57 to 3.11 (38) | 0.57 to 3.10 (18) | 0.765 to 1 (2) |
| 30 | 128 | 0.892 to 1.59 (20) | 0.892 to 1.59 (20) | 0.892 to 1.44 (6) |
| 100 | 64 | 0.005 to $10^{24}$ (64) | 0.661 to 17.3 (4) | 1 to 1 (0) |
| 100 | 128 | $10^{-4}$ to $10^{24}$ (90) | 0.164 to 7.03 (10) | 1 to 1 (0) |
| 300 | 64 | 0.041 to $10^{25}$ (64) | 1 to 1 (0) | 1 to 1 (0) |
| 300 | 128 | 0.002 to $10^{25}$ (122) | 1 to 1 (0) | 1 to 1 (0) |

The price shows where there are shocks. The first table has Sod's tube (section 1) and its mirror image in a periodic box of length 2 with 512 cells, at rest and moving at $u_0 = 30$, where the post-shock internal energy is a fraction of a percent of the total; it gives the relative $L_1$ error of the pressure at $t = 0.1$. The second has the Sedov blast of section 4.

| method | $u_0 = 0$ | $u_0 = 30$ |
|:---|---:|---:|
| total energy only | $1.6\times10^{-3}$ | $6.8\times10^{-3}$ |
| Quokka's method | $1.6\times10^{-3}$ | $6.8\times10^{-3}$ |
| `DualEnergy(eta = 3e-3)` | $1.6\times10^{-3}$ | $7.2\times10^{-3}$ |
| `DualEnergy()` | $1.6\times10^{-3}$ | $8.5\times10^{-3}$ |

| Sedov blast | energy change, $32^3$ | $64^3$ | $128^3$ | shock front on the x axis, $128^3$ |
|:---|---:|---:|---:|---:|
| total energy only | $9\times10^{-13}$ | $-3\times10^{-14}$ | $7\times10^{-11}$ | 0.3532 |
| `DualEnergy(eta = 1e-3)` | $4.9\times10^{-5}$ | $2.9\times10^{-4}$ | not run | not run |
| `DualEnergy(eta = 3e-3)` | $-7.9\times10^{-4}$ | $-1.0\times10^{-3}$ | $-1.3\times10^{-3}$ | 0.3531 |
| `DualEnergy(eta = 0.1)` | $-0.70$ | $-0.91$ | not run | not run |
| `DualEnergy()` | $-1.1\times10^{-2}$ | $-2.0\times10^{-2}$ | $-3.5\times10^{-2}$ | 0.3515 |

The front is where the density has fallen halfway from its peak to the 1 ahead, interpolated between cells. The changes with the total energy only are the round-off of the sum over the cells. The energy lost by the blast grows with the resolution and does not converge away: the cold cell ahead of the shock gives up the first heat it receives, a fraction of the energy behind, in every shell the shock crosses. The shock radius goes as the fifth root of the energy, so the front with the default threshold is only 0.5% behind.

## 8. Single and mixed precision

The problems of sections 1 to 5 and Toro's shock tubes in the three [precisions](hydrodynamics.md#precision) of the hydrodynamic step: `Float64`, mixed (`flux_precision = Float32`: the conserved state in `Float64`, the reconstruction and the Riemann solver in `Float32`) and single (`T = Float32`).

| Setup | |
|:---|:---|
| Physics | hydrodynamics, HLLC, PPM, SSP-RK2 (SSP-RK3 for the advection) |
| Domain, initial and boundary conditions | those of sections 1 to 5; Toro's (2009, table 4.1) tests 2 to 5 on $[0, 1]$ with 200 cells and outflow boundaries |
| Evolution | the default Courant number, and 0.4 for the sound wave |
| Reference | the exact solutions; for the largest difference in the Sedov blast, the run in `Float64` |
| Run | any of the problems with `T = Float32` or `flux_precision = Float32`, such as `sod_shock_tube(n = 256, T = Float32)` |

| problem | `Float64` | mixed | single |
|:---|---:|---:|---:|
| Sod, 256 cells, $L_1$ error of $\rho$ | $1.3828\times10^{-3}$ | $1.3829\times10^{-3}$ | $1.3828\times10^{-3}$ |
| Sod, 4096 cells, $L_1$ error of $\rho$ | $1.2163\times10^{-4}$ | $1.2155\times10^{-4}$ | $1.2164\times10^{-4}$ |
| Toro 2 (123), 200 cells, $L_1$ error of $\rho$ | $4.3602\times10^{-3}$ | $4.3603\times10^{-3}$ | $4.3602\times10^{-3}$ |
| Toro 3 (blast), 200 cells, $L_1$ error of $\rho$ | $5.9973\times10^{-2}$ | $5.9973\times10^{-2}$ | $5.9973\times10^{-2}$ |
| Toro 4 (blast), 200 cells, $L_1$ error of $\rho$ | $5.3185\times10^{-2}$ | $5.3185\times10^{-2}$ | $5.3185\times10^{-2}$ |
| Toro 5 (collision), 200 cells, $L_1$ error of $\rho$ | $1.8360\times10^{-1}$ | $1.8361\times10^{-1}$ | $1.8360\times10^{-1}$ |
| Kelvin-Helmholtz, $128^2$, change of mass and energy | $1.4\times10^{-14}$ | $1.8\times10^{-14}$ | $1.2\times10^{-7}$ |
| Sedov blast, $96^3$, change of mass and energy | $9.5\times10^{-14}$ | $8.0\times10^{-14}$ | $1.9\times10^{-8}$ |
| Sedov blast, shock radius over the exact one | 1.0040 | 1.0040 | 1.0040 |
| Sedov blast, largest difference of $\rho$ over its peak |  | $6.0\times10^{-5}$ | $3.6\times10^{-5}$ |
| Density wave at Mach 10, rms error of $p$ | $5.5\times10^{-14}$ | $2.7\times10^{-6}$ | $3.3\times10^{-5}$ |
| Density wave at Mach 100, rms error of $p$ | $4.2\times10^{-12}$ | $2.9\times10^{-4}$ | $3.0\times10^{-3}$ |
| Density wave at Mach 300, rms error of $p$ | $4.1\times10^{-11}$ | $2.7\times10^{-3}$ | $2.5\times10^{-2}$ |
| Density wave at Mach 1000, rms error of $p$ | $4.9\times10^{-10}$ | $2.5\times10^{-2}$ | $3.5\times10^{-1}$ |
| Cold compression at Mach 1000 with `DualEnergy`, largest error of the entropy | $2.1\times10^{-10}$ | refused | $9.5\times10^{-2}$ |

The density wave is $\rho = 1 + 0.3\sin 2\pi x$ in gas of uniform pressure that moves at speed 1 along $(0.8, 0.6, 0)$, on 256 cells to $t = 0.2$; the pressure should stay uniform. No run has a floor repair but the one in single precision at Mach 1000, which has 2. With discontinuities in the flow the errors agree to 0.1%, and the conservation of the mixed runs is that of `Float64`. The figure shows where single precision ends.

![The error against resolution in the three precisions: a density wave carried once across the box, and the 3D sound wave of section 5 at two amplitudes.](figures/precision.png)

| problem, $n$ | `Float64` | mixed | single |
|:---|---:|---:|---:|
| Smooth advection, 16 | $2.431\times10^{-2}$ | $2.431\times10^{-2}$ | $2.431\times10^{-2}$ |
| Smooth advection, 64 | $1.307\times10^{-3}$ | $1.307\times10^{-3}$ | $1.307\times10^{-3}$ |
| Smooth advection, 256 | $6.186\times10^{-5}$ | $6.186\times10^{-5}$ | $6.257\times10^{-5}$ |
| Smooth advection, 1024 | $2.635\times10^{-6}$ | $4.257\times10^{-6}$ | $3.949\times10^{-5}$ |
| Sound wave, $A = 10^{-4}$, 16 | $1.542\times10^{-1}$ | $1.540\times10^{-1}$ | $1.544\times10^{-1}$ |
| Sound wave, $A = 10^{-4}$, 32 | $4.304\times10^{-2}$ | $4.270\times10^{-2}$ | $4.809\times10^{-2}$ |
| Sound wave, $A = 10^{-4}$, 64 | $1.226\times10^{-2}$ | $1.408\times10^{-2}$ | $1.899\times10^{-2}$ |
| Sound wave, $A = 10^{-6}$, 16 | $1.542\times10^{-1}$ | $2.124\times10^{-1}$ | $6.379\times10^{-1}$ |
| Sound wave, $A = 10^{-6}$, 32 | $4.319\times10^{-2}$ | $2.014\times10^{-1}$ | 1.213 |
| Sound wave, $A = 10^{-6}$, 64 | $1.219\times10^{-2}$ | $3.391\times10^{-1}$ | 1.804 |

The density wave converges in single precision until the round-off gathered over the run, $4\times10^{-5}$, exceeds the truncation error, beyond 256 cells. The sound wave of amplitude $10^{-4}$, the amplitude at which Kratos measures its mixed precision (Wang 2025, arXiv:2501.02317), converges to $n = 64$, with an error there 1.5 times that of `Float64`. A wave of $10^{-6}$ is only 8 to 17 units in the last place of the density: single precision loses it, and in mixed precision, whose fluxes are rounded, its error stays at 0.2 and above.

## 9. What the unit tests check

The unit tests check:

- smooth-advection convergence at the rates of section 2: 1 for PCM, 2 for PLM and 2.3 for PPM;
- second-order convergence of the 3D linear sound wave of section 5 with the default scheme at a Courant number of 0.4, from $n = 16$ to 32, its error at the default 0.9, and in 1D its convergence at the default 0.3, all without floor repairs;
- the default Courant number in gas moving along an axis at Mach 30 and 100, with and without a magnetic field: a sound wave with noise does not grow over 500 steps, and at 1.1 it does;
- in single and in mixed precision: Toro's five shock tubes with the tolerances of `Float64`, the same bits along $x$, $y$ and $z$, a uniform flow kept to the bit, the conservation of a Kelvin-Helmholtz box ($10^{-6}$ in single, $10^{-12}$ in mixed) on the CPU and on the device path, the Sedov blast against `Float64`, the convergence of a sound wave of amplitude $10^{-4}$, the clock and the mean density over $10^3$ steps and more, and a shock tube of interstellar gas in CGS units, the pressure of the density wave at Mach 100, the entropy of a cold compression at Mach 1000 in single precision with `DualEnergy`, no negative pressure in gas at the floor, and a run continued from a checkpoint to the bit;
- Toro's five shock tubes, including the "123" near-vacuum problem and both strong blasts, against the exact solution and without triggering positivity floors;
- conservation of mass, momentum, and total energy to $10^{-14}$ relative on periodic boundaries, and bitwise-comparable profiles when the same 1D problem is run along $x$, $y$, or $z$;
- the turbulence driving's pattern against TurbGen's (`TurbGen.h`, Quokka's copy, compiled on its own) for the band, paraboloid and power-law spectra in 1D, 2D and 3D, with OU updates, an amplitude factor and its adjustment to a given dispersion, to $10^{-14}$ of the field (measured $8\times10^{-16}$);
- the velocity dispersion weighted by volume and by mass against exact values, with a bulk flow that must not count, and that the amplitude is adjusted to the weighting asked for;
- the time step under driving at Mach 20 from rest, with $C = 0.4$: the Courant number after each step stays within 1.25 of $C$ (measured 1.003; 9.6 without the driving's limit) with no floor repair, and asking for the time step does not change the run;
- the projection of each mode: normal to $\mathbf k$ with solenoidal weight 1 and parallel to it with weight 0, to round-off;
- the stationary variance of the Ornstein-Uhlenbeck process, to 3% over 400 patterns (measured 0.4%);
- the driving with `remove_mean_flow` conserves momentum to round-off on a periodic box over whole steps with hydrodynamics and MHD, and in a single kick with the adaptive Boris correction (whose advance conserves $(\rho+\rho_A)\mathbf u$, not $\rho\mathbf u$); it changes neither the internal energy nor the magnetic field, and needs no floor repair; without it, the momentum it gives is the `bias` it reports;
- a run restarted from a checkpoint repeats an uninterrupted one to the bit, the random sequence included, and the $16^3$ box settles within Quokka's 7.5% of the target;
- on the device path (KernelAbstractions' CPU backend) the driven box agrees with the CPU to round-off after 30 steps and the same patterns;
- the cold compression of section 7 with PLM and PPM, HLLC and LLF: with `DualEnergy` $K$ within $10^{-8}$ of $K_0$ in every cell and no floor repair, where the total energy alone needs repairs; mass and momentum to $10^{-13}$ through the shock that follows, along each axis;
- `DualEnergy(eta = 0)` leaves the bits of runs with MHD, a Boris correction, scalars, gravity, turbulence driving, radiation, chemistry, sinks and a supernova; a gravity kick leaves the entropy alone, a heat source resets it, held boundaries carry it, and a restarted run repeats the bits.

## References

- Colella, P. & Sekora, M. D. 2008, J. Comput. Phys., 227, 7069.
- Colella, P. & Woodward, P. R. 1984, J. Comput. Phys., 54, 174.
- Gardiner, T. A. & Stone, J. M. 2008, J. Comput. Phys., 227, 4123.
- Sedov, L. I. 1959, Similarity and Dimensional Methods in Mechanics (New York: Academic Press).
- Sod, G. A. 1978, J. Comput. Phys., 27, 1.
- Springel, V. 2010, MNRAS, 401, 791.
- Stone, J. M., Gardiner, T. A., Teuben, P., Hawley, J. F. & Simon, J. B. 2008, ApJS, 178, 137.
- Stone, J. M., Mullen, P. D., Fielding, D., et al. 2024, AthenaK: a performance-portable version of the Athena++ AMR framework, arXiv:2409.16053.
- AthenaK, `src/pgen/tests/linear_wave.cpp` and `inputs/tests/linear_wave_hydro.athinput`, commit c5a0d7f (github.com/IAS-Astrophysics/athenak).
- Taylor, G. I. 1950, Proc. R. Soc. Lond. A, 201, 159.
- Toro, E. F. 2009, Riemann Solvers and Numerical Methods for Fluid Dynamics (Springer).
