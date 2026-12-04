# Magnetohydrodynamics test problems

The test problems of the MHD module and of the Boris correction, each with its setup, its reference solution and its results, then the properties the unit tests check. The equations and the method are in [Magnetohydrodynamics](mhd.md). All the test problems are listed in [Test problems](verification.md).

The figures and the numbers in the tables are made by `julia --project=. -t auto docs/make_figures.jl mhd`, about half a minute on 8 threads.

## 1. Brio-Wu shock tube

A Riemann problem with every MHD wave but the rotational one, compared against Quokka run with the same scheme and the same time step.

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

All seven MHD waves, with a field out of the plane of the jump.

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
| Domain | $[0, 2]\times[0, 1]$, $2n \times n$ cells, periodic |
| Initial condition | along $\mathbf k = 2\pi(1/2, 1)$: $\rho = 1$, $p = 0.1$, $b_\parallel = 1$, $u_\parallel = 0$; across it $\mathbf b_\perp = 0.1(\sin\phi, \cos\phi)$, $\mathbf u_\perp = -\mathbf b_\perp$, $\phi = \mathbf k\cdot\mathbf x$; $\mathbf b_\perp$ from a vector potential |
| Evolution | one period, $t = 2/\sqrt5$; SSPRK2 |
| Reference | the initial condition |
| Run | [`alfven_wave`](reference/problems.qmd#alfven_wave)`(n = 64, reconstruction = PLM(Sweby(1.5)), integrator = SSPRK2())` |

![The $L_1$ error of $b_z$ after one period, over the amplitude.](figures/mhd_alfven.png)

| $n$ | PLM | order | PPM | order |
|---:|---:|---:|---:|---:|
| 16 | $7.27\times10^{-2}$ | | $4.71\times10^{-2}$ | |
| 32 | $2.58\times10^{-2}$ | 1.49 | $1.23\times10^{-2}$ | 1.94 |
| 64 | $7.05\times10^{-3}$ | 1.87 | $3.20\times10^{-3}$ | 1.94 |
| 128 | $1.77\times10^{-3}$ | 2.00 | $8.24\times10^{-4}$ | 1.96 |

Both converge at second order, the order of SSPRK2.

## 4. Orszag-Tang vortex

Interacting MHD shocks in 2D; the test of robustness and of $\nabla\cdot\mathbf b$.

| Setup | |
|:---|:---|
| Physics | MHD, HLLD, $\gamma = 5/3$ |
| Domain | $[0, 1]^2$, $256^2$ cells, periodic |
| Initial condition | $\rho = 25/(36\pi)$, $p = 5/(12\pi)$, $\mathbf u = (-\sin 2\pi y, \sin 2\pi x)$, $\mathbf b = (-\sin 2\pi y, \sin 4\pi x)/\sqrt{4\pi}$ |
| Evolution | $t = 0$ to 0.5; SSPRK2; PPM; Courant number 0.4 |
| Reference | none; Quokka's `OrszagTang` is the same vortex shifted by half the box |
| Run | [`orszag_tang`](reference/problems.qmd#orszag_tang)`(n = 256, integrator = SSPRK2())` |

![Orszag-Tang at t = 0.5: density, pressure and magnetic pressure.](figures/mhd_orszag_tang.png)

| steps | $\max\lvert\nabla\cdot\mathbf b\rvert\,\Delta x/\max\lvert\mathbf b\rvert$ | mass drift | energy drift | floor repairs |
|---:|---:|---:|---:|---:|
| 1440 | $1.5\times10^{-14}$ | $2.3\times10^{-13}$ | $1.9\times10^{-14}$ | 0 |

## 5. Boris correction

The figures and the numbers in the tables are made by `julia --project=. -t auto docs/make_figures.jl boris`. Settings: PPM of the specific internal energy with shock flattening (`reconstruct_eint = true, flattening = true`, as Quokka), SSP-RK2, HLLD, CFL number 0.3, $\gamma = 5/3$; "ideal" is `GlobalBoris(Inf)`. The paper's own pulse runs reconstruct the pressure instead, because with the specific internal energy a corrected contact with a transverse field is unstable (a fast pulse); the Alfvén pulse below has no transverse field at the contact, so both reconstructions are safe for it.

### Boris: a magnetised low-density region at rest

The case the adaptive correction is built for: the light gas sets the step of ideal MHD while the dynamics happens in the dense gas.

| Setup | |
|:---|:---|
| Physics | MHD with the Boris correction, $c_{B0} = 2$ |
| Domain | $[0, 3]$, outflow, 256 cells per unit length |
| Initial condition | $\rho = 1$ for $x < 0.5$, $10^{-4}$ above; $b_x = 1$, uniform $p$ with $c_s = 0.1$ in the dense gas; an Alfvén pulse $b_y = 10^{-6}\exp[-(x - 0.15)^2/(2\cdot0.03^2)]$, the right-going eigenmode of the dense gas: $v_y = -b_y/\sqrt{\gamma_A}$, with $\gamma_A = 1$ for ideal MHD and the adaptive correction |
| Evolution | to $t = 0.2$, before the pulse reaches the light gas |
| Reference | the pulse moved at $v_A = 1$ |
| Run | [`boris_pulse`](reference/problems.qmd#boris_pulse)`(rho_low = 1e-4, boris = AdaptiveBoris(2.0))` |

![The pulse at t = 0.2.](figures/boris_pulse.png)

| Run | Steps | $L_1$ error of $b_y$ in the dense gas |
|:---|---:|---:|
| ideal | 17152 | 0.83% |
| global | 343 | 54.9% |
| adaptive | 343 | 0.83% |

The adaptive correction leaves the dense gas ideal ($\gamma_A = 1$ there) and has the error of ideal MHD at the step count of the global correction, 50 times fewer steps than ideal MHD. The global correction slows the pulse in the dense gas, where no correction is needed.

### Boris: Brio-Wu shock tube

The shock tube of Brio & Wu (1988) with $\gamma = 5/3$, as Matsumoto, Miyoshi & Takasao (2019) run it: the light right half ($v_A = 3.5$) needs the correction, the dense left half less.

| Setup | |
|:---|:---|
| Physics | MHD with the Boris correction, $c_{B0} = 2$ |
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

### What the Boris unit tests check

- the characteristic speeds against the roots of $(\gamma_A\lambda - u_n)(\lambda - u_n) = c_k^2$, and the adaptive rule: never above the floor, finite for any step, no inertia without a field;
- the two-inertia HLL, LLF and HLLD fluxes: the physical flux for a uniform state with any pair of inertias, the ideal flux with no inertia, HLLD equal to HLL with its blending weight at zero, a stationary contact and rotational discontinuity kept exact;
- $c_{B0} = \infty$ equal to ideal MHD to the bit, a uniform flow at $\rho_A/\rho = 10^{16}$ that keeps its velocity, a contact between dense ideal gas and light gas at $\gamma_A \sim 10^3$ that moves with velocity, pressure and field uniform to round-off, and one step that conserves the Boris variables on a periodic box;
- no cell above the step's budget, and a fast wave that is stable at $0.98$ times the stability boundary and grows at $1.02$;
- 2D equal to the thin periodic 3D box, $\nabla\cdot\mathbf b$ at round-off and no repair with every reconstruction and integrator, outflow boundaries, and a checkpoint from which a run continues to the bit;
- waves on a moving background at their closed-form speeds, converging at second order;
- Brio-Wu against Quokka's Boris branch with both corrections, to $10^{-11}$;
- the refusal of radiation, chemistry, self-gravity and `strang_sources`.

## 6. What the unit tests check

The unit tests check properties rather than tuned numbers:

- $\nabla\cdot\mathbf b$ below $10^{-13}$ after many steps, with the three solvers and every reconstruction and tableau, in 2D and in 3D;
- conservation of mass, momentum and energy on a periodic box, and a uniform oblique state preserved;
- periodic face images that stay equal to the bit, and the same shock tube along $x$, $y$ and $z$;
- 1D and 2D runs equal to thin periodic 3D boxes, and periodic face images that stay equal to the bit with noisy 2D data, which pins how far into the ghost cells the Riemann solves reach;
- a static current-free field at rest in an outflow box, and an Orszag-Tang run at plasma $\beta \approx 0.3$ that needs the floors;
- HLLD's flux exact at a stationary contact and a rotational discontinuity, a contact that stays sharp with HLLD and smears with HLL and LLF, HLL equal to HLLD with its blending weight at zero, and LD04 equal to the HLL flux of $b_t$ in 1D;
- radiation and chemistry steps in a magnetised cell that give the internal energy of the same run without a field;
- a checkpoint, which holds the face-centred field as well as the cells, from which a run continues to the bit;
- the comparisons with Quokka and the convergence of sections 1 to 3, and a 2D comparison: Quokka's `OrszagTang` with PCM for 40 steps, which this code reproduces to $2\times10^{-15}$ (with PPM they differ by $2\times10^{-3}$; the PPM kernels are the same, and Quokka's flattening, whose shock detector can fire at pressure extrema at this resolution, is the likely cause; `flattening = true` has not been compared with Quokka in 2D).

## References

- Brio, M. & Wu, C. C. 1988, J. Comput. Phys., 75, 400.
- Felker, K. G. & Stone, J. M. 2018, J. Comput. Phys., 375, 1365.
- Gardiner, T. A. & Stone, J. M. 2005, J. Comput. Phys., 205, 509.
- Kriel, N., Cole-Kodikara, E., Wibking, B., Krumholz, M. R., He, C.-C., Sarkar, A. & Li, P. S. 2026, arXiv:2609.10816 (Quokka's MHD module).
- Londrillo, P. & Del Zanna, L. 2004, J. Comput. Phys., 195, 17.
- Mignone, A. & Del Zanna, L. 2021, J. Comput. Phys., 424, 109748.
- Minoshima, T. & Miyoshi, T. 2021, J. Comput. Phys., 446, 110639.
- Miyoshi, T. & Kusano, K. 2005, J. Comput. Phys., 208, 315.
- Orszag, S. A. & Tang, C.-M. 1979, J. Fluid Mech., 90, 129.
- Ryu, D. & Jones, T. W. 1995, ApJ, 442, 228.
- Toth, G. 2000, J. Comput. Phys., 161, 605.
- Quokka, `src/hydro/mhd_system.hpp`, `src/hydro/HLLD.hpp` and `src/hydro/LLF_mhd.hpp`.
