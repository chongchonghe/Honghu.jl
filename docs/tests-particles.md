# Particle test problems

The test problems of the particle module, each with its setup, its reference solution and its results, then the properties the unit tests check. The equations and the method are in [Particles](particles.md). All the test problems are listed in [Test problems](verification.md).

The figures and the numbers in the tables, those of [§2.2 of Particles](particles.md#kick-drift-kick) included, are made by `julia --project=. -t 8 docs/make_figures.jl particles`, about a minute on 8 threads.

## 1. The mesh force and a circular binary

The force between two particles against Newton's, and two equal masses on a circular orbit, as Quokka's `BinaryOrbitCICGravityOnly`.

| Setup | |
|:---|:---|
| Physics | `Gravitating` particles, frozen gas of zero density (`hydro = false`), $G = 1$ |
| Domain | $[-1, 1]^3$ or $[-1, 1]^2$, $32^3$ or $32^2$ cells |
| Initial condition | force: a unit mass and a massless particle, $d$ apart along an axis or a face diagonal; binary: two unit masses at $x = \pm d/2$, $d$ = 4, 8 or 16 cells, moving along $\pm y$ at the circular speed $v$, the pair centred on a cell corner so that both sit on cell faces |
| Boundary conditions | isolated potential; outflow for the particles |
| Evolution | force: one Poisson solve, `reltol = 1e-10`; binary: 10 orbits, particle Courant number $C_p = 0.5$ (25 to 100 steps per orbit), Poisson solve started from zero (the default with particles), `reltol = 1e-5` |
| Reference | $Gm/d^2$; in 3D the period $2\pi\sqrt{d^3/2Gm}$; in 2D (two lines of mass $m/L_z$ per length) $v^2 = Gm/L_z$ and the period $\pi d/v$; energy $\sum\tfrac12 mv^2 - Gm^2/r$ (3D) or $\sum\tfrac12 mv^2 + 2G(m/L_z)m\ln r$ (2D) and angular momentum constant |
| Run | [`binary_orbit`](reference/problems.qmd#binary_orbit)`(n = 32, dims = 3, separation = 8, orbits = 10)`; `separation` is in cells, and the default is one orbit |

In the Kepler orbit, each particle moves on a circle of radius $d/2$ about the centre of mass, so the circular speed follows from $v^2/(d/2) = Gm/d^2$: $v = \sqrt{Gm/2d}$, and the period is $P = 2\pi(d/2)/v = 2\pi\sqrt{d^3/2Gm}$. In 2D each particle is an infinite line of mass $\lambda = m/L_z$ per length, with $L_z = 2$ the box along $z$, whose field at distance $d$ is $2G\lambda/d$. Then $v^2/(d/2) = 2G\lambda/d$ gives $v^2 = G\lambda$, independent of $d$, and $P = \pi d/v$. At 8 cells of 32, $d = 1/2$, and in 3D $v = 1$ and $P = \pi/2$. [`binary_state`](reference/problems.qmd#binary_state) returns the separation, the polar angle, the energy with the exact (not the mesh) potential, and the angular momentum about the centre of mass; the phase error per orbit is the angle turned, counted over 10 orbits, against $2\pi$ per period.

![Left: the error of the mesh force between two particles against their separation. Right: the binary's phase error per orbit and the largest changes of energy and angular momentum over 10 orbits.](figures/particles_binary.png)

| force error $a/a_{\rm N} - 1$ | 2 cells | 4 | 8 | 16 |
|:---|---:|---:|---:|---:|
| along an axis | $+6.29\times10^{-2}$ | $+8.91\times10^{-2}$ | $+2.72\times10^{-2}$ | $+6.84\times10^{-3}$ |
| along a face diagonal | $-1.39\times10^{-1}$ | $-5.40\times10^{-2}$ | $-6.93\times10^{-3}$ | $-2.99\times10^{-3}$ |

| binary, 10 orbits | separation | steps per orbit | phase per orbit | max $\lvert\Delta E/E\rvert$ | max $\lvert\Delta L/L\rvert$ | max $\lvert\Delta r/r\rvert$ |
|:---|---:|---:|---:|---:|---:|---:|
| 3D | 4 | 25 | $+2.37\times10^{-2}$ | $1.54\times10^{-2}$ | $7.30\times10^{-3}$ | $3.26\times10^{-2}$ |
| | 8 | 50 | $+1.01\times10^{-2}$ | $1.48\times10^{-3}$ | $7.17\times10^{-4}$ | $6.31\times10^{-3}$ |
| | 16 | 101 | $+9.6\times10^{-4}$ | $8.43\times10^{-4}$ | $4.21\times10^{-4}$ | $1.81\times10^{-3}$ |
| 2D | 4 | 25 | $-9.8\times10^{-4}$ | $3.73\times10^{-3}$ | $3.38\times10^{-3}$ | $1.55\times10^{-2}$ |
| | 8 | 50 | $-3.7\times10^{-4}$ | $3.51\times10^{-3}$ | $6.87\times10^{-4}$ | $5.27\times10^{-3}$ |
| | 16 | 100 | $-1.8\times10^{-4}$ | $4.95\times10^{-4}$ | $2.47\times10^{-4}$ | $1.19\times10^{-3}$ |

The mesh force approaches Newton's as $(\Delta x/d)^2$ beyond about 4 cells, too strong along an axis and too weak along a diagonal; below 4 cells CIC softens it. This error is the scheme's, and Quokka's: CIC with the 7-point Laplacian and central differences, independent of the box size at a given separation in cells. It sets the 3D orbit: a force 2.7% too strong at 8 cells makes the binary run 1% ahead per orbit. Energy, angular momentum and separation do not drift secularly with the cold start, and their oscillation falls with resolution. In 2D the logarithmic potential is less sensitive to the force's anisotropy and the phase error is a few $10^{-4}$. The tests run both binaries at 8 cells, the 3D one for one orbit and the 2D one for two, with bounds at about twice the measured values, which a warm start exceeds.

## 2. Oscillation through a uniform body

A massless particle oscillates through a uniform body held static (frozen gas): inside, $\mathbf g = -\omega^2\mathbf r$, so the motion is harmonic.

| Setup | |
|:---|:---|
| Physics | one massless `Gravitating` particle, frozen gas (`hydro = false`), $G = 1$ |
| Domain | $[-1, 1]^D$, $n^D$ cells, $n$ = 16 to 128 |
| Initial condition | $\rho = 1$ in a sphere (3D), cylinder (2D) or slab (1D) of radius $1/2$ about the centre, a cell belonging to it if its centre does, $\rho = 0$ outside; the particle at the centre, moving along $x$ at $\omega A$, $A = 1/4$ |
| Boundary conditions | isolated potential; outflow for the particle |
| Evolution | three periods in fixed steps of $P/200$; the particle has no mass, so the potential is solved once, to `reltol = 1e-12` |
| Reference | $x = A\sin\omega t$ with $\omega^2 = \tfrac43\pi G\rho$, $2\pi G\rho$, $4\pi G\rho$ in 3D, 2D, 1D, and $P = 2\pi/\omega$ |
| Run | [`oscillation_in_sphere`](reference/problems.qmd#oscillation_in_sphere)`(n = 32, dims = 3, gravity = SelfGravity(G = 1.0, reltol = 1e-12, abstol = 0.0))`, stepped with `step!(sim, P / 200)`; it returns the period $P$ in place of `tmax` |

By Gauss's law, the field inside a uniform body at distance $r$ from its centre is set by the mass within $r$ alone: $g = -GM(r)/r^2 = -\tfrac43\pi G\rho\,r$ in a sphere, $-2G\lambda(r)/r = -2\pi G\rho\,r$ in a cylinder, and $-4\pi G\rho\,x$ in a slab. Each is $-\omega^2 r$, so a particle released through the centre oscillates harmonically with the amplitude $A$ as long as $A$ is less than the radius; [`oscillation_omega2`](reference/problems.qmd#oscillation_omega2) gives $\omega^2$. With $G = \rho = 1$ the periods are 3.07, 2.51 and 1.77 in 3D, 2D and 1D. The period is measured from the times the particle crosses $x = 0$ moving in $+x$, interpolated within a step.

![Left: the trajectory against $A\sin(2\pi t/P)$. Right: the error of the measured period against resolution, with the leapfrog's own error.](figures/particles_oscillation.png)

| period error | $n = 16$ | 32 | 64 | 128 |
|:---|---:|---:|---:|---:|
| 1D slab | | $-4.11\times10^{-5}$ | $-4.11\times10^{-5}$ | $-4.11\times10^{-5}$ |
| 2D cylinder | | $-3.84\times10^{-4}$ | $4.49\times10^{-5}$ | $6.01\times10^{-5}$ |
| 3D sphere | $4.45\times10^{-3}$ | $5.72\times10^{-4}$ | $4.31\times10^{-4}$ | |

In 1D the error is the leapfrog's alone, $-(\omega\Delta t)^2/24 = -4.11\times10^{-5}$, at every resolution: inside a uniform slab of whole cells the discrete potential is exactly quadratic, its central difference exactly linear, and CIC interpolates a linear field exactly. The test holds the trajectory to the leapfrog's own solution $x_n = x_1\sin n\theta/\sin\theta$, $\cos\theta = 1 - (\omega\Delta t)^2/2$, within $10^{-9}$, the solver's residual. In 2D and 3D the body is a staircase of cells, whose field inside is linear only approximately; the error falls to a few $10^{-4}$ and then decreases slowly. The amplitude does not decay.

## 3. Supernova remnants in a uniform medium

One supernova in uniform gas with radiative cooling, at a fixed resolution of 4 pc, over three decades of ambient density: the test of He et al. (2026), Sec. 4.4, after Kim & Ostriker (2017). The final radial momentum of the remnant is compared with the empirical terminal momentum, for Quokka's scheme and for heat alone ([Particles §4](particles.md#supernova-feedback)). The figure and the table are made by `julia --project=. -t 8 docs/make_figures.jl sn_remnant`, about two minutes on 8 threads.

| Setup               |                                                                                                                                                                                                                                                                                                                                                                                                                                      |
|:--------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Physics             | hydrodynamics, $\gamma = 5/3$; [ResampledCooling](reference/cooling.qmd#ResampledCooling) with the default table; [TabulatedEOS](reference/cooling.qmd#TabulatedEOS); one [MassiveStar](reference/particles.qmd#MassiveStar) with [SNThermalOrThermalMomentum](reference/particles.qmd#SNThermalOrThermalMomentum) or [SNThermalOnly](reference/particles.qmd#SNThermalOnly), $E_{\rm sn} = 10^{51}$ erg, $M_{\rm ej} = 10\,M_\odot$ |
| Domain              | $[-128, 128]^3$ pc, $64^3$ cells ($\Delta x = 4$ pc, kernel radius $r_K = 12$ pc)                                                                                                                                                                                                                                                                                                                                                    |
| Initial condition   | gas at rest, $\rho = n_{\rm H}m_u/X_{\rm H}$ with $X_{\rm H} = 1/(1 + 0.1\times3.971)$, pressure $\rho k_B T_{\rm amb}/m_u$ with $T_{\rm amb}$ from Quokka's `testSN.cpp` ([`sn_ambient_temperature`](reference/problems.qmd#sn_ambient_temperature): 5800 K at 0.1 cm$^{-3}$ to 128 K at 100 cm$^{-3}$); a star of $20\,M_\odot$ at rest at the centre of the cell just above the box's centre, exploding at $t = 0$                |
| Boundary conditions | periodic                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Evolution           | to five shell-formation times, $5\,t_{\rm sf}$ with $t_{\rm sf} = 4.4\times10^4\,{\rm yr}\,n_{\rm H}^{-0.55}$ (Kim & Ostriker 2015), at least 100 steps; PPM with shock flattening, HLLC, SSP-RK2, Courant number 0.3                                                                                                                                                                                                                |
| Reference           | the terminal momentum $P_{\rm snr} = 2.8\times10^5\,M_\odot\,{\rm km\,s^{-1}}\,n_{\rm H}^{-0.17}$ ([`sn_terminal_momentum`](reference/problems.qmd#sn_terminal_momentum)), with the 25% band of the paper; the paper's own results (its Fig. 5)                                                                                                                                                                                      |
| Run                 | [`sn_remnant`](reference/problems.qmd#sn_remnant)`(n_H = 1.0, scheme = SNThermalOrThermalMomentum())`, for 16 densities from 0.1 to 100 cm$^{-3}$ at 0.2 dex                                                                                                                                                                                                                                                                         |

The radial momentum $p_r = \int\rho\,\mathbf v\cdot\hat{\mathbf r}\,dV$ about the star ([`radial_momentum`](reference/particles.qmd#radial_momentum)) is recorded after every step, and $p_{r,\max}$ is its largest value; $T_{\max}$ is the largest temperature of any cell over the run, the state just after the deposit included. By $5\,t_{\rm sf}$ the momentum has saturated: at $n_{\rm H} = 10$ it is constant to 0.2% from $2\,t_{\rm sf}$ on, and at $n_{\rm H} = 0.1$ it peaks near $5\,t_{\rm sf}$ and falls by 1% by $10\,t_{\rm sf}$, when the remnant's radius approaches half the box. The regime of the composite scheme at each density follows from the kernel's mass alone (§4.3 of Particles); the step is at least 100 steps per run so that $p_r(t)$ is sampled where the Courant step is longer.

![Top: the largest radial momentum of the remnant against the ambient density, for Quokka's scheme (orange) and heat alone (blue), with the empirical relation and its 25% band (grey). Bottom: the largest temperature over the run. The shading marks the regime of Quokka's scheme.](figures/sn_remnant.png)

| $n_{\rm H}$ (cm$^{-3}$) | $r_K/r_{\rm sf}$ | regime | $p_{r,\max}/P_{\rm snr}$, Quokka's scheme | $p_{r,\max}/P_{\rm snr}$, heat alone |  $T_{\max}$ (K) | floor repairs, Quokka's scheme / heat alone |
|------------------------:|-----------------:|:-------|------------------------------------------:|-------------------------------------:|----------------:|--------------------------------------------:|
|                     0.1 |             0.20 | EJ     |                                     0.879 |                                0.879 | $7.2\times10^7$ |                                       0 / 0 |
|                    0.25 |             0.30 | ST     |                                     0.881 |                                0.880 | $3.4\times10^7$ |                                       0 / 0 |
|                    0.63 |             0.44 | ST     |                                     0.882 |                                0.862 | $1.5\times10^7$ |                                      0 / 24 |
|                       1 |             0.53 | ST     |                                     0.884 |                                0.845 | $9.6\times10^6$ |                                      0 / 36 |
|                     2.5 |             0.78 | ST     |                                     0.953 |                                0.950 | $3.9\times10^6$ |                                  1092 / 264 |
|                     4.0 |             0.95 | ST     |                                     0.982 |                                0.928 | $2.5\times10^6$ |                                    444 / 24 |
|                     6.3 |             1.15 | MC     |                                     1.158 |                                0.439 | $1.6\times10^6$ |                                    5183 / 0 |
|                      10 |             1.40 | MC     |                                     1.096 |                                0.177 | $1.0\times10^6$ |                                    1620 / 0 |
|                      16 |             1.69 | MC     |                                     1.041 |                                0.068 | $6.3\times10^5$ |                                     240 / 0 |
|                      25 |             2.06 | MC     |                                     1.018 |                                0.030 | $4.0\times10^5$ |                                     135 / 0 |
|                     100 |             3.67 | MC     |                                     1.016 |                                0.026 | $1.0\times10^5$ |                                       0 / 0 |

The table shows every second density of the figure; `make_figures` prints all 16. Quokka's scheme stays within 25% of the terminal momentum at every density, from 0.88 to 1.16 of it, as in the paper. In the EJ regime the two schemes are the same scheme, heat only, and give the same numbers. In the ST regime the momentum the scheme adds lifts $p_{r,\max}$ by up to 5% over heat alone, and at $\mathcal R_M = 1$ ($n_{\rm H} \approx 5$) the jump of $f$ from 0.529 to 1 shows as a step to 1.16. Heat alone fails in the MC regime: the heated gas in the kernel radiates its energy before it does work, and $p_{r,\max}$ falls to 44% of the terminal momentum at $n_{\rm H} = 6.3$ and to 2% to 3% above 25 cm$^{-3}$. The paper finds the same at the same densities: about $8\times10^4$, $3\times10^4$ and $1\times10^4\,M_\odot\,{\rm km\,s^{-1}}$ at 6.3, 10 and 16 cm$^{-3}$, against $9.0\times10^4$, $3.3\times10^4$ and $1.2\times10^4$ here. Quokka's scheme gives the paper's values to within 6% at the densities read off its figure (for example $2.47\times10^5$ against $2.5\times10^5$ at 1 cm$^{-3}$, and $1.30\times10^5$ against $1.25\times10^5$ at 100 cm$^{-3}$).

$T_{\max}$ is the same for both schemes to three digits, because it is reached in the star's own cell just after the deposit, where the radial momentum is zero and both schemes deposit the same heat. The paper's $T_{\max}$ of Quokka's scheme lies below that of heat alone in the EJ regime, because the scheme its text describes deposits kinetic energy there; Quokka's code, which Honghu follows, deposits heat. The floor repairs are of the cold, evacuated interior of a remnant in dense gas, where the kinetic energy far exceeds the thermal energy and Honghu, which has no dual-energy formalism, can produce a negative internal energy; they are at most $2\times10^{-4}$ of the cell updates of a run, and they add energy, not momentum.

## 4. What the unit tests check

The unit tests check:

- the deposit holds the particles' mass to $10^{-14}$, in 1D, 2D and 3D, on every kind of boundary, for particles on faces and corners;
- interpolation is the transpose of deposition: $\sum_p m_p\,\mathbf g(\mathbf x_p) = \sum_{\rm cells}\rho_p\,\mathbf g\,\Delta V$ for a random field $\mathbf g$;
- on a periodic box a lone particle stays at rest to $10^{-12}$, and gas and particles together conserve momentum to $10^{-11}$ of the mass over 20 steps, one solve per step;
- zero gas density with `hydro = false` stays zero, and the Poisson source then integrates to $4\pi G\sum m_p$;
- frozen gas is not kicked, and a gas run with an empty particle set is the gas run to the bit;
- every built-in type stores what its physics needs, a user-defined type works like a built-in one, and types that break the vocabulary or their modules' needs are refused;
- each boundary: a wrapped, a mirrored and a removed particle, with the loss counted;
- the time step, the oscillation and the binary of sections 1 and 2;
- `warm_start = :auto` resolves to a cold start with gravitating particles and a warm one without, and explicit choices are kept;
- a restart from a checkpoint repeats the run to the bit (with the cold start), and checkpoints with other particle sets, another type under the same name, or no particles, are refused;
- allocation per particle in every new kernel, and the same bits from threaded and serial particle launches;
- supernovae: the kernel's weights sum to 1; a star explodes once, in the step its `death_time` falls in, and keeps $\max(1.4\,M_\odot, m - M_{\rm ej})$; the thermal-only deposit adds $M_{\rm ej}$, $M_{\rm ej}\mathbf v_s$ and $E_{\rm sn} + \frac12 M_{\rm ej}v_s^2$ to $10^{-10}$; in each regime the composite deposit adds $M_{\rm ej}$ and $E_{\rm sn}$ to $10^{-12}$, no net momentum, and the radial momentum $f P_{\rm snr}$ (less the star's own cell) to $10^{-12}$; the deposit is Galilean invariant, with and without smoothing; no cell's specific internal energy falls, in a lumpy moving medium; two stars give the same state in either order; the kernel wraps across a periodic face and its lost part is counted across an outflow one; the magnetic energy is kept; the refusals; at $n_{\rm H} = 10$ on a $32^3$ box of 128 pc, Quokka's scheme within 25% of the terminal momentum and heat alone below 30% of it; a step without a supernova allocates nothing.

## References

- He, C.-C., Wibking, B. D., Vijayan, A., Krumholz, M. R., & Li, P. S. 2026, arXiv:2509.18261 (Sec. 4.4 and Fig. 5).
- Kim, C.-G. & Ostriker, E. C. 2015, ApJ, 802, 99; 2017, ApJ, 846, 133.
- Quokka, `src/particles/particle_deposition.hpp` and `src/problems/SN/testSN.cpp`.

- Quokka, `src/particles/` (`particle_deposition.hpp`, `PhysicsParticles.hpp`) and `src/simulation.hpp` (`kickParticlesAllLevels`, `calculateGpotAllLevels`); AMReX, `Src/Particle/AMReX_ParticleInterpolators.H`.
