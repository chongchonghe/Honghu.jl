# Particle test problems

The test problems of the particle module, each with its setup, its reference solution and its results, then the properties the unit tests check. The equations and the method are in [Particles](particles.md). All the test problems are listed in [Test problems](verification.md).

The figures and the numbers in the tables, those of [§2.2 of Particles](particles.md#kick-drift-kick) included, are made by `julia --project=. -t 8 docs/make_figures.jl particles`, about a minute and a half on 8 threads (`particles_sinks` alone makes §3, in 20 s).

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

## 3. Sinks: accretion and formation against their exact answers

Three problems with exact answers: four sinks whose accretion zones overlap, a sink moving through uniform gas, and a sink formed at a Jeans-unstable peak. Each is run twice. The sink operator alone, applied once to the uniform initial state, must give the exact answer to round-off; a full step moves the gas first, by the hydrodynamics and the kicks, and shows how far that takes the answer from the exact one. The constants are $G = 6.67428\times10^{-8}$, $k_B = 1.380649\times10^{-16}$ and $m_p = 1.67262192595\times10^{-24}$, cgs; the setups are those of Quokka's sink tests, on periodic boxes. [Sink particles](particles.md#sink-particles) gives the method.

| Setup               |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
|:--------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Physics             | MHD (HLLD, PPM, SSP-RK2), self-gravity, ideal gas with $\gamma = 5/3$ at $T = 10$ K, a uniform field $b_x = B_0$, [`Sink`](reference/particles.qmd#Sink) particles                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Domain              | $[-L, L]^3$, $32^3$ cells; $L = 2.393565931\times10^{17}$ cm (overlap), $4.795037710\times10^{16}$ cm (moving sink), $3.949667304\times10^{19}$ cm (formation)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Initial condition   | overlap: gas of density and mean molecular weight $m_p$ at rest or moving at $u = 10^7$ cm/s along $x$, $B_0 = 3.715708546\times10^{-8}$; four sinks of $1.988409871\times10^{34}$ g at the velocity of the gas, two at $(\pm 1.5\Delta x, 1, 1)$ cm each, the uniform kernel, no formation. Moving sink: gas of density $10^{-25}$ and mean molecular weight $2.33\,m_p$ at rest, $B_0 = 10^{-7}$; one sink of $9.942049355\times10^{30}$ g at the origin moving at $(48900.88002, 28232.93624, 0)$ cm/s, the Gaussian kernel, no formation. Formation: gas of density and mean molecular weight $m_p$ at rest, $B_0 = 10^{-7}$, except the cell $[0, \Delta x)^3$ at $1.2\,\rho_c$ and the cell $[2\Delta x, 3\Delta x)\times[0, \Delta x)^2$ at $1.1\,\rho_c$, $\rho_c = \pi c^2/(16 G\Delta x^2)$ with the adiabatic $c^2 = \gamma k_BT/m_p$; no sinks |
| Boundary conditions | periodic                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Evolution           | the sink operator alone over the first step, then from the same initial state: overlap: one step of two years ($3.15576\times10^7$ s per year); moving sink: eight steps at Courant number 0.4; formation: a first step of 0.1 Myr, then twenty steps at Courant number 0.4                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Reference           | overlap: each sink lowers each cell of its $7^3$ cube by $\Delta\rho = \dot M\Delta t/(7\Delta x)^3$, so along $x$ through the sinks $\rho = \rho_0 - 4\Delta\rho$ for $\lvert x\rvert \le 1.5\Delta x$, $\rho_0 - 2\Delta\rho$ for $1.5\Delta x < \lvert x\rvert \le 4.5\Delta x$ and $\rho_0$ elsewhere; moving sink: $\dot M$ of the speed of the sink; formation: one sink at the centre of the cell $[0, \Delta x)^3$, with mass $(\rho - \rho_J)\Delta x^3$, $\rho_J = \pi c_s^2(1 + 0.74/\beta)/(16G\Delta x^2)$ of that cell, which is left at $\rho_J$. Mass of gas plus sinks conserved in all three                                                                                                                                                                                                                                             |
| Run                 | [`sink_overlap`](reference/problems.qmd#sink_overlap)`(boost = 0)` or `(boost = 1e7)`, [`sink_bondi_hoyle`](reference/problems.qmd#sink_bondi_hoyle)`(n = 32)`, [`sink_formation`](reference/problems.qmd#sink_formation)`()`; the reference rate is [`bondi_hoyle_rate`](reference/problems.qmd#bondi_hoyle_rate)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

In uniform gas at rest relative to a sink, the far-field state of its zone is the gas itself, so the rate is the Bondi-Hoyle-Lyttleton rate of $\rho_0$, $\lvert\mathbf u - \mathbf v_p\rvert$, the isothermal $c_s^2 = k_BT/\mu$ and $\beta = (\rho_0/\mu)k_BT/(B_0^2/2)$, with $c_f^2 = c_s^2(1 + 2/\beta)$. For the overlap test the sinks are massive enough that $r_{\rm BH} = 1.6\times10^{18}$ cm exceeds the box, so the uniform kernel takes the same mass from every cell of each cube; over one step a cube loses $\Delta\rho/\rho_0 = 2.03\times10^{-2}$ per sink, and the overlap of the two pairs' cubes, $4\times2.03\%$, stays below the quarter cap. The boosted run moves gas and sinks together, so the rate and the profile are unchanged, while in a full step the accreted angular momentum differs by the drift of the sinks before they accrete, $u\Delta t = 0.04\,\Delta x$. In the boosted operator the pressure is $E - \rho u^2/2$, so its round-off grows by $u^2/c_s^2 = 1.2\times10^5$. For the moving sink $r_{\rm BH} \approx 6\times10^{12}$ cm is far below $\Delta x$, so the gas the sink sees stays undisturbed and the rate stays exact. For formation, $\rho_c$ uses the adiabatic sound speed and no field, while the Jeans density uses the isothermal one and $\beta \approx 130$, so $\rho_J \approx \rho_c/1.66$ and the denser cell holds $1.99\,\rho_J$: both cells are unstable, and only the denser, the local maximum within 3 cells, forms a sink.

![Left: the density along $x$ through the sinks of the overlap test after its step, at rest and boosted, against the exact profile. Right: the rate of the moving sink over the exact one, at each step, on $32^3$ and $64^3$.](figures/particles_sinks.png)

| overlap                                                                          |             at rest |              boosted |
|:---------------------------------------------------------------------------------|--------------------:|---------------------:|
| operator alone: largest $\lvert\rho - \rho_{\rm exact}\rvert/\rho_0$ on the line | $1.0\times10^{-15}$ |  $5.9\times10^{-14}$ |
| operator alone: largest $\lvert\dot M/\dot M_{\rm BHL} - 1\rvert$                | $6.2\times10^{-15}$ |  $7.2\times10^{-13}$ |
| one step: L1 error of the density line                                           | $2.79\times10^{-7}$ |  $2.86\times10^{-7}$ |
| one step: mass of gas plus sinks, relative change                                |                   0 | $-1.1\times10^{-16}$ |
| one step: largest change of the accreted $\mathbf L$ under the boost             |                     |   $3.7\times10^{-3}$ |

| moving sink, $\dot M/\dot M_{\rm BHL} - 1$ |      operator alone |              step 1 |              step 8 |
|:-------------------------------------------|--------------------:|--------------------:|--------------------:|
| $32^3$                                     | $1.8\times10^{-14}$ | $+8.5\times10^{-7}$ | $+6.9\times10^{-5}$ |
| $64^3$                                     |                     | $+1.7\times10^{-6}$ | $+1.6\times10^{-4}$ |

| formation                                           |       operator alone | after the first step |  after 20 more steps |
|:----------------------------------------------------|---------------------:|---------------------:|---------------------:|
| sinks                                               |                    1 |                    1 |                    1 |
| sink mass over $(\rho - \rho_J)\Delta x^3$, minus 1 | $-2.2\times10^{-16}$ |                      |                      |
| sink mass (g)                                       |                      | $4.918\times10^{33}$ | $7.663\times10^{33}$ |
| mass of gas plus sinks, relative change             |                    0 |                    0 |                    0 |

The sink operator gives every exact answer to round-off: the four-sink profile and the rate to $10^{-15}$ at rest and $10^{-13}$ to $10^{-12}$ boosted, where the round-off of the pressure grows by $u^2/c_s^2$; the rate of the moving sink to $2\times10^{-14}$; and the formed sink's mass to one rounding. This proves that the rate, the kernel, the overlap of zones and the Jeans split are implemented as written in [Sink particles](particles.md#sink-particles). Through a full step the answers move away from the exact ones only by what the step does to the gas before the sinks act: the overlap profile by $3\times10^{-7}$ in L1, and the rate of the moving sink by $10^{-6}$ at the first step, growing to $10^{-4}$ after eight as the sink's gravity starts to gather gas. The accreted angular momentum changes by 0.4% under the boost, from the sinks' drift before they accrete. In every case the mass of gas plus sinks is constant to round-off. These masses are summed exactly, because a floating-point sum of these boxes rounds at $10^{-15}$ to $10^{-14}$ by an amount that depends on the order of the additions.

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
- for sinks, the exact answers of §3 for the operator alone, to round-off ($10^{-13}$, and $10^{-10}$ boosted, where the pressure's round-off grows by $u^2/c_s^2$), and the full steps within their measured errors with a margin (the profile to $10^{-6}$, the rate of the moving sink to $3\times10^{-4}$, $\mathbf L$ across frames to $10^{-2}$); the mass of gas plus sinks to $10^{-14}$, four times the largest round-off measured; momentum of gas plus sinks conserved to $10^{-13}$ across accretion; no floor repairs; the type refused in 2D, without gravity, with `hydro = false`, or twice in one simulation;
- a Jeans-unstable cell inside the zone of a sink forms no sink, and its mass goes to the sink, while the same cell outside every zone forms one; two cells that tie, or two maxima inside each other's cube zone with the uniform kernel, form one sink in a step; none forms before `creation_start_time`; the buffers are clear between steps;
- the formation flags are the same from threaded and serial scans, and from a state wrapped as `StaticRows`, as x86 launches hand it; a checkpoint keeps every component of the sinks; accretion allocates nothing, and the formation scan a fixed amount whatever the numbers of sinks and cells;
- cold gas ($P = 0$) gives no NaN: a finite rate with a field, a quarter of each zone cell's mass without one, and the magnetic Jeans density $\pi\, 0.74 E_B/(16G\Delta x^2\rho)$, so that a cold magnetized cell at twice the density where $\rho = \rho_J$ forms one sink with three quarters of its mass; a step of zero length takes nothing; moving gas at a zero pressure floor reads the primitive pressure to the bit, never $P < 0$;
- the sinks of `sink_overlap` sit at $\pm 1.5\Delta x$ at any resolution, and a sink drifts by $\mathbf v\Delta t$ in Quokka's order (`_step_quokka_order!`) as in `step!`; a direction periodic on one face only is refused;
- at the limits of floating point: a Float32 state gives the thermodynamics in Float32 whatever the equation of state's precision; a massless sink in cold gas at rest accretes nothing, and `bondi_hoyle_rate` is infinite there for a massive one; a Jeans clamp at $\rho_J/\rho = 1.3\times10^{-19}$ leaves each cell at $\rho_J$, not at zero density; requests below $10^{-309}$ in a Gaussian tail, clamped, give the sink a finite mass, with the mass of gas plus sinks conserved to $10^{-14}$;
- formation where $\rho_J$ is below the density floor leaves the cell just above the floor, so the floor repairs nothing and the mass of gas plus sinks is conserved; a cell that keeps $10^{-19}$ of its mass keeps its specific energy to $10^{-14}$.

## References

- Quokka, `src/particles/` (`particle_deposition.hpp`, `PhysicsParticles.hpp`, `particle_accretion.hpp`, `particle_creation.hpp`) and `src/simulation.hpp` (`kickParticlesAllLevels`, `calculateGpotAllLevels`); AMReX, `Src/Particle/AMReX_ParticleInterpolators.H`.
- Quokka, `src/problems/ParticleSink/`, `ParticleAccretion/` and `ParticleSinkFormation/`, with `inputs/ParticleSink.toml`, `ParticleAccretionBH.toml` and `ParticleSinkFormation.toml`.
