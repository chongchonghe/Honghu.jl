# Overview of the methods

Honghu solves hydrodynamics or ideal MHD, coupled to radiation transport, self-gravity, particles, photochemistry and radiative cooling, on a uniform Cartesian grid in one, two or three dimensions. Each module has its own page; this page says what each solves and how a time step combines them.

## What is solved

| Module | Equations | Method | Page |
|:---|:---|:---|:---|
| Hydrodynamics | the Euler equations of an ideal gas, with passive scalars | finite volumes, PCM, PLM or PPM, HLLC or LLF, SSP Runge-Kutta | [Hydrodynamics](hydrodynamics.md) |
| Magnetohydrodynamics | ideal MHD | HLLD, constrained transport with the Q26 EMF and LD04 averaging (Kriel et al. 2026); the global and adaptive Boris corrections | [Magnetohydrodynamics](mhd.md), [Boris correction](boris.md) |
| Radiation | the M1 moment equations, grey or in $N_g$ groups, with a reduced speed of light | HLL transport, implicit coupling, IMEX PD-ARS | [Radiation transport](radiation.md) |
| Self-gravity | $\nabla^2\phi = 4\pi G\rho$ | geometric multigrid, isolated boundaries by James's method, Strang half-kicks | [Self-gravity](gravity.md) |
| Particles | point masses that gravitate with the gas; massive stars that explode as supernovae | cloud-in-cell deposit and interpolation, kick-drift-kick; Quokka's supernova prescription | [Particles](particles.md) |
| Photochemistry | a chemical network lit by ionizing photons | operator splitting, an error-controlled Rosenbrock integrator per cell | [Photochemistry](photochemistry.md) |
| Radiative cooling | optically thin cooling and heating from a table resampled from Grackle | Strang splitting, an explicit adaptive integrator per cell | [Radiative cooling](cooling.md) |

## The structure of a step

The modules are combined by operator splitting. A step of length $\Delta t$ is

$$K_{\Delta t/2}\;C_{\Delta t/2}\;S_{\Delta t/2}\;\big[H_{\Delta t}\;R_{\Delta t}\;D_{\Delta t}\big]\;S_{\Delta t/2}\;C_{\Delta t/2}\;K_{\Delta t/2}\;F,$$

applied from left to right:

- $K$ is the gravity kick, $-\rho\nabla\phi$ on the gas and the particles, for half a step;
- $C$ is the radiative cooling, for half a step, when `cooling` is set;
- $S$ is the user's source terms, for half a step, in forward order before the advance and in reverse order after it;
- $H$ is the hydrodynamic (or MHD) step, with its own Runge-Kutta stages;
- $R$ is the radiation, in $N_\mathrm{sub} = \lceil \Delta t/\Delta t_\mathrm{rad}\rceil$ substeps of IMEX PD-ARS, with the chemistry after each substep;
- $D$ is the drift of the particles;
- $F$ is the feedback of the particles: the supernovae of the stars whose death times fall in the step.

The outer sequence is a palindrome, so gravity, the user's sources and the cooling are second order in time. The split between hydrodynamics and radiation inside the brackets is a Lie split, first order, as in Quokka. A radiation energy source, such as a star, is not one of the $S$: it is part of the implicit coupling, so that a stiff emission term stays stable.

## The time step

The step is the smallest of the limits of the active physics:

- the hydrodynamic Courant condition, $\Delta t \le C/\max\sum_d(|v_d| + c_s)/\Delta x_d$ with $C = 0.4$, the fast magnetosonic speed taking the place of $c_s$ with MHD;
- with radiation, at most 10 radiation substeps per step: $\Delta t \le 10\,\Delta t_\mathrm{rad}$, with $\Delta t_\mathrm{rad} = C_\mathrm{rad}/(\hat c\sum_d 1/\Delta x_d)$ and $C_\mathrm{rad} = 0.3$;
- with particles, no particle may cross more than half of a cell.

Self-gravity adds no limit of its own, and neither does Quokka's. Without hydrodynamics, the step is the radiation step.

## The numerical methods

| Component | Choice |
|:---|:---|
| Reconstruction | piecewise constant (PCM), piecewise linear (PLM, four limiters), piecewise parabolic (PPM, the default) |
| Hydrodynamic Riemann solver | HLLC (the default) with the wave speeds of Batten et al. (1997), the correction of Rider (1999), and the carbuncle cure and low-dissipation pressure of Minoshima & Miyoshi (2021); or LLF |
| MHD | HLLD (the default; Miyoshi & Kusano 2005, with the corrections of Minoshima & Miyoshi 2021), LLF or HLL; constrained transport with the Q26 EMF and the averaging of Londrillo & Del Zanna (2004); the global and adaptive Boris corrections (`boris = AdaptiveBoris(c_B0)`) |
| Hydrodynamic time integration | SSP Runge-Kutta, first to third order; SSPRK2 by default |
| Radiation Riemann solver | HLL on the M1 system, with frozen-Eddington-tensor wave speeds (Skinner & Ostriker 2013; Balsara 1999) |
| Radiation time integration | IMEX PD-ARS: transport explicit, coupling implicit; second order and asymptotic-preserving |
| Matter-radiation coupling, grey | a $2\times2$ Newton-Raphson iteration per cell in the gas energy and the energy transferred, then a closed-form flux and momentum update |
| Matter-radiation coupling, $N_g$ groups | backward Euler reduced to one scalar equation per cell, solved by a bracketing root-finder |
| Reduced speed of light | uniform (the standard RSLA), or adaptive per cell and group from an exact stability bound (ARSA) |
| Self-gravity | cell-centred geometric multigrid (V-cycles of red-black Gauss-Seidel, BiCGStab at the bottom); isolated boundaries by James (1977) |
| Particles | cloud-in-cell deposit, the same weights for the interpolation, kick-drift-kick; supernovae deposited over a sphere of 3 cells, with the terminal momentum where the kernel does not resolve the remnant |
| Photochemistry | networks generated by JAFF; a Rosenbrock integrator with error control, or one backward-Euler step |
| Radiative cooling | Quokka's resampled Grackle table, bilinear in its fast logarithm; a Heun-Euler pair with error control per cell |

## Limitations

- A uniform Cartesian grid on one shared-memory node: no adaptive mesh refinement and no MPI. Only the hydrodynamic sweep runs on a GPU so far.
- The split between hydrodynamics and radiation is first order in time. Each part is second order on its own, and when the radiation subcycles many times per step the splitting error stays well below the spatial error. User sources and gravity are Strang-split, to second order.
- Radiation is first order in $v/c$, and a reduced speed of light slows dynamic diffusion by $\hat c/c$ ([Radiation transport](radiation.md#limitations)).
- Multigroup opacity is constant within each group, and groups exchange energy only through the gas.
