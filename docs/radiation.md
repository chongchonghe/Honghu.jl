# Radiation transport

The radiation module evolves the first two angular moments of the radiative transfer equation, the energy density $E$ and the flux $\mathbf{F}$, closed with the M1 closure, grey or in $N_g$ frequency groups, coupled to the gas. Transport is explicit with an HLL Riemann solver, the stiff exchange of energy and momentum with the gas is implicit, and the two are combined by the IMEX PD-ARS scheme. The methods are Quokka's (Wibking & Krumholz 2022; He, Wibking & Krumholz 2024a, b), except the default multigroup coupling solver and the adaptive reduced speed of light, which were developed here. The functions and types are on the reference pages [Radiation transport](reference/radiation.qmd), [Matter-radiation coupling](reference/coupling.qmd) and [Reduced speed of light](reference/rsla.qmd), and the test problems on [Radiation test problems](tests-radiation.md).

## 1. Governing equations

### 1.1 The moment equations

With the reduced speed of light $\hat c \le c$ (section 5), the grey moment equations are

$$\partial_t E + \frac{\hat c}{c}\nabla\cdot\mathbf{F} = \hat c\rho\left(\kappa_P a_r T^4 - \kappa_E E\right),$$

$$\partial_t \mathbf{F} + \hat c\,c\,\nabla\cdot(\mathbb{T}E) = -\hat c\rho\kappa_F\mathbf{F},$$

and the gas receives what the radiation loses:

$$\partial_t E_\mathrm{gas} = -c\rho\left(\kappa_P a_r T^4 - \kappa_E E\right), \qquad \partial_t(\rho\mathbf{v}) = \frac{\rho\kappa_F}{c}\mathbf{F}.$$

Here $\kappa_P$, $\kappa_E$ and $\kappa_F$ are the Planck, energy and flux mean opacities per unit mass, $a_r$ is the radiation constant and $T$ the gas temperature. The equations also hold the terms of first order in $v/c$ of the mixed-frame formulation: the work done by the radiation force, and the corrections that make the emission and absorption isotropic in the comoving frame (He, Wibking & Krumholz 2024a, b). They are kept by default and can be dropped for a static medium. With $\hat c = c$ these are the M1 equations; with $\hat c < c$ the total energy that is conserved is $E_\mathrm{gas} + (c/\hat c)E$.

### 1.2 The M1 closure

The Eddington tensor is

$$\mathbb{T} = \frac{1 - \chi}{2}\,\mathbb{I} + \frac{3\chi - 1}{2}\,\hat{\mathbf{n}}\hat{\mathbf{n}}, \qquad \chi(f) = \frac{3 + 4f^2}{5 + 2\sqrt{4 - 3f^2}},$$

with $\hat{\mathbf{n}} = \mathbf{F}/|\mathbf{F}|$ and the reduced flux $f = |\mathbf{F}|/(cE)$ (Levermore 1984). It interpolates between the diffusion limit, $\chi = 1/3$ and $\mathbb{T} = \mathbb{I}/3$, and free streaming, $\chi = 1$ and $\mathbb{T} = \hat{\mathbf{n}}\hat{\mathbf{n}}$, where radiation travels in straight lines and casts shadows. Unlike flux-limited diffusion, M1 keeps the direction of the radiation. The Eddington closure, $\chi = 1/3$ everywhere, is available to reproduce reference solutions derived under the P1 approximation; it cannot free-stream.

### 1.3 Frequency groups

The spectrum can be divided into $N_g$ groups by $N_g + 1$ frequency edges. Each group carries its own energy density and flux, and exchanges energy with the gas through its own opacities:

$$\partial_t E_g + \frac{\hat c}{c}\nabla\cdot\mathbf{F}_g = \hat c\rho\left(\kappa_{P,g}\,a_r T^4 f_g(T) - \kappa_{E,g}E_g\right), \qquad g = 1, \dots, N_g,$$

and likewise for $\mathbf{F}_g$. The Planck fraction $f_g(T)$ is the part of a Planck spectrum at $T$ that falls in group $g$: the difference at the two group edges of the normalised incomplete Planck integral

$$P(x) = \frac{15}{\pi^4}\int_0^x \frac{t^3}{e^t - 1}\,\mathrm{d}t, \qquad x = \frac{h\nu}{k_B T}.$$

$P$ is evaluated from its two series, the Bernoulli expansion below $x = 1$ and the exponential tail above, with no table. The last group takes $1 - \sum(\text{the rest})$, so the fractions add up to one and the total emission is $a_r T^4$ to round-off. The opacity is constant within a group, evaluated at the geometric mean of the group edges, so the three means are equal inside each group (Quokka's piecewise-constant opacity). One group spanning all frequencies is the grey case and the default.

## 2. Transport

The transport operator is the flux divergence of the moment equations, discretised like the hydrodynamics ([Hydrodynamics](hydrodynamics.md), section 2): finite volumes, the method of lines, reconstruction to the faces, and a flux from a Riemann solver at each face. The solver is HLL, with the wave speeds of Skinner & Ostriker (2013) in the frozen Eddington-tensor approximation (Balsara 1999): the characteristic speeds normal to a face are $\pm\hat c\sqrt{\mathbb{T}_{nn}}$. The radiation time step is

$$\Delta t_\mathrm{rad} = C_\mathrm{rad} \Big/ \Big(\hat c\sum_d \frac{1}{\Delta x_d}\Big),$$

with $C_\mathrm{rad} = 0.3$ by default. The radiation subcycles inside each hydrodynamic step ([Overview of the methods](overview.md#the-structure-of-a-step)).

## 3. Time integration: IMEX PD-ARS

Write the radiation update as $\partial_t U = \mathcal{T}(U) + \mathcal{S}(U)$, with $\mathcal{T}$ the transport and $\mathcal{S}$ the exchange with the gas. The exchange is stiff: in an optically thick cell its time scale $1/(\hat c\rho\kappa)$ is many orders of magnitude shorter than $\Delta t_\mathrm{rad}$. Each substep is the IMEX PD-ARS scheme (Chu et al. 2019; He, Wibking & Krumholz 2024a), with $\mathcal{T}$ explicit and $\mathcal{S}$ implicit:

$$U^{(2)} = U^n + \Delta t\,\mathcal{T}(U^n) + \Delta t\,\mathcal{S}(U^{(2)}),$$

$$U^{n+1} = U^n + \frac{\Delta t}{2}\left[\mathcal{T}(U^n) + \mathcal{T}(U^{(2)})\right] + \frac{\Delta t}{2}\left[\mathcal{S}(U^{(2)}) + \mathcal{S}(U^{n+1})\right].$$

It is second order, and asymptotic-preserving: in the diffusion limit it gives the right diffusion equation even when a cell is many mean free paths thick. Each substep takes two transport evaluations and two implicit solves.

## 4. Matter-radiation coupling

Each implicit solve is a backward-Euler step of the local system of section 1, cell by cell, with the transport held fixed. The energy exchange is solved first; given the new temperature, the update of the flux and the gas momentum is linear and done in closed form, $\mathbf{F}^{n+1} = \mathbf{F}^\star/(1 + \hat c\rho\kappa_F\Delta t)$ plus the terms of order $v/c$. The work done by the radiation force couples the two, and is handled by a short outer iteration that lags it. Energy floors, where needed, move energy between the gas and the radiation, so the total is conserved. With a Boris correction the momentum change goes to $(\rho + \rho_A)\mathbf u$, so the gas inertia in the update is $\rho + \rho_A$ ([Boris correction](boris.md#the-radiation-force)).

### 4.1 Grey

The unknowns are the gas internal energy and $R$, the energy transferred from the gas to the radiation over the step, and the $2\times2$ system is solved by Newton-Raphson iteration. With $R$ as the second unknown instead of $E$, the iteration stays well conditioned from optically thin cells to cells deep in equilibrium (He, Wibking & Krumholz 2024a). The opacity is evaluated at the temperature of the current iterate. Where the optical depth across $\hat c\Delta t$ is negligible, the step is taken explicitly, since the residual could not be balanced.

### 4.2 Multigroup

With $N_g$ groups, the step is a system of $1 + N_g$ equations in $E_\mathrm{gas}$ and the $E_g$. At fixed gas temperature each group equation is linear in $E_g$, so it is solved in closed form:

$$E_g(T) = \frac{E_g^\star + \Delta t\,\hat c\rho\kappa_{P,g}\,a_r T^4 f_g(T)}{1 + \Delta t\,\hat c\rho\kappa_{E,g}}.$$

What is left is one scalar equation, the conservation of the cell's energy:

$$G(E_\mathrm{gas}) = E_\mathrm{gas} + \sum_g \frac{c}{\hat c}E_g\big(T(E_\mathrm{gas})\big) - E_\mathrm{tot} = 0.$$

$G$ always changes sign on a known interval. The default solver, [`BracketedCoupling`](reference/coupling.qmd#BracketedCoupling), marches a bracket outward from the old gas energy by factors of two, so that with a steeply temperature-dependent opacity it finds the root next to the old state and not another one, and then finds the root with Brent's method (Brent 1973). It needs no Jacobian and no linear solve. Over 240 test cells with three opacity laws and optical depths per cell from $10^{-4}$ to $10^{12}$ it fails on none, where an unreduced $(1 + N_g)$ Newton iteration fails on 75: linearised about a state where the group equations are not satisfied, Newton's direction itself is wrong.

Two other solvers exist for comparison. [`QuokkaCoupling`](reference/coupling.qmd#QuokkaCoupling) is Quokka's $(1 + N_g)$ Newton-Raphson iteration in $(E_\mathrm{gas}, R_g)$, with $R_g$ the energy transferred to group $g$. [`AdaptiveCoupling`](reference/coupling.qmd#AdaptiveCoupling) integrates the local system with an error-controlled stiff ODE solver; it is a reference for the one-step solvers and too slow for production.

The elimination of the group equations assumes that groups exchange energy only through the gas. A term that couples groups directly, such as Compton scattering, would need a different solver.

### 4.3 Dust

With a dust model, the radiation couples to dust at its own temperature $T_d$ and the dust to the gas by collisions, at the rate of Keto & Field (2005),

$$\Lambda_{gd} = K n^2\sqrt{T}\,(T - T_d).$$

The dust holds no energy, so $T_d$ is set by the balance between $\Lambda_{gd}$ and what the dust radiates net, and the opacity is the dust's (Bate & Keto 2015). The unknown of the scalar equation is then $T_d$: given $T_d$, the group equations give the $E_g$, and energy conservation gives the gas energy, so what is left is the gas equation. Total energy is conserved at every iterate, and no switch between a coupled and a decoupled regime is needed: $K = 0$ is an ordinary case.

The gas exchanges heat with the dust alone, so its internal energy changes by $-\Lambda_{gd}$ and nothing else. The terms of order $v/c$ are the dust's: in its own frame it absorbs $c\rho\kappa\,(E - 2\,\mathbf{v}\cdot\mathbf{F}/c^2)$, where one $\mathbf{v}\cdot\mathbf{F}$ stays with the radiation and the other becomes the kinetic energy of the gas, so the balance that sets $T_d$ holds both. Charged to the gas, they would cool it without limit where collisions are weak and the radiation force is strong. Over a backward-Euler step both scale with the opacity as $\rho\kappa/(1 + \rho\kappa\hat c\Delta t)$, and the work done by the terms of order $v/c$ in the flux update by one factor $\rho\kappa$ more. The solve evaluates these factors at the trial $T_d$, as it does the emission and the absorption; the outer iteration lags only the momentum and the radiation that the gas drags along. With an opacity held at an earlier temperature the balance would have false roots, or none, where the opacity rises steeply with temperature. What the outer iteration leaves unpaid after its last pass is charged to the gas, and a cell where that is more than $10^{-3}$ of its internal energy counts as a failed solve. The solve itself is to `tolerance` of the energy of the whole cell, radiation included ($10^{-9}$ by default), so gas that holds less than about $10^{-7}$ of it needs a smaller `BracketedCoupling(tolerance = ...)` to keep its temperature.

## 5. The reduced speed of light

Let $\phi = \hat c/c$. In the equations of section 1, $\phi$ multiplies the time derivative of the radiation: $\partial_t E$ replaces $\phi\,\partial_t E$ at the true speed of light. The steady states are therefore unchanged, but every transport time scale is longer by $1/\phi$: a free-streaming front moves at $\hat c$, and diffusion is slower by $\phi$. In exchange, the radiation time step is longer by $1/\phi$.

### 5.1 The standard RSLA

The reduced speed of light approximation (RSLA; Gnedin & Abel 2001) uses one $\phi = \phi_0$ everywhere. It is accurate when $\hat c$ is still faster than every other signal in the problem, the fluid's $|v| + c_s$ by a factor of about 20, and when a dynamic diffusion time is not what the problem measures. Its error is a modelling error: it does not decrease with resolution.

### 5.2 The adaptive RSLA

The adaptive reduced speed of light approximation (ARSA; He, Krumholz & Wibking 2026) gives each cell and each group the largest $\phi$ that the PD-ARS substep supports stably, at the time step of the standard RSLA:

$$\phi = \min\!\left[1, \max\!\left(\phi_0, \frac{\beta}{c\,\Delta t\,\Lambda}\right)\right], \qquad \Lambda = \max\left[\sum_d \frac{\sigma_d}{\Delta x_d} - \frac{\chi_E}{2 + K},\; \sum_d \frac{\sigma_d}{\Delta x_d} - \frac{\chi_F}{2 + K_F}\right],$$

with the safety factor $\beta = 0.9$. A von Neumann analysis of one substep with HLL transport finds that the worst mode is the grid-scale checkerboard, for which the coupling splits into an energy block and a momentum block, each with this closed-form bound. In it, $\sigma_d$ is the signal speed of the closure along direction $d$, $\chi_E = \rho\kappa_E$ and $\chi_F = \rho\kappa_F$ are the absorption coefficients, $K = 4a_r T^3\kappa_P c\,\Delta t/c_v$ is the substep divided by the gas cooling time, and $K_F$ is its analogue for the momentum, smaller by about $(c_s/c)^2$. With a Boris correction the gas inertia in $K_F$ is $\rho + \rho_A$ ([Boris correction](boris.md#the-radiation-force)). The bound is exact for this scheme: a checkerboard grows at 1.1 times it and decays at 0.9 times it, in one, two and three dimensions.

Three properties follow from the analysis:

- Thick cells run at $\phi = 1$. Where a cell is optically thick on the grid scale, the implicit exchange damps the checkerboard and the bound allows the true speed of light. These are the cells where the standard RSLA brings matter and radiation to equilibrium at the wrong temperature.
- The time step stays that of the standard RSLA. It is set by $\phi_0$, never by the local $\phi$.
- $\phi$ is held fixed over a substep, per group. What a local $\phi$ conserves is $E_\mathrm{gas} + \sum_g E_g/\phi_g$. Because $\phi$ multiplies the time derivative and not the flux divergence, steady states are exact for any $\phi(\mathbf{x})$.

On the Mach 5 supercritical radiative shock, ARSA has a relative $L_1$ error of 0.17% against 3.39% for the RSLA at the same cost (He, Krumholz & Wibking 2026, Sec. 5).

## 6. Limitations

- First order in $v/c$: the radiation energy density should not dominate the gas energy so much that it accelerates the gas towards relativistic speeds.
- Piecewise-constant opacity in each group, so the Planck, energy and flux means are equal inside a group, and no direct coupling between groups, such as Compton scattering.
- One flux vector per cell: M1 cannot represent two beams that cross, and fills in a shadow far behind an obstacle.
- The reduced speed of light slows dynamic diffusion by $\phi$ wherever $\phi < 1$.
- The split between hydrodynamics and radiation is first order in time ([Overview of the methods](overview.md#limitations)).

## References

- Balsara, D. 1999, J. Quant. Spectrosc. Radiat. Transfer, 61, 617.
- Bate, M. R. & Keto, E. R. 2015, MNRAS, 449, 2643.
- Brent, R. P. 1973, Algorithms for Minimization without Derivatives (Prentice-Hall).
- Chu, R., Endeve, E., Hauck, C. D. & Mezzacappa, A. 2019, J. Comput. Phys., 389, 62.
- Gnedin, N. Y. & Abel, T. 2001, New Astron., 6, 437.
- He, C.-C., Krumholz, M. R. & Wibking, B. D. 2026, arXiv:2611.21353.
- He, C.-C., Wibking, B. D. & Krumholz, M. R. 2024a, MNRAS, 531, 1228.
- He, C.-C., Wibking, B. D. & Krumholz, M. R. 2024b, MNRAS, 535, 3059.
- Keto, E. & Field, G. 2005, ApJ, 635, 1151.
- Levermore, C. D. 1984, J. Quant. Spectrosc. Radiat. Transfer, 31, 149.
- Skinner, M. A. & Ostriker, E. C. 2013, ApJS, 206, 21.
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
