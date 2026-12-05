# Boris correction

A strong field in light gas makes the Alfvén speed, and with it the time step of explicit MHD, set by a few cells. The Boris correction adds an extra inertia $\rho_A$ to the gas, which slows the waves there. Honghu implements the time-weighted form and its adaptive choice of $\rho_A$ ([He 2026](https://scixplorer.org/abs/2026arXiv261200378H/abstract)), with the classical global correction and Rempel's form for comparison. The adaptive correction takes the step of the global one, but adds inertia only where a cell's signal speed does not fit that step, so the rest of the grid evolves by ideal MHD: a pulse in dense gas beside a light, magnetised region keeps the error of ideal MHD (0.8%) at fifty times fewer steps, where the global correction slows the pulse and is wrong by 55% ([Test problems and verification](tests-mhd.md#boris-correction)). The functions and types are on the reference page [Magnetohydrodynamics](reference/mhd.qmd); the MHD scheme itself is on the Physics page [Magnetohydrodynamics](mhd.md).

## 1. Governing equations

The extra inertia multiplies only the time derivative of the velocity:

$$(\rho + \rho_A)\,\partial_t\mathbf u + \rho(\mathbf u\cdot\nabla)\mathbf u = -\nabla p + (\nabla\times\mathbf b)\times\mathbf b + \mathbf f ,$$

with the continuity, pressure and induction equations of ideal MHD, and $\mathbf f$ a body force such as gravity, $\rho\mathbf g$. While $\rho_A$ is held fixed, the system is conservative in $\mathbf Q = (\rho,\ \mathbf m_B,\ E_B) = \left(\rho,\ (\rho + \rho_A)\mathbf u,\ E + \tfrac12\rho_A u^2\right)$ with the fluxes of ideal MHD and the sources $\mathbf f$ in $\mathbf m_B$ and $\mathbf f\cdot\mathbf u$ in $E_B$, and it is symmetric hyperbolic for every state and every $\rho_A \ge 0$. With $\gamma_A = 1 + \rho_A/\rho$, the characteristic speeds along $\mathbf n$ are $u_n$ and the roots of

$$(\gamma_A\lambda - u_n)(\lambda - u_n) = c_k^2 , \qquad k \in \{f, a, s\},$$

$c_k$ the speeds of ideal MHD. At rest every wave is slowed by $\gamma_A^{-1/2}$; the largest signal speed $S(\gamma_A) = [(1 + \gamma_A)|u_n| + \sqrt{(\gamma_A - 1)^2u_n^2 + 4\gamma_A c_f^2}]/(2\gamma_A)$ falls from $|u_n| + c_f$ toward $|u_n|$ as $\gamma_A$ grows.

## 2. Numerical method

### 2.1 The inertia of a step

At the start of each step, $\rho_A$ is set in every cell, ghosts included, from the state, and held fixed through all Runge-Kutta stages; the physical state is kept when $\rho_A$ changes between steps. With $w = |\mathbf u|$, $c_f$ the largest ideal fast speed over the three directions and $h$ the smallest cell width:

| mode | $\gamma_A$ |
|:---|:---|
| `GlobalBoris(c_B0)` | $\gamma_{\rm floor} = 1 + v_A^2/c_{B0}^2$ |
| `RempelBoris(c_B0)` | $\sqrt{1 + (v_A/c_{B0})^4}$ (Rempel 2017, isotropic) |
| `AdaptiveBoris(c_B0)` | $\min\{\gamma_{\rm floor},\ \max[1, \gamma_{\rm need}]\}$, $\gamma_{\rm need} = [c_f^2/(S_* - w) + w]/S_*$, $S_* = C h/\Delta t$ |

The step is $\Delta t = C h/\max_i S_i(\gamma_{\rm base})$, with $\gamma_{\rm base}$ the floor or Rempel's value, so that every mode, and the ideal reference `GlobalBoris(Inf)`, takes its step by the same rule. The adaptive $\gamma_{\rm need}$ is the smallest inertia whose signal speed fits the step actually taken: a cell whose ideal speed fits runs ideal MHD. A corrected cell thus runs at the Courant number $C$ of the cell that sets the step, and no cell above it; the margin to the stability boundary is the one $C$ already holds ($DC \leq 1$ in $D$ dimensions). Because the step is one bound over all directions, the sum of the directional Courant numbers reaches $DC$, and HLLD with SSP-RK2 grows a grid-scale checkerboard once that sum exceeds 1; $C$ must therefore stay below $1/D$. The paper's safety factor $\beta$ in $S_* = \beta Ch/\Delta t$ is fixed at 1, a constant and not an option: a smaller one adds inertia at the same number of steps, and so moves the solution further from ideal MHD, most where the flow sets the step; it removes only the inertia that follows the step in a nearly uniform medium.

### 2.2 Fluxes between cells of different inertia

Each side of a face keeps the $\rho_A$ of its cell, in its state and in its characteristic speeds. The two-inertia HLL flux fills the fan $[S_L, S_R]$ with one physical star state, whose momentum is $(\rho_* + \rho_{A,\alpha})\mathbf u_*$ on side $\alpha$; a uniform physical state then gives the physical flux for any pair of inertias. LLF is that flux with symmetric speeds. HLLD replaces $\rho(S - u)$ in the jump conditions of Miyoshi & Kusano (2005) by $C_\alpha = \rho_\alpha(S_\alpha - u_\alpha) + \rho_{A,\alpha}S_\alpha$, with the Alfvén speeds the roots of $[(\rho_\alpha^* + \rho_{A,\alpha})S - \rho^*_\alpha S_M](S - S_M) = b_n^2$, and keeps the corrections of Minoshima & Miyoshi (2021). With no inertia on either side each solver returns its ideal flux.

### 2.3 The stage update

A Runge-Kutta stage converts $U^0$ and $U$ of each cell to $\mathbf Q$ with the frozen $\rho_A$, combines them with the flux divergence, and converts back: $\mathbf u = \mathbf m_B/(\rho + \rho_A)$, $\mathbf m = \rho\mathbf u$, $E = E_B - \tfrac12\rho_A u^2$; forming $\mathbf m_B - \rho_A\mathbf u$ instead would lose the momentum where $\rho_A \gg \rho$. The field is advanced by constrained transport as with no Boris; the EMF sees the bounding speeds of the two-inertia solvers. With $\rho_A = 0$ every step is that of ideal MHD to the bit.

### 2.4 Momentum sources

Self-gravity, the uniform `external_gravity` and the user's `strang_sources` are split from the advance as with no Boris, a half-step before it and a half-step after it, and each adds its impulse to $\mathbf m_B$. A kick by $\mathbf g$ over $\Delta t$ keeps $\rho$, so

$$\mathbf u' = \mathbf u + \frac{\rho\mathbf g\,\Delta t}{\rho + \rho_A} = \mathbf u + \frac{\mathbf g\,\Delta t}{\gamma_A},$$

the factor by which the pressure gradient and the Lorentz force accelerate the cell, so a corrected cell keeps its hydrostatic balance. The energy is the exact work of the impulse on the mean velocity:

$$\Delta E_B = \tfrac12(\rho + \rho_A)\left(u'^2 - u^2\right) = \rho\mathbf g\,\Delta t\cdot\frac{\mathbf u + \mathbf u'}{2}, \qquad \Delta E = \Delta E_B - \tfrac12\rho_A\left(u'^2 - u^2\right) = \tfrac12\rho\left(u'^2 - u^2\right).$$

The physical energy gains the change of the physical kinetic energy, and the internal energy is unchanged, as in the kick with no Boris. A user's source acts on the physical state as with no Boris. Its momentum change $\delta\mathbf m$ is then taken as an impulse on $\mathbf m_B$, $\mathbf u' = [(\rho_0 + \rho_A)\mathbf u_0 + \delta\mathbf m]/(\rho + \rho_A)$, with $\rho_0$ and $\mathbf u_0$ the state before the source and $\rho$ the density after it; the kinetic energy follows $\mathbf u'$, and the source's changes to the density and to the rest of the energy are kept. The inertia of the step is set before the first half-kick, so the two half-kicks and the advance act on one time-weighted system and the sequence is its Strang splitting. With $\rho_A = 0$ both are the kicks with no Boris, to the bit.

Kicking $\rho\mathbf u$ instead would accelerate a corrected cell by the full $\mathbf g$ while the pressure responds through $\rho + \rho_A$. In a periodic, magnetised, isothermal atmosphere with $\gamma_A$ up to 15 in its light half, that drives Mach numbers of order one within three sound crossings, where the kick of $\mathbf m_B$ keeps the drift of the run with no Boris ([test](tests-mhd.md#boris-momentum-sources)). In a Jeans wave along the field the kick of $\mathbf m_B$ gives $\omega^2 = (c_s^2k^2 - 4\pi G\rho_0)/\gamma_A$, with the Jeans length of ideal MHD; the kick of $\rho\mathbf u$ gives $c_s^2k^2/\gamma_A - 4\pi G\rho_0$, under which a stable wave grows.

## 3. Limitations

- **Not with radiation or chemistry.** `Simulation` refuses both: the radiation force and the matter-radiation exchange on a gas with extra inertia are not part of the method.
- **Isotropic inertia.** Sound waves along the field are slowed in corrected cells too.
- **$E_B$ changes when $\rho_A$ does.** Between steps the auxiliary momentum and energy change by $\mathbf u\,\delta\rho_A$ and $\tfrac12u^2\delta\rho_A$; the adaptive rule changes $\rho_A$ every step.
- **A face's flux changes when a neighbour's $\gamma_A$ leaves 1:** the two-inertia solvers take each side's own characteristic speeds, the ideal HLLD and HLL the bound of Miyoshi & Kusano (2005, eq. 67).
- **Not Galilean invariant,** and a cell's inertia depends on the global step.
- **Ideal cells next to corrected ones run near the full Courant budget.** Where a light, corrected corona meets a dense layer across one cell, PPM of the pressure lets a grid-scale checkerboard grow in those ideal cells on a coarse 3D grid ($16^3$), which reconstructing the specific internal energy damps; with a corona of density $10^{-4}$ the pressure of such a cell collapses within about 60 steps unless the reconstruction is also flattened at shocks (Miller & Colella 2002), at $32^3$ and $64^3$ alike. Quokka does both by default.

The test problems and their results are in [MHD test problems](tests-mhd.md#boris-correction).

## References

- Boris, J. P. 1970, NRL Memorandum Report 2167.
- He, C.-C. 2026, An adaptive Boris correction for magnetohydrodynamics, arXiv:2612.00378.
- Matsumoto, T., Miyoshi, T. & Takasao, S. 2019, ApJ 874, 37 (MMT19).
- Rempel, M. 2017, ApJ 834, 10.
- Miller, G. H. & Colella, P. 2002, J. Comput. Phys. 183, 26.
- Minoshima, T. & Miyoshi, T. 2021, J. Comput. Phys. 446, 110639.
- Miyoshi, T. & Kusano, K. 2005, J. Comput. Phys. 208, 315.
- Quokka, `src/hydro/boris.hpp` and `src/hydro/HLLD_boris.hpp` (`quokka-astro/quokka`, branch `feature/adaptive-boris-correction`).
