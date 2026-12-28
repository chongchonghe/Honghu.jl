# Magnetohydrodynamics

The MHD module evolves the equations of ideal MHD with constrained transport, so that the discrete divergence of the magnetic field stays at round-off. It is Quokka's scheme ([Kriel et al. 2026](https://scixplorer.org/abs/2026arXiv260910816K/abstract)): the HLLD Riemann solver, the Q26 EMF and the averaging of Londrillo & Del Zanna (2004), in one, two or three dimensions. The functions and types are documented on the reference page [Magnetohydrodynamics](reference/mhd.qmd), and the Riemann solvers on [Hydrodynamics](reference/hydro.qmd). Its test problems and what the unit tests check are on [MHD test problems](tests-mhd.md).

## 1. Governing equations

$$\begin{aligned}
\frac{\partial\rho}{\partial t} + \nabla\cdot(\rho\mathbf u) &= 0 , \\
\frac{\partial(\rho\mathbf u)}{\partial t} + \nabla\cdot(\rho\mathbf u\mathbf u - \mathbf b\mathbf b + p_{\rm tot}\,\mathsf I) &= 0 , \\
\frac{\partial E}{\partial t} + \nabla\cdot\left[(E + p_{\rm tot})\,\mathbf u - (\mathbf u\cdot\mathbf b)\,\mathbf b\right] &= 0 , \\
\frac{\partial\mathbf b}{\partial t} &= \nabla\times\boldsymbol\varepsilon , \qquad \boldsymbol\varepsilon = \mathbf u\times\mathbf b ,
\end{aligned}$$

with $p_{\rm tot} = p + b^2/2$, $E = e + \rho u^2/2 + b^2/2$ and $\nabla\cdot\mathbf b = 0$. The field is in units in which the magnetic pressure is $b^2/2$ ($\mathbf b = \mathbf B/\sqrt{4\pi}$ in Gaussian units). The EMF is $\boldsymbol\varepsilon = \mathbf u\times\mathbf b$, Quokka's sign, the opposite of Ohm's law $\boldsymbol\varepsilon = -\mathbf u\times\mathbf b$ used in the papers; every formula below has that sign. The fast magnetosonic speed along direction $d$ is

$$c_{f,d}^2 = \frac{1}{2\rho}\left[\gamma p + b^2 + \sqrt{(\gamma p + b^2)^2 - 4\gamma p\, b_d^2}\right] .$$

## 2. Numerical method

### 2.1 Staggered mesh

The normal component $b_d$ is stored at the centre of each face normal to $d$, and the EMF $\varepsilon_w$ at the centre of each edge along $w$. A cell's field is the average of its two faces, $b_{d,i} = (b_{d,i-1/2} + b_{d,i+1/2})/2$, and its energy $b^2/2$ is part of $E$.

### 2.2 Fluxes

The fluxes of $\rho$, $\rho\mathbf u$ and $E$ follow the method of lines, as for hydrodynamics. The primitives and the two transverse components of the cell-centred field are reconstructed to the faces (PCM, PLM or PPM); the normal component is the face value. The Riemann problem is solved with HLLD (Miyoshi & Kusano 2005), with the low-Mach total pressure and the carbuncle blending toward HLL of Minoshima & Miyoshi (2021), with HLL, or with LLF. HLL uses HLLD's bounding speeds, so the two differ only inside the Riemann fan; it is there to measure what HLLD gains, and has no counterpart in Quokka. Each face keeps the bounding speeds $\alpha^\pm \ge 0$ of its Riemann fan.

### 2.3 The EMF

For the edge along $x_2$, with $x_0$ and $x_1$ the other two directions:

1. Face velocity (Q26): on each face, $u^* = (\alpha^+ u_L + \alpha^- u_R)/(\alpha^+ + \alpha^-)$ from the reconstructed normal velocities.
2. To the edge: $b_0$ and $u_0^*$ of the $x_0$ faces are reconstructed along $x_1$, giving the values below (B) and above (T) the edge; $b_1$ and $u_1^*$ of the $x_1$ faces along $x_0$, giving left (L) and right (R).
3. Corners: $\varepsilon_2^{Q} = u_0^{*} b_1 - u_1^{*} b_0$ at each corner $Q \in \{LB, LT, RB, RT\}$.
4. Averaging (LD04): with $\alpha^\pm$ at the edge the larger of the two faces that meet there,

$$\varepsilon_2 = \frac{\alpha_0^+\alpha_1^+\varepsilon^{LB} + \alpha_0^-\alpha_1^+\varepsilon^{RB} + \alpha_0^+\alpha_1^-\varepsilon^{LT} + \alpha_0^-\alpha_1^-\varepsilon^{RT}}{(\alpha_0^+ + \alpha_0^-)(\alpha_1^+ + \alpha_1^-)} + \frac{\alpha_1^+\alpha_1^-}{\alpha_1^+ + \alpha_1^-}\left(b_0^T - b_0^B\right) - \frac{\alpha_0^+\alpha_0^-}{\alpha_0^+ + \alpha_0^-}\left(b_1^R - b_1^L\right) .$$

Along one direction LD04 is the HLL flux of the transverse field, so $\mathbf b$ gets HLL-level dissipation from the edge averaging, not HLLD's. HLLD resolves a rotational discontinuity in its flux, but the field smears across one with either solver, in Quokka as here.

Reconstructing $u^*$ across the sweep needs Riemann solves on faces beyond the interior: 1, 2 or 3 rows into the ghost cells for PCM, PLM or PPM, and one ghost cell more for the carbuncle input of the outermost row.

### 2.4 Time integration

Each stage of the strong-stability-preserving Runge-Kutta method updates the cells and the faces together,

$$U \leftarrow a\,U^0 + b\,U + c\,\Delta t\,L(U), \qquad \mathbf b \leftarrow a\,\mathbf b^0 + b\,\mathbf b + c\,\Delta t\,\nabla_h\times\boldsymbol\varepsilon ,$$

with $\nabla_h\times$ the circulation of the edge EMFs around each face. The discrete divergence of a discrete curl is zero, so every stage of every tableau keeps $\nabla\cdot\mathbf b$ where it was. The time step is $\Delta t = C / \max\sum_d (|u_d| + c_{f,d})/\Delta x_d$.

### 2.5 One and two dimensions

Quokka runs MHD in 3D only. Here a direction with one cell carries one face per cell, whose low and high face are the same face, so averages, differences and reconstructions along it return the value itself. Its faces carry $u^* = u_d$ and $\alpha^\pm = 1$, which cancel out of LD04. A 2D run then equals the same problem in a periodic box four cells deep to the bit, and a 1D run to $10^{-15}$.

### 2.6 Boundaries and floors

Periodic boundaries treat face $hi + 1$ as face $lo$. An outflow boundary is Quokka's MHD diode condition for outflowing gas: ghost cells copy the boundary cell and the transverse ghost faces the boundary row, the normal ghost faces are integrated outward so that $\nabla\cdot\mathbf b = 0$ in every ghost cell, and each ghost cell's total energy is corrected by the difference of its magnetic energy and its source's, so that it has the source's pressure. A static equilibrium then stays at rest up to the boundary.

The total energy contains $b^2/2$, so where $b^2 \gg p$ the internal energy is a small difference of large numbers. A cell floored to the minimum pressure is given the smallest total energy whose internal energy, computed as the conversion to primitives computes it, is above the floor. A cell whose kinetic or magnetic energy is not finite (NaN or infinite) has no such energy: the floor leaves its total energy non-finite, and the next `timestep` stops the run with its "timestep is not finite" error, as it does without a field.

### 2.7 Radiation and chemistry

The matter-radiation coupling and the chemistry change the internal energy $e = E - \rho u^2/2 - b^2/2$ and leave the field alone: every solve subtracts the magnetic energy from $E$ before it starts and adds it back after.

## 3. Limitations

- One EMF scheme: Q26 with LD04; not Quokka's B25b averaging or FS18 and B25a EMFs, and no EMF consistent with HLLD (UCT-HLLD, Mignone & Del Zanna 2021), so rotational discontinuities smear (section 2.3).
- No first-order flux correction, which Quokka has; its shock flattening is available as `flattening = true` (off by default) and keeps PPM positive where a light, magnetised gas meets a dense one across a cell.
- Without [`DualEnergy`](hydrodynamics.md#dual-energy), the default, the internal energy is $E - \rho u^2/2 - b^2/2$, which at low plasma $\beta$ holds the truncation error of $b^2/2$. With it, gas at $\beta = 10^{-7}$ keeps its entropy ([test](tests-mhd.md#cold-compression-in-a-strong-field)), but below $\beta \approx 0.007$, where the thermal energy is under 1% of the magnetic, heat that stays under that 1% is dropped: that of reconnection, of other numerical dissipation of the field and of weak shocks ([what it costs](hydrodynamics.md#dual-energy)).
- Boundaries: periodic and outflow (Quokka's diode condition for outflowing gas, applied whatever the direction of the flow) only.
- No resistivity, AMR or tiling. The MHD step, the Boris corrections included, runs on a GPU too ([On a GPU](performance.md#on-a-gpu)).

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
