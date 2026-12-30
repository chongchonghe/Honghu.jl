# Particles

The particle module adds point masses that gravitate with the gas: their mass enters the Poisson equation of [self-gravity](gravity.md), and they move in the potential of the gas and of each other. The method is Quokka's for its CIC particles (Wibking & Krumholz 2022): cloud-in-cell (CIC) deposit and interpolation, and kick-drift-kick inside the two gravity half-kicks. Particle-particle gravity is through the mesh only (particle-mesh). A user picks a particle type, such as `Gravitating()` (Quokka's CIC particles) `Sink()` (Quokka's sink particles, which also accrete gas and form from it) or `MassiveStar()` (a star that ends as a supernova, §4), and the type defines its own components and physics; later phases (star formation, stellar populations) add types in the same way. The functions and types are documented on the reference page [Particles](reference/particles.qmd). Its test problems and what the unit tests check are on [Particle test problems](tests-particles.md).

## 1. Governing equations

$$\ddot{\mathbf x}_p = -\nabla\phi(\mathbf x_p), \qquad \nabla^2\phi = 4\pi G\Big(\rho + \sum_p m_p\,\delta(\mathbf x - \mathbf x_p)\Big),$$

with the gas momentum and energy kicked by $-\rho\nabla\phi$ as in the self-gravity module, and the same boundary conditions on $\phi$. In 2D a particle is an infinite line of mass $m_p/L_z$ per unit length, $L_z$ the box along the inactive direction, and in 1D an infinite sheet.

## 2. Numerical method

### 2.1 Deposit and interpolation

Along each active direction $d$, with $l_d = (x_d - x_{{\rm lo},d})/\Delta x_d + 1/2$, a particle touches the two cells whose centres bracket it, $i_d = \lfloor l_d\rfloor - 1$ and $i_d + 1$ (counted from zero), with weights $1 - w_d$ and $w_d$, $w_d = l_d - \lfloor l_d\rfloor$; the $2^D$ weights are products of these. This is AMReX's `ParticleInterpolator::Linear`, which Quokka uses. The deposit adds $m_p\prod_d w_d/\Delta V$ to the density of each of those cells, and the kick interpolates $\mathbf g = -\nabla\phi$, taken at cell centres by the central differences of the gas kick, with the same weights.

A particle within half a cell of the boundary deposits into a ghost cell. That part is moved back into the domain: across a periodic face onto the opposite cell, across any other face onto the adjacent one. The ghost layer of $\mathbf g$ copies the same cells. So interpolation is the exact transpose of deposition everywhere, and with it:

- the deposit holds the particles' mass to round-off;
- the momentum the kick gives gas and particles together is $\Delta t\,\Delta V\sum_{\rm cells}\rho_{\rm tot}\,\mathbf g$, $\mathbf g = -D L^{-1}4\pi G\rho_{\rm tot}$, with $D$ the central difference and $L$ the Laplacian. On a periodic box $D$ is antisymmetric and commutes with $L$, so the sum vanishes: total momentum is conserved, and a lone particle feels no force from itself, both to the solver's residual.

Quokka drops the mass that lands in a non-periodic ghost cell, and gives the particles a field computed with $\phi = 0$ in the ghost cells, unlike the gas, which feels the solver's boundary values. Honghu does neither, so that the gas and the particles feel one field.

The mesh force between two particles is not Newton's at short range. With the 7-point Laplacian and central differences it is a few per cent too strong at 4 to 8 cells and approaches $Gm/d^2$ as $(\Delta x/d)^2$ ([test problems](tests-particles.md#the-mesh-force-and-a-circular-binary)), which sets the accuracy of an orbit at a given resolution.

### 2.2 Kick-drift-kick

A step of the simulation is

$$K_{\Delta t/2}\;S^{\rm user}_{\Delta t/2}\;\big(A_{\Delta t}\,D_{\Delta t}\big)\;S^{\rm user}_{\Delta t/2}\;K_{\Delta t/2},$$

the palindrome of the self-gravity module with the drift $D$, $\mathbf x_p \leftarrow \mathbf x_p + \Delta t\,\mathbf v_p$, added to the advance $A$ of hydrodynamics and radiation, with which it commutes. Each kick $K$ solves for the potential of the gas and the particles together and kicks both. For the particles alone this is the leapfrog

$$\mathbf v^{n+1/2} = \mathbf v^n + \tfrac{\Delta t}{2}\mathbf g^n, \qquad \mathbf x^{n+1} = \mathbf x^n + \Delta t\,\mathbf v^{n+1/2}, \qquad \mathbf v^{n+1} = \mathbf v^{n+1/2} + \tfrac{\Delta t}{2}\mathbf g^{n+1},$$

second order and, at a fixed step, symplectic. It is Quokka's order: kick, advance, drift, solve, kick. The solver keeps the total density, gas plus deposited particles, that its potential was solved for, and solves again only when the current one differs bit for bit; a drift, an added or removed particle and a change of mass are found that way. The opening kick of a step still costs no solve, and a massless particle changes nothing, so a test particle in a static gas costs one solve for the whole run.

With gravitating particles nothing is kept from the previous potential (`SelfGravity(warm_start = :auto)`, the default): the default solver, `:auto`, solves by FFT for every change of the density, and `solver = :multigrid` starts each solve from zero. A multigrid solve started from the previous potential stops at the tolerance still holding part of that potential, so the force lags the particles by an error of the same sign step after step, and an orbit drifts. On the binary of [the test problems](tests-particles.md#the-mesh-force-and-a-circular-binary) over three orbits, at the default `reltol = 1e-5`:

| 3D binary, three orbits | warm: $\Delta E/E$ | V-cycles per solve | cold: $\Delta E/E$ | V-cycles per solve |
|:---|---:|---:|---:|---:|
| 8 cells apart | $+1.04\times10^{-2}$ | 7.7 | $+6.7\times10^{-4}$ | 8.1 |
| 16 cells apart | $+6.92\times10^{-2}$ | 7.4 | $-5.9\times10^{-4}$ | 8.2 |

A warm start saves almost nothing here, because particles move into new cells every step, and it needs `reltol = 1e-8` (12 cycles) to match the cold start. Gas-only runs keep the previous potential, which suits a density that changes slowly ([Self-gravity test problems](tests-gravity.md#cost-of-a-solve)); `warm_start = true` or `false` forces either.

### 2.3 Boundaries and the time step

Particles follow the hydrodynamic boundaries. Across a periodic face the position wraps; across a reflecting one it is mirrored and the normal velocity changes sign; across an outflow face the particle is removed, and the simulation's diagnostics count it, with its mass and momentum. A particle on a face is inside. Along an inactive direction the position does not change and the velocity component, which nothing moves, is kept.

The step is limited as in Quokka, by $\Delta t \le C_p\,\Delta x_{\min}/\max_p\lvert\mathbf v_p\rvert$ with $C_p = 0.5$ (`cfl_particles`), the speed taken over the active components and the limit used only when $\max_p\lvert\mathbf v_p\rvert > 10^{-5}\Delta x_{\min}/\Delta t_{\rm other}$. If nothing else limits the step and every particle is at rest, `timestep` asks for an explicit step.

### 2.4 Frozen gas and pure N-body

With `hydro = false` the gas does not evolve and is not kicked, but it still gravitates, as in Quokka, where the gas density enters the Poisson equation whether hydrodynamics is on or not. A static background, such as the uniform sphere of [the oscillation test](tests-particles.md#oscillation-through-a-uniform-body), is set this way. A pure N-body run is `hydro = false` with zero gas density: the gas floors act only with `hydro = true`, so nothing raises the density, and the source is the particles' alone.

## 3. Sink particles

A `Sink` is a gravitating particle, moved by kick-drift-kick as above, that also takes gas from the cells around it and forms where the gas is Jeans unstable. The method is Quokka's: Bondi-Hoyle-Lyttleton accretion in the form of Krumholz, McKee & Klein (2004), with Quokka's kernel, limits and MHD terms, and formation by the Jeans criterion of Truelove et al. (1997). Besides `mass`, `vx`, `vy` and `vz`, a sink stores `mdot`, the mass accreted in the last step over its length, and `Lx`, `Ly`, `Lz`, the angular momentum of the gas it has accreted, about itself, summed since it formed. Sinks need a 3D simulation with `hydro = true` and [self-gravity](gravity.md), and a simulation holds at most one type of sinks.

### 3.1 Accretion

The zone of a sink is the set of cells whose centres lie within $r_{\rm acc} = 3\,\Delta x_{\max}$ of it ($r_{\rm acc}$ is `r_acc = 3` cells, and the test of the distance has Quokka's tolerance $1.0001$ on $r_{\rm acc}^2$). Over the $N$ cells of the zone the far-field state is

$$\rho_\infty = \frac{1}{N}\sum\rho, \qquad \mathbf v_\infty = \frac{\sum\rho\mathbf v}{\sum\rho} - \mathbf v_p, \qquad c_\infty = \frac{\sum\rho\, c_s}{\sum\rho}, \qquad \beta = \frac{\sum P}{\sum E_B},$$

with $c_s = \sqrt{P/\rho}$ the isothermal sound speed of each cell and $E_B = \lvert\mathbf b\rvert^2/2$ its magnetic energy ($\beta = \infty$ without a field). The velocity is relative to the sink, so the rate does not depend on the frame. With the fast speed $c_f^2 = c_\infty^2(1 + 2/\beta)$ in place of the sound speed, the rate is

$$\dot M = 4\pi\rho_\infty r_{\rm BH}^2\sqrt{v_\infty^2 + \lambda^2 c_f^2}, \qquad r_{\rm BH} = \frac{GM}{v_\infty^2 + c_f^2}, \qquad \lambda = \frac{e^{3/2}}{4},$$

the Bondi-Hoyle-Lyttleton rate, which interpolates between Bondi's isothermal rate at $v_\infty = 0$ and the Hoyle-Lyttleton rate at $v_\infty \gg c_f$. It is spread over the zone with the weights $w = \exp(-r^2/r_K^2)$, $r_K = \min(\max(r_{\rm BH}, \Delta x_{\max}/4), r_{\rm acc}/2)$, so that a sink whose Bondi radius is resolved takes its gas from within it; with `kernel = :uniform` every cell of the cube of $(2r_{\rm acc}+1)^3$ cells around the sink's cell has $w = 1$. A cell then loses $\dot M\,w/\sum w$ per unit time to the sink.

Zones overlap, so the removal is limited per cell, over the sum of what every sink asks of it, in two passes:

1. Each sink adds to each cell of its zone the relative change of density it asks for, $f = -\dot M\,w\,\Delta t/(\sum w\,\rho\,\Delta V)$, and counts itself there.
2. In each cell the summed request $f$ sets the fraction $k$ of its mass that the cell keeps: $k = \max(1 + f, 3/4)$, so that no cell loses more than a quarter of its mass in a step; then, if $(1 + f)\rho$ is still above the Jeans density $\rho_J$ (§3.2), $k = \rho_J/\rho$, which brings the cell down to $\rho_J$ and may remove more than a quarter; and last so that $k\rho$ does not fall below the density floor (with MHD and `max_alfven_speed` $= v_{A,\max}$, below $2E_B/v_{A,\max}^2$ either), and stays strictly above the density floor, where the floor would reset the cell. As in Quokka, the Jeans test reads the request before the quarter cap.

Each sink then takes from each cell the part of the removed mass $(1 - k)\rho\,\Delta V$ that its own request is of the cell's summed request, so the gas and the sinks exchange exactly the same mass. The sink gains the mass $\Delta m$, the momentum of that gas, $\sum\Delta m_c\mathbf v_c$, so that its velocity is that of the merged mass, and the angular momentum $\sum\Delta m_c\,(\mathbf x_c - \mathbf x_p)\times(\mathbf v_c - \mathbf v_p)$; `mdot` is $\Delta m/\Delta t$. Each cell keeps its velocity, its specific internal energy and its mass fractions: the density, the momentum, the mass scalars and the gas part of the total energy, $E - E_B$, are all multiplied by $k$, and the field is untouched. The kinetic and internal energy of the accreted gas leave the grid; a sink has no energy.

### 3.2 Formation

A sink forms in a cell when three conditions hold:

- the cell is denser than the Jeans density at the grid scale, $\rho > \rho_J = J^2\pi c_s^2(1 + 0.74/\beta)/(G\Delta x_{\max}^2)$ with the Jeans number $J = 1/4$ (Truelove et al. 1997), $c_s$ the cell's isothermal sound speed and $0.74/\beta$ the magnetic support of Mouschovias & Spitzer (1976) in the form of Myers et al. (2013);
- the cell lies in no accretion zone;
- no cell within $r_{\rm acc}$ cells of it, a sphere of radius 3 cells by default, is denser (ties are allowed).

The new sink sits at the cell's centre with the mass above the Jeans density, $(\rho - \rho_J)\Delta V$, and the cell's velocity; the cell keeps $\rho_J$, its momentum and mass scalars are scaled by $\rho_J/\rho$, and its kinetic and internal energy shrink in the same proportion while $E_B$ stays. Where $\rho_J$ is at or below the density floor, the cell keeps the least density above the floor instead, and forms no sink if it has no mass above that. The flagged cells form sinks one by one in cell order, and each new sink's zone counts at once, so no second sink forms in it in the same step, two cells that tie included. Because no sink forms in the zone of another, gas that collapses near a sink is accreted by it instead of forming a second sink beside it: the zone does the work that merging does in other codes, at birth. Sinks do not merge once formed. Formation starts at `creation_start_time` (0 by default; `Inf` turns it off, and then sinks are only those placed with `add_particles!`).

### 3.3 Place in the step

Accretion, then formation, run once per step at the end of the advance, after the drift and after the state is floored, as Quokka floors it before its particle-mesh step:

$$K_{\Delta t/2}\;S^{\rm user}_{\Delta t/2}\;\big(A_{\Delta t}\,D_{\Delta t}\,\Sigma_{\Delta t}\big)\;S^{\rm user}_{\Delta t/2}\;K_{\Delta t/2},$$

with $\Sigma$ the sink step. The closing kick then solves for the density after accretion and formation, kicks the new sinks with the gas, and leaves the potential the next step opens with, so a step keeps its one Poisson solve. Quokka runs the same operations after its second kick, a first-order difference in $\Delta t$ like that of its kicks ([Self-gravity](gravity.md)). A formed sink first accretes in the next step. The accretion adds no limit to the time step; the particle Courant limit of §2.3 applies to sinks as to any moving particle.

### 3.4 Where Honghu differs from Quokka

- **The zone is cut at a non-periodic boundary**, where Quokka reads ghost cells. A ghost cell is not gas, so with the cut the mass of gas plus sinks is exact on any boundary. Across a periodic face the zone wraps; a direction periodic on one face only is refused, as the gravity solver would treat it as non-periodic.
- **A cell keeps a fraction of its mass formed directly**, $\rho_J/\rho$, where Quokka forms $1 + (\rho_J/\rho - 1)$, which rounds to zero density for $\rho_J/\rho$ below about $10^{-16}$; and the sinks divide the removed mass by their shares of the request, where Quokka scales each request by the ratio of the limited to the requested change, which overflows for a subnormal request. A cell is left strictly above the density floor, in accretion and in formation, where Quokka can leave it at or below the floor, which then resets the cell or makes again mass given to a sink.
- **A massless sink accretes nothing** in cold gas at rest, where the infinite rate below would have it take a quarter of each cell.
- **A cell is in a zone when a sink counted it**, where Quokka tests that its limited removal is negative. The two sets are the same except where the removal is zero (a cell at the floor) or underflows in the tail of the Gaussian, which would let Quokka form a sink inside a zone.
- **A sink formed in a step excludes its zone at once**, where Quokka flags every cell from one state and forms a sink in each: two cells that tie, or with the uniform kernel two maxima within each other's cube, give Quokka two sinks and Honghu one.
- **On the CPU the passes over sinks are serial**, in particle order, so the result is the same to the bit on any number of threads, with no atomic additions and none of Quokka's stripping of low-order bits (`roundoffMultiFab`). Only the scan for formation, a pass over every cell, is threaded, and its flags are gathered in cell order. On a GPU every cell of every zone is a work-item: the requests of overlapping zones add atomically, and the sums over a zone (the rate's averages, the kernel's normalisation, what a sink takes) are the device's reductions, so the result agrees with the CPU's to round-off rather than to the bit ([§6](#limitations)).
- **The place in the step**, §3.3.
- **Gas at zero pressure** (possible only with `Floors(pressure = 0)`) gives a defined rate, where Quokka's gives NaN. With a field, $\beta = 0$ makes $c_\infty^2(1 + 2/\beta)$ the product $0\cdot\infty$; Honghu takes its limit, the Alfvén speed $c_f^2 = 2\sum E_B/\sum\rho$. Without a field and at rest about the sink, $v_\infty^2 + c_f^2 = 0$ and the Bondi radius and the rate are infinite; the sink then asks each cell of its zone for all of its mass, $f = -1$, and the quarter cap of step 2 leaves it a quarter. The Jeans density has the same product, $c_s^2 \cdot 0.74/\beta$ with $c_s = 0$ and $\beta = 0$; Honghu writes it as $0.74 E_B/\rho$, equal wherever $P > 0$, so cold magnetized gas has the magnetic Jeans density, where Quokka's NaN would turn off the Jeans limit and formation without an error. A step of zero length accretes nothing and sets `mdot` to 0; formation, which depends on the state and not on the step, still runs.

## 4. Supernova feedback

A [`MassiveStar`](reference/particles.qmd#MassiveStar) is a star that ends its life as a supernova. It stores `mass`, a velocity, `birth_time`, `death_time` and `stage`, which starts at [`SN_PROGENITOR`](reference/particles.qmd#SN_PROGENITOR). It moves at constant velocity, or gravitates with `gravitating = true`. At the end of the step in which its `death_time` falls, it explodes: it deposits its supernova into the gas, gives the gas its ejecta, $M_{\rm ej} = 10\,M_\odot$ or what it holds above $M_{\rm rem,min} = 1.4\,M_\odot$ if that is less, so that gas plus star keep their mass, and its stage becomes [`SN_REMNANT`](reference/particles.qmd#SN_REMNANT). Two schemes put the supernova on the grid: [`SNThermalOrThermalMomentum`](reference/particles.qmd#SNThermalOrThermalMomentum), the default, the composite thermal and momentum scheme of He et al. (2026, §3.2) that Quokka runs (`SN_thermal_or_thermal_momentum`), and [`SNThermalOnly`](reference/particles.qmd#SNThermalOnly), heat alone (Quokka's `SN_thermal_only`), kept as the comparison that shows why the momentum is needed.

### 4.1 Choice of the scheme

A supernova injected as heat into a kernel that does not resolve the radius at which the remnant forms its cold shell radiates the heat before it does work, and the remnant ends with too little momentum (overcooling). The candidates differ in how they avoid this. Delayed cooling (Stinson et al. 2006) switches the cooling off in the heated gas for a set time, and stochastic heating (Dalla Vecchia & Schaye 2012) concentrates the energy of several supernovae into fewer, hotter events; both add a free parameter and change the gas's thermodynamics, not only the injection. Mechanical feedback (Kimm & Cen 2014; Hopkins et al. 2018) and the TIGRESS prescription (Kim & Ostriker 2017) inject the momentum the remnant would reach at the end of its energy-conserving phase where the kernel cannot resolve that phase, with the terminal momentum fitted to resolved simulations (Kim & Ostriker 2015). The composite scheme is of that second family: it needs no parameter beyond the fits, adds exactly the mass, momentum and energy of one explosion whose kernel lies inside the box (with the changes of §4.4; the exceptions are in §4.2 and §4.5), and does not depend on the order of the stars (§4.5). At a fixed 4 pc it keeps the remnant's final momentum within 25% of the terminal momentum from $n_{\rm H} = 0.1$ to 100 cm$^{-3}$, where heat alone falls to 2% to 3% of it from 25 cm$^{-3}$ up ([test problems](tests-particles.md#supernova-remnants-in-a-uniform-medium)).

### 4.2 The kernel

A supernova is deposited over the sphere of radius $r_K = 3\Delta x$ about the centre of the star's cell. The weight $\omega_{ijk}$ of each cell of the $7^3$ block is the fraction of the cell inside that sphere, normalised so that $\sum\omega_{ijk} = 1$; the normalisation is the sphere's volume in cells, $V_K = 36\pi$, to $5\times10^{-6}$. The weights are Quokka's table, to every digit. A deposit $X$ puts $\omega_{ijk}X/\Delta V$ into each cell. Across a direction periodic on both faces the kernel wraps; across another face the part outside the box is lost, and `sim.diag.sn_mass_lost` counts its ejecta and `sim.diag.sn_energy_lost` its energy (gas also leaves through an outflow face, so neither is conserved there in any case). Its momentum is lost uncounted, and the radial momenta no longer cancel, so a star near such a face gives the gas a net momentum pointing away from it. The weights are those of a sphere on cubic cells, so supernova feedback refuses cells that are not cubic.

### 4.3 The thermal-only scheme

`SNThermalOnly` deposits the ejecta mass $M_{\rm ej}$ with the star's velocity $\mathbf v_s$, and the energy $E_{\rm sn} + \tfrac12 M_{\rm ej}v_s^2$, $E_{\rm sn} = 10^{51}$ erg, as heat:

$$\Delta\rho = \frac{\omega M_{\rm ej}}{\Delta V}, \qquad \Delta\mathbf p = \frac{\omega M_{\rm ej}\mathbf v_s}{\Delta V}, \qquad \Delta E = \frac{\omega\,(E_{\rm sn} + \tfrac12 M_{\rm ej}v_s^2)}{\Delta V}.$$

This is right where the kernel is small against the radius at which the remnant forms its cold shell, $r_{\rm sf} = 22.6\,{\rm pc}\,n_{\rm H}^{-0.42}$ (Kim & Ostriker 2015): the Sedov-Taylor phase is then resolved, and the remnant builds its momentum on the grid. Where it is not, the heated gas is dense enough to radiate its energy before it does work.

### 4.4 The composite scheme

`SNThermalOrThermalMomentum` deposits, besides the ejecta and the energy, a radial momentum chosen by how well the kernel resolves the remnant. The gas mass in the kernel and the ambient density of H nuclei are

$$M_{\rm snr} = V_K\Delta V\sum\omega_{ijk}\rho_{ijk} + M_{\rm ej}, \qquad n_{\rm H} = \frac{X_{\rm H}}{m_u}\sum\omega_{ijk}\rho_{ijk},$$

with $X_{\rm H} = 1/(1 + 0.1\times3.971)$, the hydrogen mass fraction of the cooling table. Their ratio to the shell-formation mass $M_{\rm sf} = 1679\,M_\odot\,n_{\rm H}^{-0.26}$ (Kim & Ostriker 2015), $\mathcal R_M = M_{\rm snr}/M_{\rm sf}$, sets the momentum

$$|\mathbf p_{\rm radial}| = f\,P_{\rm snr}, \qquad P_{\rm snr} = 2.8\times10^5\,M_\odot\,{\rm km\,s^{-1}}\;n_{\rm H}^{-0.17}, \qquad f = \begin{cases} 1, & \mathcal R_M \ge 1 \ (\texttt{MC}) \\ 0.529\sqrt{\mathcal R_M}, & 0.027 < \mathcal R_M < 1 \ (\texttt{ST}) \\ 0, & \mathcal R_M \le 0.027 \ (\texttt{EJ}). \end{cases}$$

In the momentum-conserving regime (`MC`) the shell would form inside the kernel, so the remnant is given its terminal momentum, with the kinetic energy $P_{\rm snr}^2/2M_{\rm snr} \le P_{\rm snr}^2/2M_{\rm sf} = 0.46\,E_{\rm sn}\,n_{\rm H}^{-0.08}$. In the Sedov-Taylor regime (`ST`), $f^2 = 0.28\,\mathcal R_M$, so the kinetic energy deposited, $(fP_{\rm snr})^2/2M_{\rm snr} = 0.28\,P_{\rm snr}^2/2M_{\rm sf}$, does not depend on the kernel's mass; the factor 0.28 is the kinetic fraction of a Sedov-Taylor blast (Kim & Ostriker 2017). In the ejecta regime (`EJ`) the Sedov-Taylor phase is resolved, and the supernova is heat only, as in the thermal-only scheme. At $\mathcal R_M = 1$, $f$ jumps from 0.529 to 1, which shows in the results as a step in the final momentum ([test problems](tests-particles.md#supernova-remnants-in-a-uniform-medium)). [`sn_momentum_fraction`](reference/particles.qmd#sn_momentum_fraction) returns $f$ and $\mathcal R_M$. If `p_term` sets another $P_{\rm snr}$, $M_{\rm sf}$ scales with its square, so the kinetic energy $P_{\rm snr}^2/2M_{\rm sf}$ is unchanged.

The momentum of each cell points from the kernel's centre, the centre of the star's cell, to the cell's centre, $\mathbf p_{\rm radial} = \omega f P_{\rm snr}\hat{\mathbf r}/\Delta V$, and is zero in the star's own cell. The weights are symmetric about that point, so the radial momenta cancel wherever the star sits in its cell. With `smooth_velocity = true` (the default), the gas of every cell of nonzero weight (251 cells, $\mathcal K$) first takes the centre-of-mass velocity of that gas and the ejecta

$$\mathbf v_{\rm COM} = \frac{\Delta V\sum_{\mathcal K}\mathbf p_{ijk} + M_{\rm ej}\mathbf v_s}{\Delta V\sum_{\mathcal K}\rho_{ijk} + M_{\rm ej}},$$

and each cell receives

$$\Delta\rho = \frac{\omega M_{\rm ej}}{\Delta V}, \qquad \Delta\mathbf p = (\rho + \Delta\rho)\,\mathbf v_{\rm COM} - \mathbf p + \mathbf p_{\rm radial}, \qquad \Delta E = \frac{\omega\,(E_{\rm sn} + K_{\rm rel})}{\Delta V} + \mathbf v_{\rm COM}\cdot\mathbf p_{\rm radial} + \tfrac12(\rho + \Delta\rho)v_{\rm COM}^2 - \frac{|\mathbf p|^2}{2\rho},$$

with $K_{\rm rel} = \tfrac12M_{\rm ej}v_s^2 + \Delta V\sum_{\mathcal K}|\mathbf p|^2/2\rho - \tfrac12(\Delta V\sum_{\mathcal K}\rho + M_{\rm ej})v_{\rm COM}^2 \ge 0$, the kinetic energy of gas and ejecta in their centre-of-mass frame. The term $\mathbf v_{\rm COM}\cdot\mathbf p_{\rm radial}$ is the work of the radial momentum against the bulk motion and sums to zero over the kernel. The last two terms give each cell the kinetic energy of its own reset, and the reset releases $K_{\rm rel}$ in total, which is spread as heat by the weights. The energy added is therefore $E_{\rm sn}$ plus the ejecta's kinetic energy, the momentum added is $M_{\rm ej}\mathbf v_s$, both exactly, and the deposit does not depend on the frame (Galilean invariance). With `smooth_velocity = false`, $\Delta\mathbf p = \mathbf p_{\rm radial} + \omega M_{\rm ej}\mathbf v_s/\Delta V$, the energy terms after $\mathbf v_{\rm COM}\cdot\mathbf p_{\rm radial}$ are replaced by $\mathbf p\cdot\mathbf p_{\rm radial}/\rho$, and $K_{\rm rel} = \tfrac12M_{\rm ej}v_s^2$. Those terms do not sum to zero in gas whose velocity varies across the kernel, so without the smoothing the energy added is exact only in gas moving as one.

These choices depart from Quokka's code, each to conserve exactly what it would not. Quokka points $\hat{\mathbf r}$ from the star, so a star half a cell from its cell's centre gives the gas a net momentum of $0.16\,P_{\rm snr}$ at $n_{\rm H} = 10$. Quokka takes $\mathbf v_{\rm COM}$ from the weighted sums times $V_K = 113$ cells but resets all 251 cells, so a star running at 100 km/s through gas at rest adds 2.2 times its ejecta's momentum. And Quokka takes the kinetic energy of each cell's reset from that cell's own energy, so the limiter (§4.5) scales the momentum of an edge cell of small weight whose reset raises its kinetic energy: with the first two changes alone, a star running through lumpy, moving gas still added 0.5% too little momentum. Quokka also deposits $M_{\rm ej}$ whatever the star's mass, which creates mass for a star lighter than $M_{\rm ej} + M_{\rm rem,min}$. For a star at rest at its cell's centre in gas at rest, as in the remnant test, the two deposits are the same.

The paper's text describes a kinetic deposit in the `EJ` regime and gives Quokka's scheme a lower $T_{\max}$ there than heat alone; Quokka's code, which Honghu follows, deposits heat, and the two schemes are then the same scheme.

### 4.5 Several supernovae and the limiter

Every supernova of a step reads the state from before any of them, and their deposits are summed into one buffer before anything is added to the gas. The result therefore does not depend on the order of the stars, to round-off (a simulation holds one particle type with supernova feedback, since each type's buffer is applied on its own), unlike the original TIGRESS prescription, which homogenises the kernel before each deposit (He et al. 2026). The buffer is then added cell by cell. The thermal-only buffer is added as it is. The composite buffer goes through a limiter that keeps the specific internal energy $e = E_{\rm int}/\rho$ of every cell from falling: with $E_{\rm int}' = e\,(\rho + \Delta\rho)$,

- if $E_{\rm int}' + |\mathbf p + \Delta\mathbf p|^2/2(\rho + \Delta\rho) \le E + \Delta E$, the momentum is added in full, and what the total energy holds beyond that is heat;
- otherwise the momentum change is scaled by the largest $\lambda \in [0, 1]$ for which the kinetic energy fits, $|\mathbf p + \lambda\Delta\mathbf p|^2/2(\rho + \Delta\rho) = E + \Delta E - E_{\rm int}'$;
- if not even $\lambda = 0$ fits, the cell keeps its velocity and its specific internal energy.

The magnetic energy is kept out of $E_{\rm int}$ in all three. The second branch loses momentum, and the third adds energy: keeping the velocity of a cell whose density grows raises its kinetic energy above what $E + \Delta E$ holds. Neither happens for one explosion in gas whose energy covers its reset (§4.4), but both can where kernels overlap in one step: the summed deposits carry each one's radial momentum, and the kinetic energy of their sum exceeds the sum of their kinetic energies, so a cluster that explodes in one step adds less radial momentum than its stars would one at a time. Mass scalars are multiplied by $(\rho + \Delta\rho)/\rho$: the ejecta take the mass fractions of the gas they join, where Quokka adds nothing to its scalars unless a yield is set.

### 4.6 Place in the step

The state is floored, and then the supernovae are deposited, after the closing gravity kick, at the end of the step; a star whose `death_time` is before $t + \Delta t$ explodes then. At the end of the step, the next step's time step ([`timestep`](reference/simulation.qmd#timestep)) is sized by the hot remnant, and the cooling acts on the remnant only over that step. Deposited before the closing kick, where the sinks act, the remnant would first be cooled for half of a step whose length was set by the gas before the explosion, not by the remnant. The cost is one more Poisson solve on a step with a supernova, since the next opening kick sees the ejecta's density. [`radial_momentum`](reference/particles.qmd#radial_momentum) measures the remnant's momentum, $p_r = \int\rho\,\mathbf v\cdot\hat{\mathbf r}\,dV$ about the star.

## 5. Particle types, components and physics modules

A user picks particle types; each type defines in the source what its particles store and what acts on them. [How to set up a simulation](howto-setup.md#particles) shows how to add particles to a run.

- A type is a struct, a subtype of [`AbstractParticleType`](reference/particles.qmd#AbstractParticleType), whose fields are a `name` and the type's physical parameters. The name keys `sim.particles`, `add_particles!`, the output and the checkpoint; it is the type's name in lower case by default, and two populations of one type get two names, `(Gravitating(), Gravitating(name = :dark))`.
- Components come from one fixed vocabulary, [`PARTICLE_COMPONENTS`](reference/particles.qmd#PARTICLE_COMPONENTS), with a kind and a meaning for each name: one real number, one integer, or one real number per radiation group. A type lists its own with [`particle_components`](reference/particles.qmd#particle_components); the positions `:x`, `:y`, `:z` belong to every type.
- Storage is a `NamedTuple` of vectors keyed by the component names, so `ps.mass[i]` is resolved when the code compiles. There is no table of component indices to keep by hand, which is the difference from Quokka's per-type `AMREX_ENUM` indices.
- Physics is composed of internal modules ([`particle_physics`](reference/particles.qmd#particle_physics)), each declaring the components it needs ([`required_components`](reference/particles.qmd#required_components)); a type whose components lack them is refused when the simulation is built. A module acts through hooks (deposit mass, kick, drift), each with a no-op default, so gravity, written once as [`CICGravity`](reference/particles.qmd#CICGravity), works for every type that gravitates, and a new module changes no existing one.
- A simulation holds a tuple of particle sets, `sim.particles`, so the code over all of them is unrolled and dispatched statically. Particles are added with [`add_particles!`](reference/particles.qmd#add_particles-bang) and removed with [`remove_particles!`](reference/particles.qmd#remove_particles-bang), which keeps their order.

A type is one struct and two methods. `Sink`, shortened:

```julia
struct Sink <: AbstractParticleType
    name::Symbol
    r_acc::Int                                 # accretion radius, in cells
    kernel::Symbol
    max_alfven_speed::Union{Nothing,Float64}
    creation_start_time::Float64
end
particle_components(::Type{Sink}) = (:mass, :vx, :vy, :vz, :mdot, :Lx, :Ly, :Lz)
particle_physics(s::Sink) = (CICGravity(), SinkAccretion(s.r_acc, ...), SinkFormation(s.r_acc, s.creation_start_time))
```

with any new component (here `:mdot`, `:Lx`, `:Ly`, `:Lz`) added to the vocabulary. The list of types is open: a user can define one the same way outside the package, from the components of the vocabulary. Types are named for the physical object, with each type's docstring giving its Quokka name:

| Honghu type            | Quokka                   |                                                               |
|:-----------------------|:-------------------------|:--------------------------------------------------------------|
| `Gravitating`          | `CIC`                    | this version                                                  |
| `Sink`                 | `Sink`                   | this version: accretion and formation (§3)                    |
| `MassiveStar`          | `Test` at `SNProgenitor` | this version: supernova feedback (§4)                         |
| `Radiating`            | `Rad`                    | planned: luminosity per group, birth and death times, no mass |
| `GravitatingRadiating` | `CICRad`                 | planned: `Gravitating` and `Radiating` together               |
| `Star`                 | `Star`                   | planned: a star with a stellar-evolution model                |
| `StellarPopulation`    | `StochasticStellarPop`   | planned: a sampled stellar population                         |

Quokka's `Test` type, every feature at once, has no counterpart. The planned names are proposals until their phase.

## 6. Limitations

- On the CPU the deposit runs serially, in particle order, which is what makes it the same to the bit on any number of threads; it is $O(N_p)$, negligible beside a solve at the particle counts of this phase. On a GPU (`on_backend`, [Performance](performance.md#on-a-gpu)) gravitating particles live in device vectors and every pass over them is a kernel, one work-item per particle: the drift, the kicks, the boundaries (a particle leaving through an outflow face is removed there too, its loss counted by a reduction), the time step and the deposit, which adds atomically (Atomix, as KernelAbstractions does) and so in an order of its own: the density agrees with the CPU's to round-off, not to the bit. The deposit is redone only when a particle has moved, changed its mass, or come or gone, so that a step keeps its one Poisson solve. Only `add_particles!` and `remove_particles!` copy the particles (not the grid) to the host and back. Supernova feedback runs there too, in three passes on a step with an explosion: a kernel gathers the $7^3$ block of each exploding star into a small array, the host computes the deposits from it as on the CPU, and a kernel over the touched cells applies the limiter, one work-item per cell. On an AMD GPU the deposit is then the CPU's to the bit (on an NVIDIA GPU to round-off, [Performance](performance.md#on-a-gpu)), and conserves as it does, for two copies of a few hundred cells per explosion rather than of the grid; a step without one costs a reduction over the stars. Sinks run there too: each pass over the zones is a kernel with one work-item per cell of each sink's zone, a cell's gas is taken once, by the first sink to claim it (a compare-and-swap on its zone count), which does not change the result: the fraction the cell keeps depends only on its state and its summed request, not on the sink that applies it, and formation scans the cells in a cell kernel and copies to the host only the few flagged cells, to choose among them in cell order as the CPU does.
- No star formation, no feedback but supernovae, and no particle identities: a particle is known by its position in the list, which removal keeps in order and formation extends at the end.
- Supernova feedback is three-dimensional, needs the gas, is in CGS units with `T = Float64`, and does not run with the Boris correction, whose momentum sources kick $(\rho + \rho_A)\mathbf u$. Stars are placed with [`add_particles!`](reference/particles.qmd#add_particles-bang), with their death times. The ejecta mass and energy are the same for every star, and no metals are tracked. The deposit is computed serially, a few hundred cells per explosion, into a sparse buffer of the cells touched, filled only on a step with a supernova, and applied cell by cell, by a loop on the CPU and by a kernel on a GPU. One particle type may carry it, and the cells must be cubic.
- Sinks are 3D only, as Quokka's, and do not merge once formed; their accretion costs $O(N_{\rm sink}(2r_{\rm acc}+1)^3)$ per step, serial over sinks on the CPU.
- One level: the force is softened at the scale of the grid, and orbits closer than about 8 cells are a few per cent off.

## References

- Dalla Vecchia, C. & Schaye, J. 2012, MNRAS, 426, 140.
- He, C.-C., Wibking, B. D., Vijayan, A., Krumholz, M. R. & Li, P. S. 2026, arXiv:2509.18261.
- Hockney, R. W. & Eastwood, J. W. 1988, Computer Simulation Using Particles (Bristol: Hilger).
- Hopkins, P. F., Wetzel, A., Kereš, D., et al. 2018, MNRAS, 477, 1578.
- Kim, C.-G. & Ostriker, E. C. 2015, ApJ, 802, 99.
- Kim, C.-G. & Ostriker, E. C. 2017, ApJ, 846, 133.
- Kimm, T. & Cen, R. 2014, ApJ, 788, 121.
- Krumholz, M. R., McKee, C. F. & Klein, R. I. 2004, ApJ, 611, 399.
- Mouschovias, T. Ch. & Spitzer, L., Jr. 1976, ApJ, 210, 326.
- Myers, A. T., McKee, C. F., Cunningham, A. J., Klein, R. I. & Krumholz, M. R. 2013, ApJ, 766, 97.
- Stinson, G., Seth, A., Katz, N., et al. 2006, MNRAS, 373, 1074.
- Truelove, J. K., Klein, R. I., McKee, C. F., Holliman, J. H., II, Howell, L. H. & Greenough, J. A. 1997, ApJ, 489, L179.
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
- Quokka, `src/particles/` (`particle_deposition.hpp`, `PhysicsParticles.hpp`, `particle_accretion.hpp`, `particle_creation.hpp`, `particle_utils.hpp`) and `src/simulation.hpp` (`kickParticlesAllLevels`, `calculateGpotAllLevels`, `particleMeshInteraction`); AMReX, `Src/Particle/AMReX_ParticleInterpolators.H`.
