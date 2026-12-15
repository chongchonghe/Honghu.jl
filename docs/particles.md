# Particles

The particle module adds point masses that gravitate with the gas: their mass enters the Poisson equation of [self-gravity](gravity.md), and they move in the potential of the gas and of each other. The method is Quokka's for its CIC particles (Wibking & Krumholz 2022): cloud-in-cell (CIC) deposit and interpolation, and kick-drift-kick inside the two gravity half-kicks. Particle-particle gravity is through the mesh only (particle-mesh). A user picks a particle type, such as `Gravitating()` (Quokka's CIC particles) or `MassiveStar()` (a star that ends as a supernova, §4), and the type defines its own components and physics; later phases (sinks, star formation) add types in the same way. The functions and types are documented on the reference page [Particles](reference/particles.qmd). Its test problems and what the unit tests check are on [Particle test problems](tests-particles.md).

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

With gravitating particles each solve starts from zero (`SelfGravity(warm_start = :auto)`, the default). A solve started from the previous potential stops at the tolerance still holding part of that potential, so the force lags the particles by an error of the same sign step after step, and an orbit drifts. On the binary of [the test problems](tests-particles.md#the-mesh-force-and-a-circular-binary) over three orbits, at the default `reltol = 1e-5`:

| 3D binary, three orbits | warm: $\Delta E/E$ | V-cycles per solve | cold: $\Delta E/E$ | V-cycles per solve |
|:---|---:|---:|---:|---:|
| 8 cells apart | $+1.04\times10^{-2}$ | 7.7 | $+6.7\times10^{-4}$ | 8.1 |
| 16 cells apart | $+6.92\times10^{-2}$ | 7.4 | $-5.9\times10^{-4}$ | 8.2 |

A warm start saves almost nothing here, because particles move into new cells every step, and it needs `reltol = 1e-8` (12 cycles) to match the cold start. Gas-only runs keep the warm start, which suits a density that changes slowly ([Self-gravity test problems](tests-gravity.md#cost-of-a-solve)); `warm_start = true` or `false` forces either.

### 2.3 Boundaries and the time step

Particles follow the hydrodynamic boundaries. Across a periodic face the position wraps; across a reflecting one it is mirrored and the normal velocity changes sign; across an outflow face the particle is removed, and the simulation's diagnostics count it, with its mass and momentum. A particle on a face is inside. Along an inactive direction the position does not change and the velocity component, which nothing moves, is kept.

The step is limited as in Quokka, by $\Delta t \le C_p\,\Delta x_{\min}/\max_p\lvert\mathbf v_p\rvert$ with $C_p = 0.5$ (`cfl_particles`), the speed taken over the active components and the limit used only when $\max_p\lvert\mathbf v_p\rvert > 10^{-5}\Delta x_{\min}/\Delta t_{\rm other}$. If nothing else limits the step and every particle is at rest, `timestep` asks for an explicit step.

### 2.4 Frozen gas and pure N-body

With `hydro = false` the gas does not evolve and is not kicked, but it still gravitates, as in Quokka, where the gas density enters the Poisson equation whether hydrodynamics is on or not. A static background, such as the uniform sphere of [the oscillation test](tests-particles.md#oscillation-through-a-uniform-body), is set this way. A pure N-body run is `hydro = false` with zero gas density: the gas floors act only with `hydro = true`, so nothing raises the density, and the source is the particles' alone.

## 3. Particle types, components and physics modules

A user picks particle types; each type defines in the source what its particles store and what acts on them. [How to set up a simulation](howto-setup.md#particles) shows how to add particles to a run.

- A type is a struct, a subtype of [`AbstractParticleType`](reference/particles.qmd#AbstractParticleType), whose fields are a `name` and the type's physical parameters. The name keys `sim.particles`, `add_particles!`, the output and the checkpoint; it is the type's name in lower case by default, and two populations of one type get two names, `(Gravitating(), Gravitating(name = :dark))`.
- Components come from one fixed vocabulary, [`PARTICLE_COMPONENTS`](reference/particles.qmd#PARTICLE_COMPONENTS), with a kind and a meaning for each name: one real number, one integer, or one real number per radiation group. A type lists its own with [`particle_components`](reference/particles.qmd#particle_components); the positions `:x`, `:y`, `:z` belong to every type.
- Storage is a `NamedTuple` of vectors keyed by the component names, so `ps.mass[i]` is resolved when the code compiles. There is no table of component indices to keep by hand, which is the difference from Quokka's per-type `AMREX_ENUM` indices.
- Physics is composed of internal modules ([`particle_physics`](reference/particles.qmd#particle_physics)), each declaring the components it needs ([`required_components`](reference/particles.qmd#required_components)); a type whose components lack them is refused when the simulation is built. A module acts through hooks (deposit mass, kick, drift), each with a no-op default, so gravity, written once as [`CICGravity`](reference/particles.qmd#CICGravity), works for every type that gravitates, and a new module changes no existing one.
- A simulation holds a tuple of particle sets, `sim.particles`, so the code over all of them is unrolled and dispatched statically. Particles are added with [`add_particles!`](reference/particles.qmd#add_particles-bang) and removed with [`remove_particles!`](reference/particles.qmd#remove_particles-bang), which keeps their order.

A later phase adds a type as one struct and two methods:

```julia
struct Sink{T} <: AbstractParticleType
    name::Symbol
    r_acc::T                                   # accretion radius, in cells
end
Sink(; name = :sink, r_acc = 4) = Sink(name, r_acc)
particle_components(::Type{<:Sink}) = (:mass, :vx, :vy, :vz, :acc_rate, :Lx, :Ly, :Lz)
particle_physics(s::Sink) = (CICGravity(), Accretion(s.r_acc))
```

with any new component (here `:acc_rate`, `:Lx`, `:Ly`, `:Lz`) added to the vocabulary. The list of types is open: a user can define one the same way outside the package, from the components of the vocabulary. Types are named for the physical object, with each type's docstring giving its Quokka name:

| Honghu type | Quokka | |
|:---|:---|:---|
| `Gravitating` | `CIC` | this version |
| `MassiveStar` | `Test` at stage `SNProgenitor`; the high-mass stars of `StochasticStellarPop` | this version: supernova feedback (§4) |
| `Radiating` | `Rad` | planned: luminosity per group, birth and death times, no mass |
| `GravitatingRadiating` | `CICRad` | planned: `Gravitating` and `Radiating` together |
| `Sink` | `Sink` | planned: accretion |
| `Star` | `Star` | planned: a star with a stellar-evolution model |
| `StellarPopulation` | `StochasticStellarPop` | planned: a sampled stellar population |

Quokka's `Test` type, every feature at once, has no counterpart. The planned names are proposals until their phase.

## 4. Supernova feedback

A [`MassiveStar`](reference/particles.qmd#MassiveStar) is a star that ends its life as a supernova. It stores `mass`, a velocity, `birth_time`, `death_time` and `stage`, which starts at [`SN_PROGENITOR`](reference/particles.qmd#SN_PROGENITOR). It moves at constant velocity, or gravitates with `gravitating = true`. At the end of the step in which its `death_time` falls, it explodes: it deposits its supernova into the gas, its mass falls to $\max(M_{\rm rem,min}, m - M_{\rm ej})$ with $M_{\rm rem,min} = 1.4\,M_\odot$, and its stage becomes [`SN_REMNANT`](reference/particles.qmd#SN_REMNANT). The prescription is Quokka's (He et al. 2026, §3.2), transliterated from Quokka's `particle_deposition.hpp`. Its two schemes are kept: [`SNThermalOrThermalMomentum`](reference/particles.qmd#SNThermalOrThermalMomentum), Quokka's default (`SN_thermal_or_thermal_momentum`), and [`SNThermalOnly`](reference/particles.qmd#SNThermalOnly) (`SN_thermal_only`), the comparison that shows why the momentum is needed.

### 4.1 The kernel

A supernova is deposited over the sphere of radius $r_K = 3\Delta x$ about the centre of the star's cell. The weight $\omega_{ijk}$ of each cell of the $7^3$ block is the fraction of the cell inside that sphere, normalised so that $\sum\omega_{ijk} = 1$; the normalisation is the sphere's volume in cells, $V_K = 36\pi$, to $5\times10^{-6}$. The weights are Quokka's table, digit for digit. A deposit $X$ puts $\omega_{ijk}X/\Delta V$ into each cell. Across a periodic face the kernel wraps; across another face the part outside the box is lost, and `sim.diag.sn_mass_lost` counts its ejecta.

### 4.2 The thermal-only scheme

`SNThermalOnly` deposits the ejecta mass $M_{\rm ej} = 10\,M_\odot$ with the star's velocity $\mathbf v_s$, and the energy $E_{\rm sn} + \tfrac12 M_{\rm ej}v_s^2$, $E_{\rm sn} = 10^{51}$ erg, as heat:

$$\Delta\rho = \frac{\omega M_{\rm ej}}{\Delta V}, \qquad \Delta\mathbf p = \frac{\omega M_{\rm ej}\mathbf v_s}{\Delta V}, \qquad \Delta E = \frac{\omega\,(E_{\rm sn} + \tfrac12 M_{\rm ej}v_s^2)}{\Delta V}.$$

This is right where the kernel is small against the radius at which the remnant forms its cold shell, $r_{\rm sf} = 22.6\,{\rm pc}\,n_{\rm H}^{-0.42}$ (Kim & Ostriker 2015): the Sedov-Taylor phase is then resolved, and the remnant builds its momentum on the grid. Where it is not, the heated gas is dense enough to radiate its energy before it does work, and the remnant ends with too little momentum ([test problems](tests-particles.md#supernova-remnants-in-a-uniform-medium)).

### 4.3 The composite scheme

`SNThermalOrThermalMomentum` deposits, besides the ejecta and the energy, a radial momentum chosen by how well the kernel resolves the remnant. The gas mass in the kernel and the ambient density of H nuclei are

$$M_{\rm snr} = V_K\Delta V\sum\omega_{ijk}\rho_{ijk} + M_{\rm ej}, \qquad n_{\rm H} = \frac{X_{\rm H}}{m_u}\sum\omega_{ijk}\rho_{ijk},$$

with Quokka's $X_{\rm H} = 1/(1 + 0.1\times3.971)$. Their ratio to the shell-formation mass $M_{\rm sf} = 1679\,M_\odot\,n_{\rm H}^{-0.26}$ (Kim & Ostriker 2015), $\mathcal R_M = M_{\rm snr}/M_{\rm sf}$, sets the momentum

$$|\mathbf p_{\rm radial}| = f\,P_{\rm snr}, \qquad P_{\rm snr} = 2.8\times10^5\,M_\odot\,{\rm km\,s^{-1}}\;n_{\rm H}^{-0.17}, \qquad f = \begin{cases} 1, & \mathcal R_M \ge 1 \ (\texttt{MC}) \\ 0.529\sqrt{\mathcal R_M}, & 0.027 < \mathcal R_M < 1 \ (\texttt{ST}) \\ 0, & \mathcal R_M \le 0.027 \ (\texttt{EJ}). \end{cases}$$

In the momentum-conserving regime (`MC`) the shell would form inside the kernel, so the remnant is given its terminal momentum, with the kinetic energy $P_{\rm snr}^2/2M_{\rm snr} \le P_{\rm snr}^2/2M_{\rm sf} = 0.46\,E_{\rm sn}\,n_{\rm H}^{-0.08}$. In the Sedov-Taylor regime (`ST`), $f^2 = 0.28\,\mathcal R_M$, so the kinetic energy deposited, $(fP_{\rm snr})^2/2M_{\rm snr} = 0.28\,P_{\rm snr}^2/2M_{\rm sf}$, does not depend on the kernel's mass; Quokka takes the factor 0.28 from the kinetic fraction of a Sedov-Taylor blast (Kim & Ostriker 2017). In the ejecta regime (`EJ`) the Sedov-Taylor phase is resolved, and the supernova is heat only, as in the thermal-only scheme. At $\mathcal R_M = 1$, $f$ jumps from 0.529 to 1, which shows in the results as a step in the final momentum ([test problems](tests-particles.md#supernova-remnants-in-a-uniform-medium)). [`sn_momentum_fraction`](reference/particles.qmd#sn_momentum_fraction) returns $f$ and $\mathcal R_M$. If `p_term` sets another $P_{\rm snr}$, $M_{\rm sf}$ scales with its square, so the kinetic energy $P_{\rm snr}^2/2M_{\rm sf}$ is unchanged.

The momentum of each cell points from the star to the cell's centre, $\mathbf p_{\rm radial} = \omega f P_{\rm snr}\hat{\mathbf r}/\Delta V$, and is zero in a cell whose centre is the star's position. With `smooth_velocity = true` (the default), the gas in the kernel first takes the remnant's centre-of-mass velocity

$$\mathbf v_{\rm COM} = \frac{V_K\Delta V\sum\omega_{ijk}\mathbf p_{ijk} + M_{\rm ej}\mathbf v_s}{M_{\rm snr}},$$

and each cell receives

$$\Delta\rho = \frac{\omega M_{\rm ej}}{\Delta V}, \qquad \Delta\mathbf p = (\rho + \Delta\rho)\,\mathbf v_{\rm COM} - \mathbf p + \mathbf p_{\rm radial}, \qquad \Delta E = \frac{\omega\,(E_{\rm sn} + \tfrac12 M_{\rm ej}v_s^2)}{\Delta V} + \mathbf v_{\rm COM}\cdot\mathbf p_{\rm radial}.$$

The cross term is the work of the radial momentum against the bulk motion; it sums to zero over the kernel, so the energy added is $E_{\rm sn}$ plus the ejecta's kinetic energy, and the deposit does not depend on the frame (Galilean invariance). With `smooth_velocity = false`, $\Delta\mathbf p = \mathbf p_{\rm radial} + \omega M_{\rm ej}\mathbf v_s/\Delta V$ and the cross term is $\mathbf p\cdot\mathbf p_{\rm radial}/\rho$, as Quokka allows.

### 4.4 Several supernovae and the limiter

Every supernova of a step reads the state from before any of them, and their deposits are summed into one buffer before anything is added to the gas. The result therefore does not depend on the order of the stars, to round-off, unlike the original TIGRESS prescription, which homogenises the kernel before each deposit (He et al. 2026). The buffer is then added cell by cell. The thermal-only buffer is added as it is. The composite buffer goes through Quokka's limiter, which keeps the specific internal energy $e = E_{\rm int}/\rho$ of every cell from falling: with $E_{\rm int}' = e\,(\rho + \Delta\rho)$,

- if $E_{\rm int}' + |\mathbf p + \Delta\mathbf p|^2/2(\rho + \Delta\rho) \le E + \Delta E$, the momentum is added in full, and what the total energy holds beyond that is heat;
- otherwise the momentum change is scaled by the largest $\lambda \in [0, 1]$ for which the kinetic energy fits, $|\mathbf p + \lambda\Delta\mathbf p|^2/2(\rho + \Delta\rho) = E + \Delta E - E_{\rm int}'$;
- if not even $\lambda = 0$ fits, the cell keeps its velocity and its specific internal energy.

The magnetic energy is kept out of $E_{\rm int}$ in all three. Mass scalars are multiplied by $(\rho + \Delta\rho)/\rho$: the ejecta take the mass fractions of the gas they join. Quokka adds nothing to its scalars unless a yield is set.

### 4.5 Where it sits in the step

The supernovae are deposited after the closing gravity kick, at the end of the step, before the state is projected onto the admissible set; a star whose `death_time` is before $t + \Delta t$ explodes then. The deposit does not limit the time step, which [`timestep`](reference/simulation.qmd#timestep) takes from the hot gas at the next step. [`radial_momentum`](reference/particles.qmd#radial_momentum) measures the remnant's momentum, $p_r = \int\rho\,\mathbf v\cdot\hat{\mathbf r}\,dV$ about the star.

## 5. Limitations

- CPU only: the kick and the drift go through the particle `launch!`, but the deposit runs serially, in particle order, which is what makes it the same to the bit on any number of threads; it is $O(N_p)$, negligible beside a solve at the particle counts of this phase. The supernova deposit is serial too, a few hundred cells per explosion, into a buffer of the grid's size that is allocated only on a step with a supernova.
- Supernova feedback is three-dimensional, needs the gas, is in CGS units, and does not run with the Boris correction, whose momentum sources kick $(\rho + \rho_A)\mathbf u$. There is no star formation: stars are placed with [`add_particles!`](reference/particles.qmd#add_particles-bang), with their death times. The ejecta mass and energy are the same for every star, and no metals are tracked.
- No sinks yet, and no particle identities: a particle is known by its position in the list, which removal keeps in order.
- One level: the force is softened at the scale of the grid, and orbits closer than about 8 cells are a few per cent off.

## References

- Hockney, R. W. & Eastwood, J. W. 1988, Computer Simulation Using Particles (Bristol: Hilger).
- He, C.-C., Wibking, B. D., Vijayan, A., Krumholz, M. R., & Li, P. S. 2026, arXiv:2509.18261.
- Kim, C.-G. & Ostriker, E. C. 2015, ApJ, 802, 99.
- Kim, C.-G. & Ostriker, E. C. 2017, ApJ, 846, 133.
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
- Quokka, `src/particles/` (`particle_deposition.hpp`, namespace `SNFeedbackUtils`, and `PhysicsParticles.hpp`) and `src/simulation.hpp` (`kickParticlesAllLevels`, `calculateGpotAllLevels`); AMReX, `Src/Particle/AMReX_ParticleInterpolators.H`.
