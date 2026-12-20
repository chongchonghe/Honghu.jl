# Particles

The particle module adds point masses that gravitate with the gas: their mass enters the Poisson equation of [self-gravity](gravity.md), and they move in the potential of the gas and of each other. The method is Quokka's for its CIC particles (Wibking & Krumholz 2022): cloud-in-cell (CIC) deposit and interpolation, and kick-drift-kick inside the two gravity half-kicks. Particle-particle gravity is through the mesh only (particle-mesh). A user picks a particle type, such as `Gravitating()` (Quokka's CIC particles) or `Sink()` (Quokka's sink particles, which also accrete gas and form from it), and the type defines its own components and physics; later phases (star formation, feedback) add types in the same way. The functions and types are documented on the reference page [Particles](reference/particles.qmd). Its test problems and what the unit tests check are on [Particle test problems](tests-particles.md).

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
- **The passes over sinks are serial**, in particle order, so the result is the same to the bit on any number of threads, with no atomic additions and none of Quokka's stripping of low-order bits (`roundoffMultiFab`). Only the scan for formation, a pass over every cell, is threaded, and its flags are gathered in cell order.
- **The place in the step**, §3.3.
- **Gas at zero pressure** (possible only with `Floors(pressure = 0)`) gives a defined rate, where Quokka's gives NaN. With a field, $\beta = 0$ makes $c_\infty^2(1 + 2/\beta)$ the product $0\cdot\infty$; Honghu takes its limit, the Alfvén speed $c_f^2 = 2\sum E_B/\sum\rho$. Without a field and at rest about the sink, $v_\infty^2 + c_f^2 = 0$ and the Bondi radius and the rate are infinite; the sink then asks each cell of its zone for all of its mass, $f = -1$, and the quarter cap of step 2 leaves it a quarter. The Jeans density has the same product, $c_s^2 \cdot 0.74/\beta$ with $c_s = 0$ and $\beta = 0$; Honghu writes it as $0.74 E_B/\rho$, equal wherever $P > 0$, so cold magnetized gas has the magnetic Jeans density, where Quokka's NaN would turn off the Jeans limit and formation without an error. A step of zero length accretes nothing and sets `mdot` to 0; formation, which depends on the state and not on the step, still runs.

## 4. Particle types, components and physics modules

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

| Honghu type            | Quokka                 |                                                               |
|:-----------------------|:-----------------------|:--------------------------------------------------------------|
| `Gravitating`          | `CIC`                  | this version                                                  |
| `Sink`                 | `Sink`                 | this version: accretion and formation (§3)                    |
| `Radiating`            | `Rad`                  | planned: luminosity per group, birth and death times, no mass |
| `GravitatingRadiating` | `CICRad`               | planned: `Gravitating` and `Radiating` together               |
| `Star`                 | `Star`                 | planned: a star with a stellar-evolution model                |
| `StellarPopulation`    | `StochasticStellarPop` | planned: a sampled stellar population                         |

Quokka's `Test` type, every feature at once, has no counterpart. The planned names are proposals until their phase.

## 5. Limitations

- CPU only: the kick and the drift go through the particle `launch!`, but the deposit runs serially, in particle order, which is what makes it the same to the bit on any number of threads; it is $O(N_p)$, negligible beside a solve at the particle counts of this phase.
- No star formation or feedback yet, and no particle identities: a particle is known by its position in the list, which removal keeps in order and formation extends at the end.
- Sinks are 3D only, as Quokka's, and do not merge once formed; their accretion is serial over sinks, $O(N_{\rm sink}(2r_{\rm acc}+1)^3)$ per step.
- One level: the force is softened at the scale of the grid, and orbits closer than about 8 cells are a few per cent off.

## References

- Hockney, R. W. & Eastwood, J. W. 1988, Computer Simulation Using Particles (Bristol: Hilger).
- Krumholz, M. R., McKee, C. F. & Klein, R. I. 2004, ApJ, 611, 399.
- Mouschovias, T. Ch. & Spitzer, L., Jr. 1976, ApJ, 210, 326.
- Myers, A. T., McKee, C. F., Cunningham, A. J., Klein, R. I. & Krumholz, M. R. 2013, ApJ, 766, 97.
- Truelove, J. K., Klein, R. I., McKee, C. F., Holliman, J. H., II, Howell, L. H. & Greenough, J. A. 1997, ApJ, 489, L179.
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
- Quokka, `src/particles/` (`particle_deposition.hpp`, `PhysicsParticles.hpp`, `particle_accretion.hpp`, `particle_creation.hpp`, `particle_utils.hpp`) and `src/simulation.hpp` (`kickParticlesAllLevels`, `calculateGpotAllLevels`, `particleMeshInteraction`); AMReX, `Src/Particle/AMReX_ParticleInterpolators.H`.
