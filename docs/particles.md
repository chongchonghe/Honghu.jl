# Particles

The particle module adds point masses that gravitate with the gas: their mass enters the Poisson equation of [self-gravity](gravity.md), and they move in the potential of the gas and of each other. The method is Quokka's for its CIC particles (Wibking & Krumholz 2022): cloud-in-cell (CIC) deposit and interpolation, and kick-drift-kick inside the two gravity half-kicks. Particle-particle gravity is through the mesh only (particle-mesh). A user picks a particle type, such as `Gravitating()` (Quokka's CIC particles), and the type defines its own components and physics; later phases (sinks, star formation, feedback) add types in the same way. The functions and types are documented on the reference page [Particles](reference/particles.qmd). Its test problems and what the unit tests check are on [Test problems and verification](verification.md#particles).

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

The mesh force between two particles is not Newton's at short range. With the 7-point Laplacian and central differences it is a few per cent too strong at 4 to 8 cells and approaches $Gm/d^2$ as $(\Delta x/d)^2$ ([test problems](verification.md#the-mesh-force-and-a-circular-binary)), which sets the accuracy of an orbit at a given resolution.

### 2.2 Kick-drift-kick

A step of the simulation is

$$K_{\Delta t/2}\;S^{\rm user}_{\Delta t/2}\;\big(A_{\Delta t}\,D_{\Delta t}\big)\;S^{\rm user}_{\Delta t/2}\;K_{\Delta t/2},$$

the palindrome of the self-gravity module with the drift $D$, $\mathbf x_p \leftarrow \mathbf x_p + \Delta t\,\mathbf v_p$, added to the advance $A$ of hydrodynamics and radiation, with which it commutes. Each kick $K$ solves for the potential of the gas and the particles together and kicks both. For the particles alone this is the leapfrog

$$\mathbf v^{n+1/2} = \mathbf v^n + \tfrac{\Delta t}{2}\mathbf g^n, \qquad \mathbf x^{n+1} = \mathbf x^n + \Delta t\,\mathbf v^{n+1/2}, \qquad \mathbf v^{n+1} = \mathbf v^{n+1/2} + \tfrac{\Delta t}{2}\mathbf g^{n+1},$$

second order and, at a fixed step, symplectic. It is Quokka's order: kick, advance, drift, solve, kick. The solver keeps the total density, gas plus deposited particles, that its potential was solved for, and solves again only when the current one differs bit for bit; a drift, an added or removed particle and a change of mass are found that way. The opening kick of a step still costs no solve, and a massless particle changes nothing, so a test particle in a static gas costs one solve for the whole run.

With gravitating particles each solve starts from zero (`SelfGravity(warm_start = :auto)`, the default). A solve started from the previous potential stops at the tolerance still holding part of that potential, so the force lags the particles by an error of the same sign step after step, and an orbit drifts. On the binary of [the test problems](verification.md#the-mesh-force-and-a-circular-binary) over three orbits, at the default `reltol = 1e-5`:

| 3D binary, three orbits | warm: $\Delta E/E$ | V-cycles per solve | cold: $\Delta E/E$ | V-cycles per solve |
|:---|---:|---:|---:|---:|
| 8 cells apart | $+1.04\times10^{-2}$ | 7.7 | $+6.7\times10^{-4}$ | 8.1 |
| 16 cells apart | $+6.92\times10^{-2}$ | 7.4 | $-5.9\times10^{-4}$ | 8.2 |

A warm start saves almost nothing here, because particles move into new cells every step, and it needs `reltol = 1e-8` (12 cycles) to match the cold start. Gas-only runs keep the warm start, which suits a density that changes slowly ([Self-gravity: test problems](verification.md#cost-of-a-solve)); `warm_start = true` or `false` forces either.

### 2.3 Boundaries and the time step

Particles follow the hydrodynamic boundaries. Across a periodic face the position wraps; across a reflecting one it is mirrored and the normal velocity changes sign; across an outflow face the particle is removed, and the simulation's diagnostics count it, with its mass and momentum. A particle on a face is inside. Along an inactive direction the position does not change and the velocity component, which nothing moves, is kept.

The step is limited as in Quokka, by $\Delta t \le C_p\,\Delta x_{\min}/\max_p\lvert\mathbf v_p\rvert$ with $C_p = 0.5$ (`cfl_particles`), the speed taken over the active components and the limit used only when $\max_p\lvert\mathbf v_p\rvert > 10^{-5}\Delta x_{\min}/\Delta t_{\rm other}$. If nothing else limits the step and every particle is at rest, `timestep` asks for an explicit step.

### 2.4 Frozen gas and pure N-body

With `hydro = false` the gas does not evolve and is not kicked, but it still gravitates, as in Quokka, where the gas density enters the Poisson equation whether hydrodynamics is on or not. A static background, such as the uniform sphere of [the oscillation test](verification.md#oscillation-through-a-uniform-body), is set this way. A pure N-body run is `hydro = false` with zero gas density: the gas floors act only with `hydro = true`, so nothing raises the density, and the source is the particles' alone.

## 3. Particle types, components and physics modules

A user picks particle types; each type defines in the source what its particles store and what acts on them. [How to set up a simulation](howto-setup.md#particles) shows how to add particles to a run.

- **A type** is a struct, a subtype of [`AbstractParticleType`](reference/particles.qmd#AbstractParticleType), whose fields are a `name` and the type's physical parameters. The name keys `sim.particles`, `add_particles!`, the output and the checkpoint; it is the type's name in lower case by default, and two populations of one type get two names, `(Gravitating(), Gravitating(name = :dark))`.
- **Components** come from one fixed vocabulary, [`PARTICLE_COMPONENTS`](reference/particles.qmd#PARTICLE_COMPONENTS), with a kind and a meaning for each name: one real number, one integer, or one real number per radiation group. A type lists its own with [`particle_components`](reference/particles.qmd#particle_components); the positions `:x`, `:y`, `:z` belong to every type.
- **Storage** is a `NamedTuple` of vectors keyed by the component names, so `ps.mass[i]` is resolved when the code compiles. There is no table of component indices to keep by hand, which is the difference from Quokka's per-type `AMREX_ENUM` indices.
- **Physics** is composed of internal modules ([`particle_physics`](reference/particles.qmd#particle_physics)), each declaring the components it needs ([`required_components`](reference/particles.qmd#required_components)); a type whose components lack them is refused when the simulation is built. A module acts through hooks (deposit mass, kick, drift), each with a no-op default, so gravity, written once as [`CICGravity`](reference/particles.qmd#CICGravity), serves every type that gravitates, and a new module changes no existing one.
- **A simulation holds a tuple of particle sets**, `sim.particles`, so the code over all of them is unrolled and dispatched statically. Particles are added with [`add_particles!`](reference/particles.qmd#add_particles-bang) and removed with [`remove_particles!`](reference/particles.qmd#remove_particles-bang), which keeps their order.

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

with any new component (here `:acc_rate`, `:Lx`, `:Ly`, `:Lz`) added to the vocabulary. The list of types is open: a user can define one the same way outside the package, from the components of the vocabulary. Types are named for what the particle is, not for the scheme; each type's docstring gives its Quokka name:

| Honghu type | Quokka | |
|:---|:---|:---|
| `Gravitating` | `CIC` | this version |
| `Radiating` | `Rad` | planned: luminosity per group, birth and death times, no mass |
| `GravitatingRadiating` | `CICRad` | planned: `Gravitating` and `Radiating` together |
| `Sink` | `Sink` | planned: accretion |
| `Star` | `Star` | planned: a star with a stellar-evolution model |
| `StellarPopulation` | `StochasticStellarPop` | planned: a sampled stellar population |

Quokka's `Test` type, every feature at once, has no counterpart. The planned names are proposals until their phase.

## 4. Limitations

- **CPU only.** The kick and the drift go through the particle `launch!`, but the deposit runs serially, in particle order, which is what makes it the same to the bit on any number of threads; it is $O(N_p)$, negligible beside a solve at the particle counts of this phase.
- **No sinks, star formation or feedback** yet, and no particle identities: a particle is known by its position in the list, which removal keeps in order.
- **One level.** The force is softened at the scale of the grid, and orbits closer than about 8 cells are a few per cent off.

## References

- Hockney, R. W. & Eastwood, J. W. 1988, Computer Simulation Using Particles (Bristol: Hilger).
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
- Quokka, `src/particles/` (`particle_deposition.hpp`, `PhysicsParticles.hpp`) and `src/simulation.hpp` (`kickParticlesAllLevels`, `calculateGpotAllLevels`); AMReX, `Src/Particle/AMReX_ParticleInterpolators.H`.
