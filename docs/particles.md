# Particles

The particle module adds point masses that gravitate with the gas: their mass enters the Poisson equation of [self-gravity](gravity.md), and they move in the potential of the gas and of each other. The method is Quokka's for its CIC particles (Wibking & Krumholz 2022): cloud-in-cell (CIC) deposit and interpolation, and kick-drift-kick inside the two gravity half-kicks. Particle-particle gravity is through the mesh only (particle-mesh). A user picks a particle type, such as `Gravitating()` (Quokka's CIC particles), and the type defines its own components and physics; later phases (sinks, star formation, feedback) add types in the same way. The functions and types are documented on the reference page [Particles](reference/particles.qmd).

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

The mesh force between two particles is not Newton's at short range. With the 7-point Laplacian and central differences it is a few per cent too strong at 4 to 8 cells and approaches $Gm/d^2$ as $(\Delta x/d)^2$ (§4.1), which sets the accuracy of an orbit at a given resolution.

### 2.2 Kick-drift-kick

A step of the simulation is

$$K_{\Delta t/2}\;S^{\rm user}_{\Delta t/2}\;\big(A_{\Delta t}\,D_{\Delta t}\big)\;S^{\rm user}_{\Delta t/2}\;K_{\Delta t/2},$$

the palindrome of the self-gravity module with the drift $D$, $\mathbf x_p \leftarrow \mathbf x_p + \Delta t\,\mathbf v_p$, added to the advance $A$ of hydrodynamics and radiation, with which it commutes. Each kick $K$ solves for the potential of the gas and the particles together and kicks both. For the particles alone this is the leapfrog

$$\mathbf v^{n+1/2} = \mathbf v^n + \tfrac{\Delta t}{2}\mathbf g^n, \qquad \mathbf x^{n+1} = \mathbf x^n + \Delta t\,\mathbf v^{n+1/2}, \qquad \mathbf v^{n+1} = \mathbf v^{n+1/2} + \tfrac{\Delta t}{2}\mathbf g^{n+1},$$

second order and, at a fixed step, symplectic. It is Quokka's order: kick, advance, drift, solve, kick. The solver keeps the total density, gas plus deposited particles, that its potential was solved for, and solves again only when the current one differs bit for bit; a drift, an added or removed particle and a change of mass are found that way. The opening kick of a step still costs no solve, and a massless particle changes nothing, so a test particle in a static gas costs one solve for the whole run.

With gravitating particles each solve starts from zero (`SelfGravity(warm_start = :auto)`, the default). A solve started from the previous potential stops at the tolerance still holding part of that potential, so the force lags the particles by an error of the same sign step after step, and an orbit drifts. On the binary of §4.1 over three orbits, at the default `reltol = 1e-5`:

| 3D binary, three orbits | warm: $\Delta E/E$ | V-cycles per solve | cold: $\Delta E/E$ | V-cycles per solve |
|:---|---:|---:|---:|---:|
| 8 cells apart | $+1.04\times10^{-2}$ | 7.7 | $+6.7\times10^{-4}$ | 8.1 |
| 16 cells apart | $+6.92\times10^{-2}$ | 7.4 | $-5.9\times10^{-4}$ | 8.2 |

A warm start saves almost nothing here, because particles move into new cells every step, and it needs `reltol = 1e-8` (12 cycles) to match the cold start. Gas-only runs keep the warm start, which suits a density that changes slowly ([Self-gravity](gravity.md), §3.4); `warm_start = true` or `false` forces either.

### 2.3 Boundaries and the time step

Particles follow the hydrodynamic boundaries. Across a periodic face the position wraps; across a reflecting one it is mirrored and the normal velocity changes sign; across an outflow face the particle is removed, and the simulation's diagnostics count it, with its mass and momentum. A particle on a face is inside. Along an inactive direction the position does not change and the velocity component, which nothing moves, is kept.

The step is limited as in Quokka, by $\Delta t \le C_p\,\Delta x_{\min}/\max_p\lvert\mathbf v_p\rvert$ with $C_p = 0.5$ (`cfl_particles`), the speed taken over the active components and the limit used only when $\max_p\lvert\mathbf v_p\rvert > 10^{-5}\Delta x_{\min}/\Delta t_{\rm other}$. If nothing else limits the step and every particle is at rest, `timestep` asks for an explicit step.

### 2.4 Frozen gas and pure N-body

With `hydro = false` the gas does not evolve and is not kicked, but it still gravitates, as in Quokka, where the gas density enters the Poisson equation whether hydrodynamics is on or not. A static background, such as the uniform sphere of §4.2, is set this way. A pure N-body run is `hydro = false` with zero gas density: the gas floors act only with `hydro = true`, so nothing raises the density, and the source is the particles' alone.

## 3. Particle types, components and physics modules

A user picks particle types; each type defines in the source what its particles store and what acts on them:

```julia
sim = Simulation(n = 64, gravity = SelfGravity(G = 1.0), particles = (Gravitating(),))
add_particles!(sim, :gravitating; x = [0.4, 0.6], y = 0.5, z = 0.5, mass = 1.0, vy = [-0.1, 0.1])
sim.particles.gravitating.mass[2]
```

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

Particles are written by [`write_particles`](reference/output.qmd#write_particles), one text table per set, next to each VTK snapshot of `run!`, and checkpoints (format 4) hold every set with its name, its type and its components; a checkpoint written before particles existed loads only into a simulation without particles.

## 4. Test problems

The figures and the numbers in the tables, those of §2.2 included, are made by `julia --project=. -t 8 docs/make_figures.jl particles`, about a minute on 8 threads.

### 4.1 The mesh force and a circular binary

The force between two particles against Newton's, and two equal masses on a circular orbit, as Quokka's `BinaryOrbitCICGravityOnly`.

| Setup | |
|:---|:---|
| Physics | `Gravitating` particles, frozen gas of zero density (`hydro = false`), $G = 1$ |
| Domain | $[-1, 1]^3$ or $[-1, 1]^2$, $32^3$ or $32^2$ cells; isolated boundaries |
| Initial condition | force: a unit mass and a massless particle, $d$ apart along an axis or a face diagonal; binary: two unit masses at $x = \pm d/2$ moving along $\pm y$ on a circular orbit, the pair centred on a cell corner |
| Evolution | binary: 10 orbits, $C_p = 0.5$ (25 to 100 steps per orbit); Poisson solve started from zero (the default with particles), `reltol = 1e-5` |
| Reference | $Gm/d^2$; in 3D the period $2\pi\sqrt{d^3/2Gm}$; in 2D (two lines of mass $m/L_z$ per length) $v^2 = Gm/L_z$ and the period $\pi d/v$; energy $\sum\tfrac12 mv^2 - Gm^2/r$ (3D) or $\sum\tfrac12 mv^2 + 2G(m/L_z)m\ln r$ (2D) and angular momentum constant |
| Run | [`binary_orbit`](reference/problems.qmd#binary_orbit)`(n = 32, dims = 3, separation = 8, orbits = 10)` |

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

### 4.2 Oscillation through a uniform body

A massless particle oscillates through a uniform body held static (frozen gas): inside, $\mathbf g = -\omega^2\mathbf r$, so the motion is harmonic.

| Setup | |
|:---|:---|
| Physics | one massless `Gravitating` particle, frozen gas (`hydro = false`), $G = 1$ |
| Domain | $[-1, 1]^D$, $n^D$ cells; isolated boundaries |
| Initial condition | $\rho = 1$ in a sphere (3D), cylinder (2D) or slab (1D) of radius $1/2$ about the centre, a cell belonging to it if its centre does, $\rho = 0$ outside; the particle at the centre, moving along $x$ at $\omega A$, $A = 1/4$ |
| Evolution | three periods in fixed steps of $P/200$; `reltol = 1e-12` |
| Reference | $\omega^2 = \tfrac43\pi G\rho$, $2\pi G\rho$, $4\pi G\rho$ in 3D, 2D, 1D, and $P = 2\pi/\omega$ |
| Run | [`oscillation_in_sphere`](reference/problems.qmd#oscillation_in_sphere)`(n = 32, dims = 3)` |

![Left: the trajectory against $A\sin(2\pi t/P)$. Right: the error of the measured period against resolution, with the leapfrog's own error.](figures/particles_oscillation.png)

| period error | $n = 16$ | 32 | 64 | 128 |
|:---|---:|---:|---:|---:|
| 1D slab | | $-4.11\times10^{-5}$ | $-4.11\times10^{-5}$ | $-4.11\times10^{-5}$ |
| 2D cylinder | | $-3.84\times10^{-4}$ | $4.49\times10^{-5}$ | $6.01\times10^{-5}$ |
| 3D sphere | $4.45\times10^{-3}$ | $5.72\times10^{-4}$ | $4.31\times10^{-4}$ | |

In 1D the error is the leapfrog's alone, $-(\omega\Delta t)^2/24 = -4.11\times10^{-5}$, at every resolution: inside a uniform slab of whole cells the discrete potential is exactly quadratic, its central difference exactly linear, and CIC interpolates a linear field exactly. The test holds the trajectory to the leapfrog's own solution $x_n = x_1\sin n\theta/\sin\theta$, $\cos\theta = 1 - (\omega\Delta t)^2/2$, within $10^{-9}$, the solver's residual. In 2D and 3D the body is a staircase of cells, whose field inside is linear only approximately; the error falls to a few $10^{-4}$ and then decreases slowly. The amplitude does not decay.

## 5. Verification

The unit tests check properties rather than tuned numbers:

- the deposit holds the particles' mass to $10^{-14}$, in 1D, 2D and 3D, on every kind of boundary, for particles on faces and corners;
- interpolation is the transpose of deposition: $\sum_p m_p\,\mathbf g(\mathbf x_p) = \sum_{\rm cells}\rho_p\,\mathbf g\,\Delta V$ for a random field $\mathbf g$;
- on a periodic box a lone particle stays at rest to $10^{-12}$, and gas and particles together conserve momentum to $10^{-11}$ of the mass over 20 steps, one solve per step;
- zero gas density with `hydro = false` stays zero, and the Poisson source then integrates to $4\pi G\sum m_p$;
- frozen gas is not kicked, and a gas run with an empty particle set is the gas run to the bit;
- every built-in type stores what its physics needs, a user-defined type works like a built-in one, and types that break the vocabulary or their modules' needs are refused;
- each boundary: a wrapped, a mirrored and a removed particle, with the loss counted;
- the time step, the oscillation and the binary of §4;
- `warm_start = :auto` resolves to a cold start with gravitating particles and a warm one without, and explicit choices are kept;
- a restart from a checkpoint repeats the run to the bit (with the cold start), and checkpoints with other particle sets, another type under the same name, or no particles, are refused;
- allocation per particle in every new kernel, and the same bits from threaded and serial particle launches.

## 6. Limitations

- **CPU only.** The kick and the drift go through the particle `launch!`, but the deposit runs serially, in particle order, which is what makes it the same to the bit on any number of threads; it is $O(N_p)$, negligible beside a solve at the particle counts of this phase.
- **No sinks, star formation or feedback** yet, and no particle identities: a particle is known by its position in the list, which removal keeps in order.
- **One level.** The force is softened at the scale of the grid, and orbits closer than about 8 cells are a few per cent off.

## References

- Hockney, R. W. & Eastwood, J. W. 1988, Computer Simulation Using Particles (Bristol: Hilger).
- Wibking, B. D. & Krumholz, M. R. 2022, MNRAS, 512, 1430.
- Quokka, `src/particles/` (`particle_deposition.hpp`, `PhysicsParticles.hpp`) and `src/simulation.hpp` (`kickParticlesAllLevels`, `calculateGpotAllLevels`); AMReX, `Src/Particle/AMReX_ParticleInterpolators.H`.
