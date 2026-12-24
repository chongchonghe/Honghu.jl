---
paths:
  - "src/particles.jl"
  - "src/particle_mesh.jl"
  - "src/sinks.jl"
  - "src/supernova.jl"
  - "src/gravity.jl"
  - "src/problems/particles.jl"
  - "test/test_particles.jl"
  - "test/test_sinks.jl"
  - "docs/particles.md"
  - "docs/tests-particles.md"
---

# Particles and sinks

`Simulation(particles = (Gravitating(),))`. `docs/particles.md` is the Physics page and `docs/tests-particles.md` its tests.

- **The user picks a type, the type picks its components.** A type is a struct with `particle_components(::Type)` and `particle_physics(instance)`, named for what the particle is (`Gravitating`, not `CIC`; scheme names stay on internals), its docstring giving the Quokka name. The type list is open, the vocabulary (`PARTICLE_COMPONENTS`) closed.
- **No index tables:** a type's storage is a `NamedTuple` of vectors keyed by component names; a new behaviour is a subtype of `AbstractParticlePhysics` with its hooks. Code over all types goes through `_foreach` / `_foldtypes`, so it unrolls; a closure there must not assign a captured variable (performance rule 1), which is why the reductions return values.
- **Interpolation is the transpose of deposition, at the boundaries too.** Change one and change the other, or momentum conservation and the absence of self-force go (`test_particles.jl` checks both). Quokka differs here on purpose.
- **The cache sees the total density** (gas plus particles), so a drift, a removal or a mass change triggers a solve with no flag. Without particles `_particle_density` returns `false`, so gas-only runs keep their bits.
- **`hydro = false` freezes the gas, it does not remove it:** the gas stays in the Poisson source and is not kicked.
- **On the host the deposit is serial,** for the same bits on any thread count; thread it (per-chunk buffers summed in order) only when particle counts make it matter. On a device (`on_backend`) it is a kernel over the particles adding atomically (`_scatter_add!` with `_scatter_adder(be)`, Atomix through KernelAbstractions), so its bits depend on the order the device runs it. That is why `update_potential!` calls `_deposit_if_moved!`: it redeposits only when a particle's `x, y, z, mass` differ from `ParticleMesh.deposited`, and the cache then keeps one solve per step. Do not drop the check on the device.
- **On a device the particle vectors live there,** and every pass (drift, kicks, boundaries, time step, deposit) is a kernel through the particle `launch!` / `launch_reduce` over `1:np`. Particles leaving through an outflow face are removed on the device (`_device_particle_bcs!`: a flag kernel, `findall`, a gather); `add_particles!` and `remove_particles!` go through `_edit_on_host!`, a copy of the particles to the host and back. A physics module runs on a device only if `_runs_on_device(module)` says so; `on_backend` refuses the others by `_device_name` (sinks and supernova feedback today).
- **A particle on a face is inside,** and the boundaries run once per step, after the drift.
- **Sinks (`sinks.jl`) transliterate Quokka's `particle_accretion.hpp` and the sink half of `particle_creation.hpp`;** its header lists where Honghu departs on purpose (zone cut at non-periodic faces, zone membership by count, a new sink's zone excluding later flags in the same step, serial passes, place in the step). Keep the Jeans clamp testing the *raw* request before the quarter cap, as Quokka does, and the two-pass request-then-limit: `scale` holds a cell's summed request, and a sink takes its own request from a cell that grants it, otherwise its part of that sum times the mass the cell gives up, so gas plus sinks conserve mass to round-off with overlapping zones. Never form the ratio limited/requested: it overflows for a subnormal request.
- **`sink_step!` runs after the drift, before the reverse user sources and the closing kick,** after `enforce_state!` (the last stage is unfloored, and the sinks take `sqrt(P/rho)` everywhere), so that the kick sees the accreted density and the step keeps one Poisson solve; moved after the kick, the cache would solve twice per step. `_step_quokka_order!` keeps Quokka's place.
- **The sink buffers (`sim.sw`) are zero between steps** and only the zones are cleared, so no pass but the formation scan touches the whole grid; `test_sinks.jl` checks it. A new sink pass must not leave the `count` sign flipped.
- **Measure a sink's mass change through `mdot`, not by differencing `mass`:** a step adds as little as 1e-16 of a massive sink, and a floating-point sum of the gas rounds at 1e-14 to 1e-13 relative on a box with a dense peak, by an amount that depends on the order of the additions, which bounds checking changes (the sink tests sum in BigFloat).
