# Physics modules: what is not obvious from the code

Loaded by Claude Code when work touches `src/`. The repository-wide rules (invariants, performance, style, testing) are in the root `CLAUDE.md`. The first section gives the traps of running a module on a device; each after it gives one module's rules, traps, refusals and must-pass tests; the docs pages and docstrings it points to hold the derivations and measurements.

## On a device

A module runs on a device once `on_backend` moves its state and `_check_device` (`simulation.jl`) stops refusing it. The root `CLAUDE.md` sets the policy (agreement within a tolerance, every vendor a target); these are the traps the ports met:

- **A struct's device form is built by hand, so a new field can be dropped.** An `Adapt.adapt_structure` in `ext/` or a `_..._to` conversion that rebuilds a struct must carry every field; in the flattening port the rule of `FaceStates` dropped the flattening coefficients, and every device kernel read unflattened states. A new field of such a struct updates its rule, with a test that fails without it. A struct with a host-only field (a `String`) has a kernel form, as "A table goes to a device" under Radiative cooling describes.
- **KA's CPU backend runs on host `Array`s,** so it misses a host array left inside a device struct, a device array read one element at a time, and a kernel that compiles only for the CPU. The `JLArray` testset of `test/test_portable.jl` catches the first two; only a real GPU run (`test/amdgpu/`) catches the third.
- **Step-size control uses correctly rounded operations** (`sqrt`, `/`, `inv`), not `^`: `^` compiles differently per backend, and a one-bit difference fed into an accept test moved a result by `1e-2`.
- **A fused device path reuses the formula of the unfused one,** through a function both call, and a test shows the fused path is the one taken; two copies of the arithmetic drift apart (the Boris stage update, the flattening of face states).
- **Measured on an MI250X:** a kernel with a runtime direction `d` costs 2.9 times its `Val(D)` methods; a kernel over a plane (a ghost layer, a face) needs a workgroup shaped for the plane, and a 1D range a 1D workgroup, or most of the device idles; a pass over planes run on the host launches on `CPUSerial`, since `CPUThreads` launches allocate and break the 8-byte bound at 16 threads; `launch_reduce` on a `KABackend` fills a buffer of one value per cell (512 MiB at 256^3), and every scalar it returns makes the host wait for the device.

## The implicit source term

`radiation_source_step!` (grey, `NG == 1`) solves, per cell, a 2×2 Newton system in `(Eint, Rex)`, `Rex` the energy transferred from gas to radiation; using `Rex` rather than `Erad` keeps it conditioned from optically thin to equilibrium (header of `source_terms.jl`). What to keep when changing it:

- The **outer loop** exists only for the lagged `v·F` work term; with `beta_order = 0` or hydro disabled it runs once.
- The **optically-thin shortcut** (`tau = dt rho kappa_P chat` negligible) is needed: there the residual cannot be balanced, and without it the iteration burns all its steps in transparent cells.
- The Jacobian holds `kappa_P/kappa_E` fixed, while the residual re-evaluates the opacity at each iterate, as in Quokka; this changes the convergence rate only.
- `J11 = -big`, not `-Inf`, when `tau <= 0`: `Inf` in the 2×2 solve gives `NaN`.
- Floors move energy between `Eint` and `Erad`, so the total is conserved.

Any change here must keep two tests passing: `matter_coupling` at `kappa = 1e9` (a step 1e8 coupling times long) and `radhydro_shock`, the Lowrie & Edwards Mach 3 radiative shock, the sensitive one: its Zel'dovich spike appears only if the velocity-dependent coupling, the implicit solve and the shock capturing are all right together.

### The multigroup coupling solvers

`NG >= 2` packs each cell into a `CouplingState` and hands it to an `AbstractCoupling` (`coupling.jl`, `coupling_solvers.jl`, `coupling_ode.jl`, whose headers and docstrings hold the reasoning; `docs/radiation.md` the method). These solvers carry `dkappa/dT`, so their Jacobians are exact.

- **`coupling_coefficients` is the single source of truth**: the per-group emission rate `rho kappa_P B` and absorption coefficient `rho kappa_E` (with `coupling_coefficients_dT`). `coupling_rhs` / `coupling_jacobian` (for `AdaptiveCoupling`) and `group_energies` / `energy_balance` (for the one-step solvers) are built from it. It is that pair, not a rate, because eliminating the group block needs the form `emission - absorption * E_g`.
- **`BracketedCoupling` is the default**: `E_gas` is its only unknown, the group block is solved in closed form, and `energy_balance` goes to BracketingNonlinearSolve's `Brent` (`root_finder`; `ModAB()`, `Bisection()` plug in). Zero bytes per cell. It marches the bracket outward from the old gas energy (several roots are possible), converts the tolerance by `dG/dE_gas` (the library stops on bracket width, the promise is on `G`), and counts `iterations` itself; each has a test.
- **Why it is the default:** the unreduced `1 + NG` Newton's *direction* goes wrong with a steeply temperature-dependent opacity; over 240 cells `BracketedCoupling` fails none and `QuokkaCoupling` 75. Its convergence test on `G` is also unconditional.
- **`QuokkaCoupling` is a separate formulation** (unknown `R_g`, a different discretisation), hand-derived, kept as an independent cross-check of `BracketedCoupling` and to reproduce Quokka's runs; it is not the default, because it is less robust. It alone takes a `linsolve`.
- **The opacity law travels on the state**, so `coupling_rhs` sees `kappa(T)` at the temperature it is called with; otherwise the Jacobian's `dkappa/dT` term would be the derivative of something the residual cannot see. `dkappa_dT` / `group_opacity_dT` default to zero, which costs iterations (25–40% in the intermediate regime, `coupling.jl`), not correctness.
- The optically-thin shortcut, the equilibrium-overshoot guard and `apply_energy_floors` are **not** ODE terms and stay outside `coupling_rhs` (header of `coupling.jl`).
- Every distinct `CouplingState{NG,M,T,O}` recompiles OrdinaryDiffEq's integrator stack (~2–3 s), which is why the tests define their opacity helpers once at file scope.
- **Groups exchange energy only through the gas.** `ArrowheadSolve` (the default `linsolve`) and `group_energies` both assume it; `test/test_radiation_multigroup.jl` checks `ArrowheadSolve` against `DenseSolve`, because a failure would be quiet (`newton.jl`). A term coupling groups directly (Compton, line overlap) needs `DenseSolve`, and `BracketedCoupling` would have to go rather than be adjusted.

### Dust-gas thermal coupling

`RadiationPhysics(; dust = BateKetoDust(coefficient = …))` couples the radiation to dust at `T_d` and the dust to the gas by collisions; the opacity is the dust's and the gas has none. `docs/radiation.md` states the method and `test/test_dust.jl` pins it.

- **The unknown is `T_d`.** Given `T_d`, the group energies and the gas energy follow, so `dust_energy_balance` is one equation, and total energy is conserved to round-off at every iterate. `K = 0` is an ordinary case, with no decoupled regime or threshold.
- **Convergence is tested on the state** (the spread of `E_gas` across the final bracket), not on the residual, whose collision term amplifies round-off by `dt K sqrt(T)`.
- **`BracketedCoupling` only;** `RadiationPhysics` refuses any other solver with dust. A grey run with dust goes through `multigroup_source_step!`; the grey driver is `NoDust` only.
- **The flux update uses `res.Tdust`** for the flux-mean opacity and `B` in the `v/c` terms, as Quokka does; `CouplingResult.Tdust` is `NaN` without dust.

## The variable reduced speed of light

`chat` is a field, `sim.rw.chat[g, i, j, k]`, set by the `chat_limiter` of `RadiationPhysics`. `ConstantChat()`, the default, is the standard RSLA and a measured no-op, down to the ghost fills. `StabilityBound()` is the ARSA of He, Krumholz & Wibking ([arXiv:2611.21353](https://scixplorer.org/abs/2026arXiv261121353H/abstract)), of which this code is the reference implementation (the code and example names still say IRSLA): `phi = chat/c = min(1, max(phi0, beta / (c dt Lambda)))`, `Lambda` the `stability_denominator`. `OpticalDepthFit` is the earlier fitting form, without a stability bound, kept to reproduce old results. `docs/radiation.md` §5 states the method, `test/test_rsla.jl` pins each point below, and `examples/irsla_paper.jl` makes every number of the paper's Sec. 5.

- **The bound is exact for this scheme only:** the von Neumann boundary of the grid-scale checkerboard for one PD-ARS substep with HLL transport, an energy block and a momentum block, with the optical depth as `chi / sum_d(1/dx_d)`. Change the transport flux, the integrator or the coupling and it must be derived again; the checkerboard test will notice.
- **`phi` multiplies the time derivative, not the flux divergence** (default `flux_form = false`): the sweep computes the unreduced HLL flux (`rad_fluxes!` gets `chat = nothing`) and `scale_by_phi!` scales each cell's update, so steady states are exact for any `phi(x)`. `flux_form = true` is for comparison only. `ConstantChat` keeps the old path through the `chat` array, bit for bit.
- **The signal speed is the closure's, per direction:** `sigma_d = max(0.1, sqrt(T_dd))` (`_signal_sum`), not the P1 `1/sqrt(3)`.
- **The time step comes from the global `phi0`, never from the local `phi`,** and no radiation-pressure step limit is needed (`radiation_pressure_dt` was removed). `StabilityBound(energy_step = true)` (`energy_exchange_dt`) is opt-in, buys accuracy, and is floored at the CFL step of the unreduced scheme. `phi` reads the `dt` actually taken, so report it from the last full step, not the shortened last step of `run!`.
- **One `phi` per group, set once per IMEX substep** (`_stage_chat!`, from the state at its start, used by both stages); changing it between stages breaks conservation of `e + sum_g E_g/phi_g`. `per_group(::StabilityBound)` is always true; `OpticalDepthFit(per_group = false)` keeps the old per-cell form.
- **Before the coupling solve, repair nothing the solve can absorb** (every limiter, the RSLA included): `floor_rad_energy!` floors `E` only where `e + sum_g E_g/phi_g <= 0`, and `amend_rad_state!` repairs after the solve. Clipping `|F|` or flooring `E` before it made results much worse. `Diagnostics` counts `floors_presolve` and `repairs_postsolve`.
- **The wave-speed correction is for the standard RSLA only:** `RadiationPhysics(wavespeed_correction = true)` throws with any other limiter, because the bound does not hold for the corrected scheme.

`radhydro_shock_super` (Quokka's `RadhydroShockSuper`, Mach 5) shows the method; `radhydro_pulse_dyn` exercises `energy_step`.

## Source terms

Two hooks, not interchangeable. `source` is a *radiation* energy source, consumed inside `radiation_source_step!` so a stiff emission term is implicit with the coupling. `strang_sources`, `f(sim, t, dt, order)`, is the general operator-split hook, applied at `dt/2` either side of the advance as Quokka's `addStrangSplitSources`. Nothing built in uses it (it exists so driving or a field need no edit to `step!`): the cooling is a built-in source that runs around it (`_builtin_sources!`, Radiative cooling below), and self-gravity outside it (next section).

Two properties the tests pin:

- The two half-steps are the trapezoid rule, exact for a linear `a(t)` and second order otherwise; a single full-step kick would be first order (`test_hydro.jl`).
- `apply_strang_sources!` calls `enforce_state!` after the hook, because with hydrodynamics disabled the radiation coupling reads `U` before any right-hand side would floor it.

## Closures

`RadiationPhysics` carries a `closure`. `LevermoreClosure()` is the M1 default. `EddingtonClosure()` fixes `chi = 1/3`, cannot free-stream, and exists only to reproduce P1 reference solutions (`radhydro_shock`, `radhydro_shock_super`, as Quokka overrides `ComputeEddingtonFactor`). Do not make it the default, and do not use it for anything with a directional radiation field.

## Photoionization chemistry

`Simulation(; chemistry = Photochemistry(net; solver, emission))` evolves a network in every cell after each IMEX radiation substep (`chemistry_step.jl`), the species stored as mass scalars `rho X_s` renormalised to sum to `rho`. Networks are generated by JAFF (`/Users/u1149259/softwares/quokka/jaff`, its `honghu` template, which a PR to JAFF adds): `networks/<name>/` holds the `.jet`, the `.jet.jfunc` and a `jaffgen.toml`, and `networks/regenerate.sh` writes `src/networks/<name>.jl`. Built in: `HydrogenIliev1`, `HydrogenIliev2` and `HydrogenDType` (Quokka's `DTypeFront_JAFF`), with the problems `Problems.stromgren_iliev` and `Problems.dtype_front`. `docs/photochemistry.md` is the Physics page and the `Photochemistry` docstring the requirements.

- **The network works in `N = n_gamma / phi`** (Quokka's `N_Q`): JAFF writes photo rates with `c_hat`, so the driver passes the photon density divided by `phi` and adds `phi q dt` photons. The ionization equilibrium then does not depend on `chat`; using `c` on the gas side with `n_gamma` itself gives a Stromgren volume proportional to `1/phi`.
- **Honghu's temperature must be JAFF's**, `T = E / (3/2 k_B sum_s n_s)`, every species counted, because JAFF's Jacobian is at constant `E` and includes `dT/dn_s`. Where `T` is frozen (isothermal, `Tmin`, no gas) `chem_jacobian!` converts it to constant `T`.
- **Refused** by `Simulation`: any limiter but `ConstantChat` (its bound has no photoabsorption term), `beta_order > 0` (the photon momentum is not modelled), thermal opacity in any group (the coupling's constant-mu temperature is off by up to 2 in ionized gas), and gamma other than 5/3.
- **The flux is carried by one factor per band** that multiplies the three flux components after the solve. Emission, applying the factor and the clamp at zero belong to the grid driver, not to `chem_rhs!`; put any of them in the ODE and the two integrators stop solving the same problem. The emission enters before the burn, so the step is first order.
- **Set `Erad` in the initial conditions:** the default `a_r T^4` is about `1e12` ionizing photons per cm^3 at `1e4` K. Pass `Erad = 0.0`, as `stromgren_iliev` does.
- **`deltaE0` of Test 2 is tied to the photon energy by hand** (`photon_energy - 13.6 eV`, 16.05 eV, Quokka's choice; JAFF never sees `photon_energy`), and it overheats (`docs/photochemistry.md` §1.4). The Test 2 temperature profile is checked for its shape, not against data.

## Radiative cooling

`Simulation(cooling = Cooling(ResampledCooling(table)), eos = TabulatedEOS(table))`. `docs/cooling.md` is the Physics page and `docs/tests-cooling.md` its tests. Three layers, as the chemistry has them: a law (`AbstractCoolingFunction`: `net_heating_rate`, `hydrogen_mass_fraction`), a solver (`AbstractCoolingSolver`: `integrate_cooling`, and `supports_cooling` if it is not generic), and `Cooling`, which holds both with the floor and the heating.

- **`ExactCooling` is the default for a table, not Quokka's `HeunEulerCooling`:** over 480 cells it has no failures where Quokka's pair has 28, and costs 30 times less (`docs/cooling.md` §2.5). It relies on two facts: the interpolated rate is linear in `fast_lg(e)` inside a table cell, and `e` is linear in `fast_lg(e)` inside an octave. Change the interpolation (say to `log2`) and the exact solver must be derived again; "ExactCooling is exact" in `test_cooling.jl` will notice.
- **The walk never turns back:** a scalar autonomous ODE is monotone, so a sign change of the rate at a piece boundary is a root, and the solver stops there. Do not let it reverse; that is how it would oscillate about an equilibrium.
- **`HeunEulerCooling` keeps every constant of Quokka's `rk_adaptive_integrate`** (`rtol 1e-4`, `abstol` 1% of the floor energy, `eta_max 20`, the retry limits, 2000 steps). With them the MHD test matches Quokka's final temperature to ten digits (`test/data/quokka/resampled_cooling.txt`).
- **The floor goes through `sim.eos`** (`eint_from_temperature`), not the table, so cooling runs with `IdealGas` too. It must be positive: both solvers stop the energy at it where the gas would cool to zero in a finite time.
- **The fast-log coordinate is the table's grid,** not a Quokka quirk to remove: the data were sampled at its nodes. `TabulatedEOS` inverts `T(e)` exactly in it (no bisection); `read_cooling_table` checks that `T` increases with `e` at every density node, which the inverse needs.
- **The pressure stays gamma-law;** only the temperature is the table's. `has_constant_heat_capacity(eos) == false` makes `Simulation` refuse radiation, since the coupling solvers take one `c_v` per cell.
- **A table goes to a device inside the struct that reads it** (`tables.jl`, "tables on a device"): the struct holds the isbits `FastLogGrid` and its matrices with the array type a parameter, never the `FastLogTable` (names and attributes stay on the host), and defines `_map_tables(f, x)`, rebuilding itself with `f` applied to each array, and, if it has a host-only field (a `String` source), `_kernel_form(x)`, a copy without it. The extension's `Adapt.adapt_structure` for every `AbstractEOS`, `AbstractCoolingFunction` and `Cooling` is `_map_tables(adapt, _kernel_form(x))`. `on_backend` moves it with `_tables_to` (host fields kept); `_device_ready` maps each array of the kernel form to an isbits stand-in and refuses the struct unless the result is isbits.
- **Its place in the step is Quokka's:** before the user's `strang_sources` on the way out and after them on the way back, `enforce_state!` after both. A new built-in source goes through `_builtin_source!` and `_builtin_sources!` in `simulation.jl`, in reverse order on the way back.
- **The internal energy excludes the field's** (`magnetic_energy`), as everywhere.
- **Refused:** no gas, a precision other than `Float64`, chemistry (its network carries its own heating and cooling, as Quokka refuses resampled cooling with photochemistry), a device run.

## Self-gravity

`Simulation(gravity = SelfGravity(G = ...))`. `docs/gravity.md` is the Physics page and `docs/tests-gravity.md` its tests.

- **A uniform field rides on the same kick:** `external_gravity = (gx, gy, gz)` is added to `-grad phi`, or kicked alone (`_uniform_kick_cell!`) without self-gravity; `_has_kick(sim)` decides whether `step!` calls `apply_gravity!`.
- **A stratified gas needs PLM or SSP-RK3:** with PPM, HLLC and SSP-RK2 (the default) an isothermal atmosphere grows a spurious flow that does not converge, cause unknown (`docs/tests-gravity.md`, Isothermal atmosphere). `isothermal_atmosphere` and `bonnor_ebert` default to PLM.
- **One solve per step, detected, not tracked:** `update_potential!` solves again only if the interior density differs bit for bit from `GravityWorkspace.rho_solved`. Do not add a "dirty" flag.
- **The palindrome:** gravity, cooling, user forward, advance, user reverse, cooling, gravity. Moving the kick inside the user's sources breaks second order when they do not commute.
- **Warm start** (`warm_start = :auto`) is on without particles (the user's choice) and off with gravitating particles (`docs/particles.md` §2.2); `warm_start = false` gives bit-for-bit restarts. The potential is not in the checkpoint, on purpose.
- **Tolerances are AMReX's rule with one change:** on a periodic box `abstol` is scaled by the right-hand side actually solved, `4 pi G (rho - mean rho)` (`gravity.jl`). A test that wants a tight solve sets `abstol = 0` as well as `reltol`.
- **The potential's ghost layer is real** (wrapped, AMReX's `maxorder` polynomial, or the enlarged second solve) and the kick reads it at boundary cells.
- **James's method transliterates AMReX's `OpenBCSolver`;** in 3D every `n[d]` must be a multiple of 8. The 2D and 1D variants are Honghu's.
- **Agreement with Quokka is pinned in `test/data/quokka/collapse*`** and needs Quokka's current HLLC, transliterated test-only in `test/quokka_hllc.jl`, and Quokka's order (`_step_quokka_order!`); `docs/tests-gravity.md` and `future.md` record what still differs. Honghu's Strang kicks differ from Quokka's at first order in `dt`, by the algebra of the two orderings.

## Particles

`Simulation(particles = (Gravitating(),))`. `docs/particles.md` is the Physics page, `docs/tests-particles.md` its tests, `agent-chats/20261129-particles-plan.md` the plan and `agent-chats/20261130-particles-redesign.md` the redesign to user-picked types.

- **The user picks a type, the type picks its components.** A type is a struct with `particle_components(::Type)` and `particle_physics(instance)`, named for what the particle is (`Gravitating`, not `CIC`; scheme names stay on internals), its docstring giving the Quokka name. The type list is open, the vocabulary (`PARTICLE_COMPONENTS`) closed.
- **No index tables:** a type's storage is a `NamedTuple` of vectors keyed by component names; a new behaviour is a subtype of `AbstractParticlePhysics` with its hooks. Code over all types goes through `_foreach` / `_foldtypes`, so it unrolls; a closure there must not assign a captured variable (performance rule 1), which is why the reductions return values.
- **Interpolation is the transpose of deposition, at the boundaries too.** Change one and change the other, or momentum conservation and the absence of self-force go (`test_particles.jl` checks both). Quokka differs here on purpose.
- **The cache sees the total density** (gas plus particles), so a drift, a removal or a mass change triggers a solve with no flag. Without particles `_particle_density` returns `false`, so gas-only runs keep their bits.
- **`hydro = false` freezes the gas, it does not remove it:** the gas stays in the Poisson source and is not kicked.
- **The deposit is serial,** for the same bits on any thread count; thread it (per-chunk buffers summed in order) only when particle counts make it matter.
- **A particle on a face is inside,** and the boundaries run once per step, after the drift.
- **Sinks (`sinks.jl`) transliterate Quokka's `particle_accretion.hpp` and the sink half of `particle_creation.hpp`;** its header lists where Honghu departs on purpose (zone cut at non-periodic faces, zone membership by count, a new sink's zone excluding later flags in the same step, serial passes, place in the step). Keep the Jeans clamp testing the *raw* request before the quarter cap, as Quokka does, and the two-pass request-then-limit: each sink's share is scaled by its cell's `scale`, which is what makes gas plus sinks conserve mass to round-off with overlapping zones.
- **`sink_step!` runs after the drift, before the reverse user sources and the closing kick,** after `enforce_state!` (the last stage is unfloored, and the sinks take `sqrt(P/rho)` everywhere), so that the kick sees the accreted density and the step keeps one Poisson solve; moved after the kick, the cache would solve twice per step. `_step_quokka_order!` keeps Quokka's place.
- **The sink buffers (`sim.sw`) are zero between steps** and only the zones are cleared, so no pass but the formation scan touches the whole grid; `test_sinks.jl` checks it. A new sink pass must not leave the `count` sign flipped.
- **Measure a sink's mass change through `mdot`, not by differencing `mass`:** a step adds as little as 1e-16 of a massive sink, and a floating-point sum of the gas rounds at 1e-14 to 1e-13 relative on a box with a dense peak, by an amount that depends on the order of the additions, which bounds checking changes (the sink tests sum in BigFloat).

### Supernova feedback

`MassiveStar(; scheme)` (`supernova.jl`), Quokka's SN progenitor; `docs/particles.md` §4 is the method and `docs/tests-particles.md` §4 the density scan of He et al. (2026), Sec. 4.4.

- **The constants are Quokka's `SNFeedbackUtils`:** the 4x4x4 weight table to every digit, `stencil_volume = 36 pi`, `n_H = sum(w rho) X_H / m_u` with `X_H = 1/(1 + 0.1 * 3.971)` and `m_u` (not the cooling module's `m_p`), `M_sf` scaled by `(p_term/p_canonical)^2`, the jump of `f` from 0.529 to 1 at `R_M = 1`, and the limiter (`addCompositeBufferToState`). In the EJ regime the paper's text describes a kinetic deposit; the code deposits heat, and Honghu follows the code.
- **The deposit departs from Quokka's to conserve exactly** (`docs/particles.md` §4.4, each pinned by `test_supernova.jl`): `r_hat` from the kernel's centre, not the star; `v_COM` from the unweighted gas of the 251 cells it is given to, not the weighted sums times `V_K`; each cell's energy includes the kinetic energy of its own reset, with `K_rel` (the COM-frame kinetic energy) spread as heat, so the limiter does not cut the momentum of edge cells; the ejecta capped at `m - M_remnant_min`. For a star at rest at its cell's centre in gas at rest the deposit is Quokka's.
- **Order independence is the design:** every explosion of a step reads the state from before all of them, and the buffers are summed before the limiter. Do not apply a deposit before computing the next one.
- **The deposit runs after the closing kick, before the final `enforce_state!`** (`particle_feedback!` in `_step!`; after the sinks in `_step_quokka_order!`), and floors the state first. At the end of the step the next `timestep` sees the hot remnant; before the closing kick, the reverse cooling half-step would cool it over a step sized by the cold gas. The cost is one more Poisson solve on a step with a supernova (the cache sees the ejecta). A step without a supernova is a no-op and allocates nothing; a step with one fills a sparse buffer (a `Dict` of the touched cells, about 61 kB with the flooring pass), the same on any grid (`test_performance.jl`). Never let a closure in the deposit capture a variable its loops reassign (`P`): the boxing cost 1 kB per cell.
- **Reads wrap across a direction periodic on both faces and clamp across others; writes outside a non-periodic box are dropped** and counted in `sn_mass_lost` (Quokka drops them uncounted).
- **Mass scalars scale with `rho_new/rho`** (Honghu's choice; Quokka leaves them unless a yield is set).
- **Refused:** no gas, not 3D, `T != Float64` (CGS momenta overflow `Float32`), the Boris correction (its momentum sources kick `(rho + rho_A) u`).
- **`sn_remnant` explodes its star in the setup**, because the first step, sized by the cold gas, would delay the explosion by much of the run.

## Magnetohydrodynamics

`Simulation(mhd = true)` evolves ideal MHD with constrained transport, Quokka's scheme (Kriel et al. 2026, arXiv:2609.10816): `HLLD` (default), `LLFMHD` or `HLLMHD` (benchmarking only), the Q26 EMF and LD04 averaging. `docs/mhd.md` is the Physics page, `docs/tests-mhd.md` its tests, and `agent-chats/20261120-mhd-minimal-plan.md` the plan it was built from.

- **The EMF has Quokka's sign, `eps = u x b`** (opposite to Ohm's law in the papers), so every line of `mhd_system.jl` matches `mhd_system.hpp`; the induction update is `d b/dt = curl eps`.
- **The total energy holds `|b_cc|^2/2`.** Every read of the internal energy subtracts `magnetic_energy(bfield, i, j, k)` and every write adds it back (`cons2prim!`, `enforce_floors!`, both coupling drivers, `combine_gas!`, the chemistry step, the `chat` limiters, `floor_rad_energy!`, `gas_temperature`). A new site that writes `eint + ekin` silently deletes the field's energy. Without MHD the helper returns `false`, so the hydrodynamic numbers are unchanged; pass it as the `bfield` keyword.
- **Inactive directions are one convention, not special cases:** a cell's low and high face along an inactive `d` are the same face. A 2D run equals the periodic box four cells deep to the bit, a 1D run to `1e-15` (`test_mhd.jl`). Quokka is 3D only.
- **The MHD sweep is untiled and reaches `mhd_riemann_ghosts` rows into the ghosts;** `Simulation` forces `tile = nothing` with MHD and accepts only PCM, PLM or PPM.
- **Rotational discontinuities smear with either solver,** because LD04 gives `b` HLL-level dissipation (`docs/mhd.md`). Do not write a test that expects them sharp.
- **Ghost cells of `U` need current ghost faces of `B`:** fill `B` first, then `U` through `_fill_gas_ghosts!` (`mhd_ghost_energy!`). `advance_hydro!` refills both at the end of a step, or `enforce_state!` counts repairs in stale ghost cells.
- **The floors work to round-off at low beta** (`_floored_energy`); there is no dual energy.
- **Agreement with Quokka is pinned in `test/data/quokka`** (`MHDBrioWuShockTube`, `MHDRyuJones2aShockTube`, `OrszagTang`; the header of each file has the Quokka commit and command). To round-off with PCM, and with PLM and PPM once `flattening = true` and `reconstruct_eint = true` (both off by default here so old results stay). To make a reference again, build the target in `quokka-local/build/3d-apple` with `ninja`, run the command in the header, and extract the line or slice with yt.

## The Boris correction

`Simulation(mhd = true, boris = AdaptiveBoris(c_B0))` (He 2026, arXiv:2612.00378; `docs/boris.md` is the Physics page, `docs/tests-mhd.md` the tests, `examples/boris_paper.jl` every number of the paper). The paper is the specification; a test's reference is its exact solution where one exists, and ideal MHD on the same grid otherwise (`docs/tests-mhd.md` §6). Quokka's branch `feature/adaptive-boris-correction` (`quokka-astro/quokka`, PR #2485) is a second implementation, cross-checked to $10^{-11}$ on Brio-Wu (`test/test_boris.jl`); both are public.

- **`rho_A` is frozen for the whole step:** `boris_inertia!` sets it once, ghosts included, at the start of `_step!` before the first half-kick. Only the stage update of the last sweep (`_divergence_cell!` with `rhoA`) works in the Boris variables; everything else reads physical states. `rho_A = 0` gives the ideal bits, which `GlobalBoris(Inf)` against ideal MHD pins.
- **Each side of a face keeps the inertia of its own cell;** one common face value fails. With no inertia on either side every solver returns its ideal flux.
- **The step is the paper's scalar bound** `C h / max S(gamma_base)`, not Honghu's directional sum, with the budget `S* = C h / dt` and `BORIS_SAFETY = 1` a constant, not an option (`boris.jl`). `cfl` defaults to `0.9/D` with a correction, because HLLD with SSP-RK2 grows a checkerboard above a directional sum of 1.
- **Every momentum source kicks `(rho + rho_A) u`, never `rho u`,** or a stratified atmosphere collapses (`docs/boris.md` §2). A new source that changes momentum goes through `_kick_cell!` with `rhoA` or through `apply_strang_sources!` (`_boris_source_cell!`); both keep the ideal bits where `rho_A = 0`.
- **The radiation force kicks `(rho + rho_A) u` too:** both coupling drivers take `rhoA` (`_rad_inertia(sim)`, `nothing` without a correction or with hydro off) and scale the impulse `-Delta F/(c chat)` by `rho/(rho + rho_A)`, and the work they move from the internal to the kinetic energy is E_B's, `(rho + rho_A) Delta(u^2)/2`, formed from the impulse (`_impulse_work`; `gamma_A (Ekin1 - Ekin0)` would amplify round-off by `gamma_A`). The flux update reads the velocity of the start of the solve, so this equals solving with the inertia `rho + rho_A`. Conserved: `m_B + sum F/(c chat)` to round-off, `E_B + sum (c/chat) E` to the Newton tolerance, whatever the lagged work (the work is moved inside E_B exactly), with `combine_gas!` dropping `alpha (1 - alpha) (rho + rho_A) |Delta u|^2/2` per substep over a run; not the physical momentum, on purpose (`docs/boris.md` §2.5). The `StabilityBound` momentum block reads `rho + rho_A` too. `_extra_inertia` (`boris.jl`) returns zero for `nothing`, so `rho_A = 0` keeps the ideal bits. Quokka's branch refuses Boris with radiation (`QuokkaSimulation.hpp`); Honghu extends the method. `boris_radiation_drag` is the analytic check.
- **Chemistry runs with a correction:** it moves no momentum (`Photochemistry` refuses thermal opacity and `beta_order > 0`). `_check_boris` refuses only a run without MHD or with `c_B0 <= 0`.
- **Ideal cells next to corrected ones run near the full Courant budget,** and at a light corona over a dense layer need `reconstruct_eint = true` and `flattening = true` (`docs/boris.md` §3). The paper runs use both where Quokka did.
