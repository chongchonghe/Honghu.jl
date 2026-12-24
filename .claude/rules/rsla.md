---
paths:
  - "src/rsla.jl"
  - "src/radiation_system.jl"
  - "src/riemann_radiation.jl"
  - "src/integrators.jl"
  - "src/source_terms.jl"
  - "src/coupling*.jl"
  - "test/test_rsla.jl"
  - "examples/irsla_paper.jl"
  - "docs/radiation.md"
---

# The variable reduced speed of light

`chat` is a field, `sim.rw.chat[g, i, j, k]`, set by the `chat_limiter` of `RadiationPhysics`. `ConstantChat()`, the default, is the standard RSLA and a measured no-op, down to the ghost fills. `StabilityBound()` is the ARSA of He, Krumholz & Wibking ([arXiv:2611.21353](https://scixplorer.org/abs/2026arXiv261121353H/abstract)), of which this code is the reference implementation (the code and example names still say IRSLA): `phi = chat/c = min(1, max(phi0, beta / (c dt Lambda)))`, `Lambda` the `stability_denominator`. `OpticalDepthFit` is the earlier fitting form, without a stability bound, kept to reproduce old results. `docs/radiation.md` §5 states the method, `test/test_rsla.jl` pins each point below, and `examples/irsla_paper.jl` makes every number of the paper's Sec. 5.

- **The bound is exact for this scheme only:** the von Neumann boundary of the grid-scale checkerboard for one PD-ARS substep with HLL transport, an energy block and a momentum block, with the optical depth as `chi / sum_d(1/dx_d)`. Change the transport flux, the integrator or the coupling and it must be derived again; the checkerboard test will notice.
- **`phi` multiplies the time derivative, not the flux divergence** (default `flux_form = false`): the sweep computes the unreduced HLL flux (`rad_fluxes!` gets `chat = nothing`) and `scale_by_phi!` scales each cell's update, so steady states are exact for any `phi(x)`. `flux_form = true` is for comparison only. `ConstantChat` keeps the old path through the `chat` array, bit for bit.
- **The signal speed is the closure's, per direction:** `sigma_d = max(0.1, sqrt(T_dd))` (`_signal_sum`), not the P1 `1/sqrt(3)`.
- **The time step comes from the global `phi0`, never from the local `phi`,** and no radiation-pressure step limit is needed. `StabilityBound(energy_step = true)` (`energy_exchange_dt`) is opt-in, buys accuracy, and is floored at the CFL step of the unreduced scheme. `phi` reads the `dt` actually taken, so report it from the last full step, not the shortened last step of `run!`.
- **One `phi` per group, set once per IMEX substep** (`_stage_chat!`, from the state at its start, used by both stages); changing it between stages breaks conservation of `e + sum_g E_g/phi_g`. `per_group(::StabilityBound)` is always true; `OpticalDepthFit(per_group = false)` keeps the old per-cell form.
- **Before the coupling solve, repair nothing the solve can absorb** (every limiter, the RSLA included): `floor_rad_energy!` floors `E` only where `e + sum_g E_g/phi_g <= 0`, and `amend_rad_state!` repairs after the solve. Clipping `|F|` or flooring `E` before it made results much worse. `Diagnostics` counts `floors_presolve` and `repairs_postsolve`.
- **The wave-speed correction is for the standard RSLA only:** `RadiationPhysics(wavespeed_correction = true)` throws with any other limiter, because the bound does not hold for the corrected scheme.

`radhydro_shock_super` (Quokka's `RadhydroShockSuper`, Mach 5) shows the method; `radhydro_pulse_dyn` exercises `energy_step`.
