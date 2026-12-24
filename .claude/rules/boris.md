---
paths:
  - "src/boris.jl"
  - "src/riemann/hlld_boris.jl"
  - "src/hydro_system.jl"
  - "src/tiling.jl"
  - "src/mhd_system.jl"
  - "src/source_terms.jl"
  - "src/gravity.jl"
  - "src/riemann/*mhd.jl"
  - "src/problems/boris.jl"
  - "test/test_boris.jl"
  - "examples/boris_paper.jl"
  - "docs/boris.md"
  - "docs/tests-mhd.md"
---

# The Boris correction

`Simulation(mhd = true, boris = AdaptiveBoris(c_B0))` (He 2026, arXiv:2612.00378; `docs/boris.md` is the Physics page, `docs/tests-mhd.md` the tests, `examples/boris_paper.jl` every number of the paper). The paper is the specification; a test's reference is its exact solution where one exists, and ideal MHD on the same grid otherwise (`docs/tests-mhd.md` §6). Quokka's branch `feature/adaptive-boris-correction` (`quokka-astro/quokka`, PR #2485) is a second implementation, cross-checked to $10^{-11}$ on Brio-Wu (`test/test_boris.jl`); both are public.

- **`rho_A` is frozen for the whole step:** `boris_inertia!` sets it once, ghosts included, at the start of `_step!` before the first half-kick. Only the stage update of the last sweep (`_divergence_cell!` with `rhoA`) works in the Boris variables; everything else reads physical states. `rho_A = 0` gives the ideal bits, which `GlobalBoris(Inf)` against ideal MHD pins.
- **The Boris stage update has two forms that must stay the same arithmetic:** `_divergence_cell!` with `rhoA` (`hydro_system.jl`, the sweeps) and `_stage_store!` with `rhoA` (`tiling.jl`, the fused device update `_fused_mhd_rhs!`). `test_portable.jl` compares them to the bit; change one, change the other. `boris_inertia!` and `boris_timestep` are a cell kernel and a `launch_reduce`, so the whole corrected step runs on a device.
- **Each side of a face keeps the inertia of its own cell;** one common face value fails. With no inertia on either side every solver returns its ideal flux. The two-inertia HLLD's Alfven speeds are `S_M` plus an offset of fixed sign, so they bracket `S_M` exactly: at `Bx = 0` one root is `S_M`, and Quokka's form rounded it outside, sending the face to HLL (an O(1) jump; `test_boris.jl` checks the bracket on random states and continuity under self-gravity).
- **The step is the paper's scalar bound** `C h / max S(gamma_base)`, not Honghu's directional sum, with the budget `S* = C h / dt` and `BORIS_SAFETY = 1` a constant, not an option (`boris.jl`). `cfl` defaults to `0.9/D` with a correction, because HLLD with SSP-RK2 grows a checkerboard above a directional sum of 1.
- **The radiation force kicks `(rho + rho_A) u` too** (`docs/boris.md` §2.5: the method, what is conserved and why the physical momentum is not): both coupling drivers take `rhoA` (`_rad_inertia(sim)`, `nothing` without a correction or with hydro off). The work moved from the internal to the kinetic energy is formed from the impulse (`_impulse_work`), because `gamma_A (Ekin1 - Ekin0)` amplifies round-off by `gamma_A`. The `StabilityBound` momentum block reads `rho + rho_A` as well. `boris_radiation_drag` is the analytic check.
- **Chemistry runs with a correction:** it moves no momentum (`Photochemistry` refuses thermal opacity and `beta_order > 0`). `_check_boris` refuses only a run without MHD or with `c_B0 <= 0`.
- **Ideal cells next to corrected ones run near the full Courant budget,** and at a light corona over a dense layer need `reconstruct_eint = true` and `flattening = true` (`docs/boris.md` §3). The paper runs use both where Quokka did.
