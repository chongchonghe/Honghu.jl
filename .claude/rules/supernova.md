---
paths:
  - "src/supernova.jl"
  - "src/problems/supernova.jl"
  - "test/test_supernova.jl"
  - "docs/particles.md"
  - "docs/tests-particles.md"
---

# Supernova feedback

`MassiveStar(; scheme)` (`supernova.jl`), Quokka's SN progenitor; `docs/particles.md` §4 is the method and `docs/tests-particles.md` §4 the density scan of He et al. (2026), Sec. 4.4.

- **The constants and the weight table are Quokka's `SNFeedbackUtils`** (`docs/particles.md` §4.2-4.5), with `m_u` in `n_H`, not the cooling module's `m_p`. Where the paper's text and Quokka's code disagree (the EJ regime), Honghu follows the code: heat.
- **The deposit departs from Quokka's to conserve exactly:** the origin of `r_hat`, the gas `v_COM` is taken from, the kinetic energy of each cell's reset and the cap on the ejecta. `docs/particles.md` §4.4 gives each reason and `test_supernova.jl` pins each; do not "restore" Quokka's form.
- **Order independence is the design:** every explosion of a step reads the state from before all of them, and the buffers are summed before the limiter. Do not apply a deposit before computing the next one.
- **The deposit runs after the closing kick, before the final `enforce_state!`** (`docs/particles.md` §4.6 has the reason; after the sinks in `_step_quokka_order!`), and floors the state first. A step without a supernova is a no-op and allocates nothing; a step with one fills a sparse buffer (a `Dict` of the touched cells, about 61 kB with the flooring pass), the same on any grid (`test_performance.jl`). A closure in the deposit that captures a variable its loops reassign (`P`) costs 1 kB per cell in boxing.
- **Reads wrap across a direction periodic on both faces and clamp across others; writes outside a non-periodic box are dropped** and counted in `sn_mass_lost` (Quokka drops them uncounted).
- **Mass scalars scale with `rho_new/rho`** (Honghu's choice; Quokka leaves them unless a yield is set).
- **Refused:** no gas, not 3D, `T != Float64` (CGS momenta overflow `Float32`), the Boris correction (its momentum sources kick `(rho + rho_A) u`).
- **`sn_remnant` explodes its star in the setup**, because the first step, sized by the cold gas, would delay the explosion by much of the run.
