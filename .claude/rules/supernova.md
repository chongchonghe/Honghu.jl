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
- **The deposit runs after the closing kick, before the final `enforce_state!`** (`docs/particles.md` §4.6 has the reason; after the sinks in `_step_quokka_order!`), and floors the state first. A step without a supernova is a no-op and allocates nothing; a step with one fills a sparse buffer (a `Dict` of the touched cells: with the flooring pass's tasks about 54 kB on 4 threads, 64 kB on 16), the same on any grid (`test_performance.jl`). A closure in the deposit that captures a variable its loops reassign (`P`) costs 1 kB per cell in boxing.
- **The device path** (`particle_feedback!`): `_sn_due` finds whether any star explodes (`count` when the stars are host arrays, so a step without one makes no call on the abstract `sim.hw.backend` and allocates nothing; `launch_reduce` over `1:np` on a device). On such a step only, the stars come to the host (`_edit_on_host!`). On a `KABackend`, `_sn_gather_cell!` copies each composite star's 7^3 block of `U` into a small array `G` that comes to the host (`SNThermalOnly` reads no state and gathers nothing), `_sn_deposit!` reads `G` into the `Dict` buffer, and `_sn_apply_kernel!` applies the limiter as a range kernel over the buffer's unique cells. On `CPUThreads`/`CPUSerial` (`_host_backend`) the deposit reads `sim.U` in place through `_SNBlock`, indexed as `G` is, and the buffer is applied by a loop, with no gather and no copies. The deposit's buffer is computed on the host on every backend, and the limiter is applied by the device's kernel, so the result is the CPU's to the bit on an AMD GPU and to round-off on an NVIDIA one (fused multiply-adds); no atomics, since each cell is one work-item. `_sn_apply_cell!` scales the mass-scalar rows by `rnew / rho`.
- **Reads wrap across a direction periodic on both faces and clamp across others; writes outside a non-periodic box are dropped** and counted in `sn_mass_lost` (Quokka drops them uncounted).
- **Mass scalars scale with `rho_new/rho`** (Honghu's choice; Quokka leaves them unless a yield is set).
- **Refused:** no gas, not 3D, `T != Float64` (CGS momenta overflow `Float32`), the Boris correction (its momentum sources kick `(rho + rho_A) u`).
- **`sn_remnant` explodes its star in the setup**, because the first step, sized by the cold gas, would delay the explosion by much of the run.
