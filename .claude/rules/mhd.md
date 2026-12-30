---
paths:
  - "src/mhd_system.jl"
  - "src/magnetic_field.jl"
  - "src/riemann/*mhd.jl"
  - "src/riemann/hlld*.jl"
  - "src/problems/mhd.jl"
  - "test/test_mhd.jl"
  - "examples/orszag_tang.jl"
  - "examples/mhd_shock_tubes.jl"
  - "docs/mhd.md"
  - "docs/tests-mhd.md"
---

# Magnetohydrodynamics

`Simulation(mhd = true)` evolves ideal MHD with constrained transport, Quokka's scheme (Kriel et al. 2026, arXiv:2609.10816): `HLLD` (default), `LLFMHD` or `HLLMHD` (benchmarking only), the Q26 EMF and LD04 averaging. `docs/mhd.md` is the Physics page and `docs/tests-mhd.md` its tests.

- **The EMF has Quokka's sign, `eps = u x b`** (opposite to Ohm's law in the papers), so every line of `mhd_system.jl` matches `mhd_system.hpp`; the induction update is `d b/dt = curl eps`.
- **Inactive directions are one convention, not special cases:** a cell's low and high face along an inactive `d` are the same face. A 2D run equals the periodic box four cells deep to the bit, a 1D run to `1e-15` (`test_mhd.jl`). Quokka is 3D only.
- **One right-hand side on every backend, `_fused_mhd_rhs!`:** the Riemann kernel reconstructs as it reads (`FaceStates`), then one update takes the divergence along the three directions, the mass scalars, the Boris stage and the entropy of `DualEnergy`. On one CPU thread it costs a few percent with PLM and about 11% with PPM, and it gains from about 8 threads on, where memory bandwidth is the limit; the maintainer accepts the loss, so do not add a switch back to separate passes.
- **The MHD fluxes are untiled and reach `mhd_riemann_ghosts` rows into the ghosts;** `Simulation` forces `tile = nothing` with MHD and accepts only PCM, PLM or PPM.
- **Rotational discontinuities smear with either solver,** because LD04 gives `b` HLL-level dissipation (`docs/mhd.md`). Do not write a test that expects them sharp.
- **Ghost cells of `U` need current ghost faces of `B`:** fill `B` first, then `U` through `_fill_gas_ghosts!` (`mhd_ghost_energy!`). `advance_hydro!` refills both at the end of a step, or `enforce_state!` counts repairs in stale ghost cells.
- **The floors work to round-off at low beta** (`_floored_energy`) but do not make the pressure right; `DualEnergy` does (`src/dual_energy.jl`).
- **Agreement with Quokka is pinned in `test/data/quokka`** (`MHDBrioWuShockTube`, `MHDRyuJones2aShockTube`, `OrszagTang`; the header of each file has the Quokka commit and command). To round-off with PCM, and with PLM and PPM once `flattening = true` and `reconstruct_eint = true` (both off by default here so old results stay). To make a reference again, build the target in `quokka-local/build/3d-apple` with `ninja`, run the command in the header, and extract the line or slice with yt.
