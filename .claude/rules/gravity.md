---
paths:
  - "src/gravity.jl"
  - "src/poisson.jl"
  - "src/openbc.jl"
  - "src/problems/gravity.jl"
  - "src/problems/hydrostatic.jl"
  - "test/test_gravity.jl"
  - "test/test_hydrostatic.jl"
  - "test/quokka_hllc.jl"
  - "examples/spherical_collapse.jl"
  - "docs/gravity.md"
  - "docs/tests-gravity.md"
---

# Self-gravity

`Simulation(gravity = SelfGravity(G = ...))`. `docs/gravity.md` is the Physics page and `docs/tests-gravity.md` its tests.

- **A uniform field rides on the same kick:** `external_gravity = (gx, gy, gz)` is added to `-grad phi`, or kicked alone (`_uniform_kick_cell!`) without self-gravity; `_has_kick(sim)` decides whether `step!` calls `apply_gravity!`.
- **A stratified gas needs PLM or SSP-RK3:** with PPM, HLLC and SSP-RK2 (the default) an isothermal atmosphere grows a spurious flow that does not converge, cause unknown (`docs/tests-gravity.md`, Isothermal atmosphere). `isothermal_atmosphere` and `bonnor_ebert` default to PLM.
- **One solve per step, detected, not tracked:** `update_potential!` solves again only if the interior density differs from `GravityWorkspace.rho_solved`, bit for bit with `:multigrid` and `:fft`, by more than the tolerance with `:auto`. Do not add a "dirty" flag.
- **Three solvers, one set of equations** (`SelfGravity(solver = :auto | :fft | :multigrid)`; `:auto` is the default, the maintainer's choice, so a CPU run with self-gravity needs FFTW loaded): `FFTPoisson` (`fft_poisson.jl`) solves the multigrid's difference equations for every kind of boundary, with the lattice's Green's function (`_lattice_green`), never the continuum's `-1/(4 pi r)`, so that a run depends on the solver only by the multigrid's tolerance and James's approximate boundary values. Mixed boundaries are those of `maxorder = 2`. `:auto` keeps a potential by comparing densities (`_potential_holds`), against the density of the last *solve*: do not update `rho_solved` without solving.
- **The transforms are AbstractFFTs'** (`HonghuAbstractFFTsExt`): no vendor package and no FFTW in `src/` or `ext/`. An in-place plan is applied as `plan * A`; AMDGPU has no `mul!` for it.
- **Warm start** (`warm_start = :auto`; for `:auto` it means that a potential may be kept) is on without particles (the user's choice) and off with gravitating particles (`docs/particles.md` §2.2); `warm_start = false` gives bit-for-bit restarts. The potential is not in the checkpoint, on purpose.
- **Tolerances are AMReX's with two changes:** the target is `reltol * |f|`, relative to the source, never AMReX's `reltol * max(|f|, r0)`, whose `r0` with boundary values grows with the grid, and it is floored at the residual's round-off, `8 eps |phi| 2 sum(1/dx^2)` (`poisson.jl`); and on a periodic box `abstol` is scaled by the right-hand side actually solved, `4 pi G (rho - mean rho)` (`gravity.jl`). A test that wants a tight solve sets `abstol = 0` as well as `reltol`.
- **The potential's ghost layer is real** (wrapped, AMReX's `maxorder` polynomial, or the enlarged second solve) and the kick reads it at boundary cells.
- **On a device (`KABackend`) the solve splits from the CPU's in three places, on purpose:** `_maxabs` / `_sum` / `_dot` are `mapreduce` over a view (the CPU keeps its row-ordered reductions and their bits), `_density_changed` is a `mapreduce` of `_differs` over views of the gas density, the cache and the particles', and James's node potentials sum their blocks in `OPENBC_CHUNKS` runs into the preallocated `ob.part`. So a device agrees with the CPU to the solver's tolerance, not to the bit. Kernels take `_rhop(gw.pm)` (the mesh's `rhop` array or `nothing`), never the mesh; a kernel over a plane (ghost layer, face) launches on `_plane_backend(be)`, the device's own workgroup, since a 3D box would idle most of it. `on_backend` moves the workspace through `_gravity_to` / `_poisson_to`.
- **James's method transliterates AMReX's `OpenBCSolver`;** in 3D every `n[d]` must be a multiple of 8. The 2D and 1D variants are Honghu's.
- **Agreement with Quokka is pinned in `test/data/quokka/collapse*`** and needs Quokka's current HLLC, transliterated test-only in `test/quokka_hllc.jl`, and Quokka's order (`_step_quokka_order!`); `docs/tests-gravity.md` and `future.md` record what still differs. Honghu's Strang kicks differ from Quokka's at first order in `dt`, by the algebra of the two orderings.
