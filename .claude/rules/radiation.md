---
paths:
  - "src/source_terms.jl"
  - "src/coupling*.jl"
  - "src/newton.jl"
  - "src/brent.jl"
  - "src/dust.jl"
  - "src/opacity.jl"
  - "src/planck.jl"
  - "src/radiation_system.jl"
  - "src/riemann_radiation.jl"
  - "src/problems/radiation.jl"
  - "test/test_radiation*.jl"
  - "test/test_coupling_adaptive.jl"
  - "test/test_dust.jl"
  - "test/test_rootfind.jl"
  - "docs/radiation.md"
  - "docs/tests-radiation.md"
---

# Radiation: the implicit source term, the coupling solvers, dust, closures

## The implicit source term

`radiation_source_step!` (grey, `NG == 1`) solves, per cell, a 2×2 Newton system in `(Eint, Rex)`, `Rex` the energy transferred from gas to radiation; using `Rex` rather than `Erad` keeps it conditioned from optically thin to equilibrium (header of `source_terms.jl`). What to keep when changing it:

- The **outer loop** exists only for the lagged `v·F` work term; with `beta_order = 0` or hydro disabled it runs once.
- The **optically-thin shortcut** (`tau = dt rho kappa_P chat` negligible) is needed: there the residual cannot be balanced, and without it the iteration burns all its steps in transparent cells.
- The Jacobian holds `kappa_P/kappa_E` fixed, while the residual re-evaluates the opacity at each iterate, as in Quokka; this changes the convergence rate only.
- `J11 = -big`, not `-Inf`, when `tau <= 0`: `Inf` in the 2×2 solve gives `NaN`.
- Floors move energy between `Eint` and `Erad`, so the total is conserved.

Every loop of the module is a cell kernel launched on `backend`, for the CPU and a device alike; `test/test_portable_radiation.jl` and `test/amdgpu/radiation_gpu.jl` compare them. A solver that a device takes says so in `_runs_on_device`.

Any change here must keep two tests passing: `matter_coupling` at `kappa = 1e9` (a step 1e8 coupling times long) and `radhydro_shock`, the Lowrie & Edwards Mach 3 radiative shock, the sensitive one: its Zel'dovich spike appears only if the velocity-dependent coupling, the implicit solve and the shock capturing are all right together.

## The multigroup coupling solvers

`NG >= 2` packs each cell into a `CouplingState` and hands it to an `AbstractCoupling` (`coupling.jl`, `coupling_solvers.jl`, `coupling_ode.jl`, whose headers and docstrings hold the reasoning; `docs/radiation.md` the method). These solvers carry `dkappa/dT`, so their Jacobians are exact.

- **`coupling_coefficients` is the single source of truth**: the per-group emission rate `rho kappa_P B` and absorption coefficient `rho kappa_E` (with `coupling_coefficients_dT`). `coupling_rhs` / `coupling_jacobian` (for `AdaptiveCoupling`) and `group_energies` / `energy_balance` (for the one-step solvers) are built from it. It is that pair, not a rate, because eliminating the group block needs the form `emission - absorption * E_g`.
- **`BracketedCoupling` is the default**: `E_gas` is its only unknown, the group block is solved in closed form, and `energy_balance` goes to `_bracketed_root` (`brent.jl`): for `Brent()`, the default `root_finder`, a loop that is BracketingNonlinearSolve's to the bit and runs in a device kernel; `ModAB()`, `Bisection()` go to the library, on the CPU only. Zero bytes per cell. It marches the bracket outward from the old gas energy (several roots are possible), converts the tolerance by `dG/dE_gas` (the library stops on bracket width, the promise is on `G`), and counts `iterations` itself; each has a test.
- **Why it is the default:** the unreduced `1 + NG` Newton's *direction* goes wrong with a steeply temperature-dependent opacity; over 240 cells `BracketedCoupling` fails none and `QuokkaCoupling` 75. Its convergence test on `G` is also unconditional.
- **`QuokkaCoupling` is a separate formulation** (unknown `R_g`, a different discretisation), hand-derived, kept as an independent cross-check of `BracketedCoupling` and to reproduce Quokka's runs; it is not the default, because it is less robust. It alone takes a `linsolve`.
- **The opacity law travels on the state**, so `coupling_rhs` sees `kappa(T)` at the temperature it is called with; otherwise the Jacobian's `dkappa/dT` term would be the derivative of something the residual cannot see. `dkappa_dT` / `group_opacity_dT` default to zero, which costs iterations (25–40% in the intermediate regime, `coupling.jl`), not correctness.
- The optically-thin shortcut, the equilibrium-overshoot guard and `apply_energy_floors` are **not** ODE terms and stay outside `coupling_rhs` (header of `coupling.jl`).
- Every distinct `CouplingState{NG,M,T,O}` recompiles OrdinaryDiffEq's integrator stack (~2–3 s), which is why the tests define their opacity helpers once at file scope.
- **Groups exchange energy only through the gas.** `ArrowheadSolve` (the default `linsolve`) and `group_energies` both assume it; `test/test_radiation_multigroup.jl` checks `ArrowheadSolve` against `DenseSolve`, because a failure would be quiet (`newton.jl`). A term coupling groups directly (Compton, line overlap) needs `DenseSolve`, and `BracketedCoupling` would have to go rather than be adjusted.

## Dust-gas thermal coupling

`RadiationPhysics(; dust = BateKetoDust(coefficient = …))` couples the radiation to dust at `T_d` and the dust to the gas by collisions; the opacity is the dust's and the gas has none. `docs/radiation.md` states the method and `test/test_dust.jl` pins it.

- **The unknown is `T_d`.** Given `T_d`, the group energies and the gas energy follow, so `dust_energy_balance` is one equation, and total energy is conserved to round-off at every iterate. `K = 0` is an ordinary case, with no decoupled regime or threshold.
- **The gas's internal energy changes by collisions alone.** Both `v . F` terms, the work in the group energies and the kinetic energy of the impulse (`CouplingState.kinetic`, one entry per group, lagged like `work`), are paid by the dust. Charged to the gas they cooled thin, radiation-driven gas to zero; "the dust pays the work of the radiation force" in `test_dust.jl` holds it with `K = 0`. A test at rest or with `beta_order = 0`, such as `rad_dust`, cannot see it.
- **The opacity in the `v . F` terms is the one at the trial `T_d`:** the state carries them per unit of `force_scale`, and the `v/c` part of the flux (`drag`) per unit of `rho kappa` too, and `dust_energy_balance` multiplies them in. Any factor held at an earlier temperature gave false roots, which no failure count shows, or none, where the opacity varies steeply. The passes after the first start from the last `T_d` (`CouplingState.Tstart`): from the gas temperature, a thick cell with weak collisions alternates between its hot and its cold root.
- **Convergence is tested on the state** (the spread of `E_gas` across the final bracket), not on the residual, whose collision term amplifies round-off by `dt K sqrt(T)`.
- **`BracketedCoupling` only;** `RadiationPhysics` refuses any other solver with dust. A grey run with dust goes through `multigroup_source_step!`; the grey driver is `NoDust` only.
- **The flux update uses `res.Tdust`** for the flux-mean opacity and `B` in the `v/c` terms, as Quokka does; `CouplingResult.Tdust` is `NaN` without dust.

## Closures

`RadiationPhysics` carries a `closure`. `LevermoreClosure()` is the M1 default. `EddingtonClosure()` fixes `chi = 1/3`, cannot free-stream, and exists only to reproduce P1 reference solutions (`radhydro_shock`, `radhydro_shock_super`, as Quokka overrides `ComputeEddingtonFactor`). Do not make it the default, and do not use it for anything with a directional radiation field.
