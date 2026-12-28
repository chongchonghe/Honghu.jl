---
paths:
  - "src/cooling*.jl"
  - "src/tables.jl"
  - "src/eos.jl"
  - "src/problems/cooling.jl"
  - "data/cooling/**"
  - "test/test_cooling.jl"
  - "docs/cooling.md"
  - "docs/tests-cooling.md"
---

# Radiative cooling

`Simulation(cooling = Cooling(ResampledCooling(table)), eos = TabulatedEOS(table))`. `docs/cooling.md` is the Physics page and `docs/tests-cooling.md` its tests. Three layers, as the chemistry has them: a law (`AbstractCoolingFunction`: `net_heating_rate`, `hydrogen_mass_fraction`), a solver (`AbstractCoolingSolver`: `integrate_cooling`, and `supports_cooling` if it is not generic), and `Cooling`, which holds both with the floor and the heating.

- **`ExactCooling` is the default for a table, not Quokka's `HeunEulerCooling`:** over 480 cells it has no failures where Quokka's pair has 28, and costs 30 times less (`docs/cooling.md` §2.5). It relies on two facts: the interpolated rate is linear in `fast_lg(e)` inside a table cell, and `e` is linear in `fast_lg(e)` inside an octave. Change the interpolation (say to `log2`) and the exact solver must be derived again; "ExactCooling is exact" in `test_cooling.jl` will notice.
- **The walk never turns back:** a scalar autonomous ODE is monotone, so a sign change of the rate at a piece boundary is a root, and the solver stops there. Do not let it reverse; that is how it would oscillate about an equilibrium.
- **`HeunEulerCooling` keeps every constant of Quokka's `rk_adaptive_integrate`** (`rtol 1e-4`, `abstol` 1% of the floor energy, `eta_max 20`, the retry limits, 2000 steps). With them the MHD test matches Quokka's final temperature to ten digits (`test/data/quokka/resampled_cooling.txt`).
- **The floor goes through `sim.eos`** (`eint_from_temperature`), not the table, so cooling runs with `IdealGas` too. It must be positive: both solvers stop the energy at it where the gas would cool to zero in a finite time.
- **The fast-log coordinate is the table's grid,** not a Quokka quirk to remove: the data were sampled at its nodes. `TabulatedEOS` inverts `T(e)` exactly in it (no bisection); `read_cooling_table` checks that `T` increases with `e` at every density node, which the inverse needs.
- **The pressure stays gamma-law;** only the temperature is the table's. `has_constant_heat_capacity(eos) == false` makes `Simulation` refuse radiation, since the coupling solvers take one `c_v` per cell.
- **`data/cooling/resample_grackle_table.jl` keeps the constants and formulas of Quokka's `grackle_tables.py`,** not `Honghu.CGS`, so that it makes the tables Quokka ships. The suite runs it on a made-up Cloudy table, without the network; after a change to it, make the four tables of Quokka's `resample_grackle_cooling_tables.sh` and compare them with `extern/cooling/`.
- **A table goes to a device inside the struct that reads it,** never as the `FastLogTable`: the struct defines `_map_tables` and, for a host-only field, `_kernel_form` (`tables.jl`, "tables on a device"). `_device_ready` refuses a struct whose kernel form is not isbits.
- **Refused:** no gas, a precision other than `Float64`, chemistry (its network carries its own heating and cooling, as Quokka refuses resampled cooling with photochemistry). A device runs it: `cooling_step!` launches `_cool_cell!` on `sim.hw.backend`, and `on_backend` moves the table (`_tables_to`).
