<!--
Title: a Conventional Commit, as it will read on main after the squash merge (`feat: ...`, `fix: ...`, `docs: ...`). CONTRIBUTING.md and CLAUDE.md hold the rules this template points at. Delete the sections and checklist items that do not apply; keep the ones that do, ticked or with a word on why not.
-->

## What and why

<!-- What the change does and the problem it solves, in a few sentences. Link the issue (`Closes #N`) if there is one. For a bug: the cause, not only the symptom. -->

## Physics and numerics

<!-- Delete for a change that touches no algorithm. -->

- **Quokka counterpart:** <!-- the file and function this follows (`HLLD.hpp`, `RadSystem::AddSourceTerms`), or "none" and why. Where the kernel differs from Quokka, say how and why. -->
- **References:** <!-- paper and equation for each formula that is not obvious (`Minoshima & Miyoshi (2021) eq. 23`) -->
- **Results:** <!-- one of: bit-identical to main (say how it was checked); changed only at round-off; changed (say which problems, by how much, and why the new answer is the right one) -->

## Tests

<!-- The test that fails without this change, and what it checks. Prefer invariants that must hold exactly (conservation on periodic boundaries, direction isotropy, `|F| <= cE`, `nrepaired(sim) == 0`, `sim.U == U0` after a read) or an order of accuracy, over a threshold tuned to the current scheme. -->

- [ ] `test/ci.sh` passes (every Julia version of the CI matrix; `--docs` as well if docs or docstrings changed)
- [ ] A new or changed test fails on `main` and passes here

## Performance

<!-- Delete if no kernel, sweep or whole-grid pass changed. -->

- [ ] Hot kernels stay allocation-free; a new kernel is added to `test/test_performance.jl`
- [ ] A new kernel is written for one cell and run through `launch!`, takes every array as an argument, and is bit-identical across threads (`test/test_parallel.jl`) and on `KABackend` (`test/test_portable.jl`)
- [ ] An in-place kernel loads no entry it has stored in the same call (add it to "in-place kernels read back nothing they stored" in `test/test_boris.jl`)
- [ ] Timings before and after, from `test/benchmarks.jl` or a `launch!` benchmark at a stated size and thread count:

| kernel or run | main | this PR |
|:--|:--|:--|
|  |  |  |

## Invariants

<!-- Tick the ones this change touches and respects; delete the list if it touches none. CLAUDE.md, "Invariants to preserve", says why each holds. -->

- [ ] Face `f` along `D` is the low-side face of cell `f`; arrays stay `(nvar, i, j, k)`
- [ ] Inactive directions (`n[d] == 1`) are checked before indexing `j±1`; directional kernels take `Val(D)` from an explicit `grid.active[d] && ...` chain
- [ ] Conversions (`cons2prim!`, accessors, `timestep`) only read; floors live in `enforce_*`, and the state is admissible at the end of `step!`
- [ ] Ghost width and `momentum_blocks = 1` for the gas state are kept

## Documentation

- [ ] Every new exported name has a docstring saying what it is for; a new source file with docstrings has a line in `PAGES` of `docs/make.jl`
- [ ] A physics or algorithm change updates, in this PR, its Physics page `docs/<module>.md`, its test problems in `docs/tests-<area>.md` with a row in `docs/verification.md`, and its section of `docs/howto-setup.md`
- [ ] Figures and numbers on the site come from `docs/make_figures.jl`; a results table shows the failing scheme beside the working one
- [ ] `julia --project=. docs/make.jl` ends with "every link and anchor resolves"

## Release and dependencies

- [ ] A change to results, defaults or the interface has an entry in `next-release.md`, with how to get the old behaviour back
- [ ] A new dependency sits in the right tier (`[weakdeps]` + `ext/`, test only, or `[deps]`), is imported selectively, and its cost is recorded in `notes/dependencies.md`
