<!-- The title and this body become the squash commit on `main`: write only what stays true at every head (`CONTRIBUTING.md`, "Pull requests"). Link the tests and figures that hold the numbers; reports of checks go in comments. Match the length to the change, and delete the sections that do not apply. -->

<!-- Summary, one or two sentences: what changes and why, and which results, defaults or interface change, if any, with how to get the old behaviour back. "Closes #n" if it closes an issue. -->

## Details

<!-- Only if the summary is not enough. Bullets: what changed and why, the tests and `docs/make_figures.jl` targets that show it, what the reviewer should look at closely. -->

## Physics and numerics

<!-- Only for a change to physics or to a numerical method; delete it otherwise. Bullets, each a fact a reviewer can check against the code. Link the sections of `docs/<module>.md` and `docs/tests-<area>.md` that hold the equations and the test setups instead of copying them.
- Decisions: what was chosen, the alternatives, why, and which choices the maintainer made.
- Method: what the code does, with the file and function: the equations, the discretisation, the coupling, the floors. Say which properties (conservation, positivity, stability, order) hold by construction, which a test observes, and which are assumed.
- Validation: each new or changed test, what it is compared against, and what bug it would catch; its numbers live in its `@test` tolerances or its figure target, linked here.
- Limits: regimes not tested, open questions, follow-up work. -->

## Checks

<!-- Keep every item: [x] done, [N/A] does not apply, [ ] not done. Add a second-level bullet only for why an item is open, or why [N/A] is not obvious. Tick the two report items when their comments are posted. Add an item for any other check that ran (a GPU run, say). -->

- [ ] `test/pre-pr.sh` passed (`--docs-only` for documentation alone), report comment posted, with its commit
- [ ] `/code-review` run, real findings fixed, report comment posted, with its commit and level
- [ ] Bug fix or physics change: a test that fails without it
- [ ] Physics or algorithm change: `docs/<module>.md`, `docs/tests-<area>.md` and `docs/howto-setup.md` updated together
- [ ] Results, defaults or interface change: stated above, and an entry in `next-release.md` with how to get the old behaviour back
- [ ] Bug fix: Details gives the cause, the commit that brought it in, and which runs change, with the test or figure that shows by how much
- [ ] Change on a step's code path: `test/benchmarks.jl` timings on `main` and on this branch, same machine and thread count, reported in a comment; a slowdown beyond noise explained
- [ ] New hot kernel: allocation check in `test/test_performance.jl`
- [ ] New or changed kernel: `KABackend` agrees with `CPUThreads` in `test/test_portable.jl` (`==`, or a stated `rtol` with its reason), and results are bit-identical across thread counts in `test/test_parallel.jl`
