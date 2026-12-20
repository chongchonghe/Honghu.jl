<!-- The title and this body become the squash commit on `main`. Match the length to the change: a typo or a doc tweak gets one or two sentences and its checks; a physics or algorithm change gets bullets of facts. Do not restate the diff, narrate how you worked, list what stays the same, or explain what a Honghu reviewer already knows. Delete the Details section when the summary is enough; never write "None". -->

<!-- Summary, one or two sentences: what changes and why, and which results, defaults or interface change, if any. "Closes #n" if it closes an issue; "Stacked on #n, merge after." first if it is built on another pull request's branch. -->

## Details

<!-- Only if the summary is not enough. Bullets: what changed and why, the headline numbers (a table for measurements), what the reviewer should look at closely. -->

## Physics and numerics

<!-- Only for a change to physics or to a numerical method; delete it otherwise. Bullets, each a fact a reviewer can check against the code. Link the sections of `docs/<module>.md` and `docs/tests-<area>.md` that hold the equations and the test setups instead of copying them.
- Decisions: what was chosen, the alternatives, why, and which choices the maintainer made.
- Method: what the code does, with the file and function: the equations, the discretisation, the coupling, the floors. Say which properties (conservation, positivity, stability, order) hold by construction, which a test observes, and which are assumed.
- Validation: each new or changed test, what it is compared against, what bug it would catch, and its numbers (an error, a measured order, conservation to round-off).
- Limits: regimes not tested, open questions, follow-up work. -->

## Checks

<!-- Keep every item. Mark it [x] when done, [N/A] when it does not apply, or leave it [ ] when it was not done. Explain under an item, as a second-level bullet, only what a reviewer needs: the evidence (the short commit hash, the test's name, a count), why an item is unticked or a check failed and what ran instead, or why [N/A] when that is not obvious. Most items need no explanation. Add an item for any other check that ran (a GPU run, say). `CONTRIBUTING.md` says what a change is expected to include. -->

- [ ] `test/pre-pr.sh` passed on `<commit>` (`--docs-only` for documentation alone)
- [ ] `/code-review` run, real findings fixed
- [ ] Physics, algorithm or device change: independent review (a fresh agent at high effort, not given the author's conclusions), real findings fixed
- [ ] Bug fix or physics change: a test that fails without it
- [ ] Physics or algorithm change: `docs/<module>.md`, `docs/tests-<area>.md` and `docs/howto-setup.md` updated together
- [ ] Results, defaults or interface change: entry in `next-release.md`, with how to get the old behaviour back
- [ ] Bug fix: Details gives the cause, the commit that brought it in, and which runs change and by how much
- [ ] Change on a step's code path: `test/benchmarks.jl` timings on `main` and on this branch, same machine and thread count; a slowdown beyond noise explained
- [ ] New hot kernel: allocation check in `test/test_performance.jl`
- [ ] New or changed kernel: `KABackend` agrees with `CPUThreads` in `test/test_portable.jl` (`==`, or a stated `rtol` with its reason), and results are bit-identical across thread counts in `test/test_parallel.jl`
