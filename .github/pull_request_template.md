<!-- The title and this body become the squash commit on `main`, so write only what stays true at every head (`CLAUDE.md`, "Branches and worktrees"): what changed and why, which results, defaults or interface change, and links to the tests and figures that carry the evidence. No numbers that a test or figure holds, no test counts, no hashes of this branch's commits, no history of checks: those go in comments. Match the length to the change: a doc tweak gets one or two sentences. Delete the Details section when the summary is enough; never write "None". -->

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

<!-- Keep every item. Mark it [x] when done, [N/A] when it does not apply, or leave it [ ] when it was not done. Explain under an item, as a second-level bullet, only why an item is unticked or why [N/A] when that is not obvious; a test's name where it helps. No hashes or counts: a report with its commit hash goes in a comment. Open the pull request with the two report items unticked, and tick each when its comment is posted. Add an item for any other check that ran (a GPU run, say). `CONTRIBUTING.md` says what a change is expected to include. -->

- [ ] `test/pre-pr.sh` passed (`--docs-only` for documentation alone), report comment posted, with its commit
- [ ] `/code-review` run, real findings fixed, report comment posted, with its commit and level
- [ ] Bug fix or physics change: a test that fails without it
- [ ] Physics or algorithm change: `docs/<module>.md`, `docs/tests-<area>.md` and `docs/howto-setup.md` updated together
- [ ] Results, defaults or interface change: stated above, and an entry in `next-release.md` with how to get the old behaviour back
- [ ] Bug fix: Details gives the cause, the commit that brought it in, and which runs change, with the test or figure that shows by how much
- [ ] Change on a step's code path: `test/benchmarks.jl` timings on `main` and on this branch, same machine and thread count, reported in a comment; a slowdown beyond noise explained
- [ ] New hot kernel: allocation check in `test/test_performance.jl`
- [ ] New or changed kernel: `KABackend` equals `CPUThreads` in `test/test_portable.jl`, and results are bit-identical across thread counts in `test/test_parallel.jl`
