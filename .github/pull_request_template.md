<!-- The title and this body become the squash commit on `main`: write only what stays true at every head (`CONTRIBUTING.md`, "Pull requests"). Link the tests and figures that hold the numbers; no list of checks goes here: `CONTRIBUTING.md` says what a change includes ("What a change is expected to include"), and the checks report in the status comment. Match the length to the change, and delete the sections that do not apply. -->

<!-- Summary, one or two sentences: what changes and why. "Closes #n" if it closes an issue. A change of the Low tier (`CONTRIBUTING.md`, "The tier of a change") needs nothing more: delete the rest. -->

**Results:** <!-- which results, defaults or interface change for a user, or "none change" -->
**Risk:** <!-- the most likely way this is wrong, and the test that would show it -->
**Undo:** <!-- the option that gives the old behaviour back, or "revert" -->

## Details

<!-- Only if the summary is not enough. Bullets: what changed and why, the tests and `docs/make_figures.jl` targets that show it, what the reviewer should look at closely. For a bug fix: the cause, the commit that brought it in, which runs change and by how much, and the check that should have caught it. -->

## Physics and numerics

<!-- Only for a change to physics or to a numerical method; delete it otherwise. Bullets, each a fact a reviewer can check against the code. Link the sections of `docs/<module>.md` and `docs/tests-<area>.md` that hold the equations and the test setups instead of copying them.
- Decisions: what was chosen, the alternatives, why, and which choices the maintainer made.
- Method: what the code does, with the file and function: the equations, the discretisation, the coupling, the floors. Say which properties (conservation, positivity, stability, order) hold by construction, which a test observes, and which are assumed.
- Validation: each new or changed test, what it is compared against, and what bug it would catch; its numbers live in its `@test` tolerances or its figure target, linked here.
- Limits: regimes not tested, open questions, follow-up work. -->
