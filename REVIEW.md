# Reviewing a Honghu pull request

Rules for `/code-review` and for any agent that reviews a pull request here. Apply in full, beside this file: `CLAUDE.md` (method choice, testing, style), `src/CLAUDE.md` (invariants, performance and device rules) and, through its index, the rule file in `.claude/rules/` of each module the change touches; and, when it touches those areas, `.claude/rules/docs.md`, `.claude/rules/scripts.md`, `.claude/rules/dependencies.md` and `test/amdgpu/CLAUDE.md`. Open those files yourself: a diff does not load them.

Honghu solves equations. A green suite proves only what its tests check. Review the method, not only the diff.

## Audit the method against the code

1. **Rebuild the algorithm from the code** before you read the author's description of it: the equations each kernel solves, the discretisation, the order of operations within a step, what is implicit and what is explicit, the floors and limiters, the boundary and ghost treatment.
2. **Audit every claim against that rebuild.** The claims are in the pull request body (its "Physics and numerics" section, when it has one) and in the pages it changes (`docs/<module>.md`, `docs/tests-<area>.md`). For each claim, write *verified*, with the file and line that settles it, or *not verified*, with what is missing. A claim the code contradicts is a finding; a number, hash or count transcribed into the body is not a claim to audit ("The description and the status comment").
3. **Check each formula at its source:** the cited paper and equation, signs, factors of 2 and $4\pi$, units, which state (conserved or primitive, stage or step) it reads, the interface convention (face `f` is the low side of cell `f`), and the direction permutation.
4. **Sort the properties claimed into three kinds:** *guaranteed* by construction (flux form gives conservation to round-off; a convex combination of admissible states is admissible), *observed* in a test, and *assumed*. A claim of conservation, positivity, stability or an order of accuracy that is neither guaranteed nor tested is a finding.
5. **Look at the limits and the regimes:** vacuum and near-vacuum, the optically thin and thick limits, stiff source terms, $\Delta t$ at the CFL bound, degenerate directions, one cell, a ghost width at its minimum.

## Judge the tests, not only their colour

- **A test must be able to fail.** For each new test, name the bug it would catch; a test that passes with the change reverted, or with the new term set to zero, checks nothing about the change.
- **Tolerances need a reason:** round-off for an exact invariant, a measured error with a margin, or an order of accuracy measured from two or more resolutions. A tolerance loosened in the same pull request is a finding until it is explained.
- **Numbers in the docs must come from a run** of the code at the reviewed commit (`docs/make_figures.jl`), not from an expectation.

## The description and the status comment

The body holds only what stays true at every head, and the checks report in one status comment (`CONTRIBUTING.md`, "Pull requests").

- **The body is a finding only for a serious fault:** a change to results, defaults or the interface that it does not state, a claim that the code contradicts, or a missing `next-release.md` entry where one is required.
- **A hash, count or number in the body,** current or stale, is not a finding and is not audited: the test or figure it came from is what is checked. Ask for its removal, not an update.
- **A review or a check of an older head** in the status comment reads as "checked at X", and stands for what the commits since X do not reach.

## Rounds

The first round reviews the whole change. A later one reviews only the commits since the last round; `CONTRIBUTING.md`, "Rounds of review", says when there is one and when to stop. Say whether the round is clean: no real finding that blocks.

- **Report the class:** when a mistake can occur in several places, search for them all and report them as one finding.
- **Do not repeat** a finding that was already fixed, or answered with evidence.
- **In code unchanged since the first round,** a finding blocks only if it can change results, lose data or let a check pass falsely. Report any other as not blocking, and say that the code is old.
- **A bug that `main` already has** blocks only if the change makes it worse or relies on it. Report any other as not blocking, and say that it is on `main`.

The **closing review** of a High tier pull request is a first round over again: it covers the whole change, and reports a finding again although the author's session dismissed it. The limits above on repeated findings and on unchanged code do not apply to it.

## Report

Open the report with the full commit hash reviewed and the level; on a pull request, it goes in the status comment, not in the body; the findings of a closing review are posted as threads. For each finding give the claim, the evidence (file and line, a command and its output, a number), and what the evidence proves. Rank them by what they would do to a user's results.
