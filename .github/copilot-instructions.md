# Reviewing a Honghu pull request

Honghu is a radiation-magnetohydrodynamics code in Julia. A green test suite shows that the code does what its tests check, not that the physics or the numerical method is right. Review the method and the claims, not only the diff. `REVIEW.md` and `CLAUDE.md` hold the full rules; these are the ones that matter most.

## The title and body are part of the change

The pull request's title and body become the squash commit on `main`, so a false statement in them is a defect, like a bug in the code. Check every claim in them against the code at the head commit:

- each method, function, file and default named exists and does what the body says;
- each number (an error, a measured order, a timing, a count of tests) comes from a test, a script or a figure in the change, or from a run the body names; a number that nothing in the repository produces is a finding;
- each test the body names exists, checks what the body says it checks, and would fail without the change;
- each decision the body states (a method chosen, an alternative rejected) matches what the code does;
- a checklist item ticked `[x]` names evidence that fits the change; an item the change needs is not marked `[N/A]`;
- the body says which results, defaults or interface change; a change to them with no entry in `next-release.md` is a finding.

Quote the sentence of the body and the line of code that contradicts it.

## Changed docs pages agree with the code

When a pull request changes `docs/*.md`, `README.md` or a docstring, check each equation, parameter, default, keyword and test setup on the page against the code. When it changes physics or a numerical method in `src/`, check that its page `docs/<module>.md`, its test problems in `docs/tests-<area>.md` and its section of `docs/howto-setup.md` changed with it, and still describe the code.

## Physics and numerics

- **A test must be able to fail.** For each new or changed test, name the bug it would catch. A test that would pass with the change reverted, or with the new term set to zero, is a finding.
- **Every tolerance has a reason:** round-off for an exact invariant, a measured error with a margin, or an order of accuracy measured from two or more resolutions. A tolerance loosened in the pull request without an explanation is a finding.
- **Judge results against the truth:** an exact solution, an exact invariant (conservation on periodic boundaries, direction isotropy, positivity without floor repairs) or a measured order. Agreement with another code is evidence only where no exact answer exists.
- **Conservation, positivity, stability or an order of accuracy** claimed but neither guaranteed by construction nor tested is a finding.
- **Units and formulas:** check signs, factors of 2 and 4π, units (the code is unit-agnostic; `CGS` holds the constants), and whether a formula reads the conserved or the primitive state, of the stage or of the step. A cited paper and equation should match the formula.
- **Invariants of the code:** state arrays are `(nvar, i, j, k)`; face `f` along a direction is the low-side face of cell `f`; a direction with `n[d] == 1` is inactive and anything indexing `j±1` must check `grid.active[d]`; conversion kernels (`cons2prim!`) never floor or repair the state.
- **Hot kernels:** no allocation in a cell loop (a closure capturing a reassigned variable allocates), no `threadid()` in threaded reductions, `@inbounds` only where the range is provably safe. A new kernel needs an allocation check in `test/test_performance.jl`.

## How to comment

Rank findings by what they would do to a user's results. For each, give the claim, the evidence (file and line, or the body's sentence) and a concrete case that goes wrong, as in "a lost particle with velocity (1, 2, 3) records (2, 6, 4) instead of (2, 4, 6)". Do not comment on wording or formatting unless it makes a statement false.
