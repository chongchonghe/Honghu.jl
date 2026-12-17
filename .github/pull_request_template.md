**Summary.** <!-- Three to five plain sentences for a reader who only skims: what changes for a user, the headline number if there is one, and what stays the same. -->

## What and why

<!-- What the change does, and the issue it closes, if any. -->

## Checklist

<!-- Mark each item [x] when it is done, or [N/A] when it does not apply. Keep each item's words as they are, and explain any decision in "Notes on the checklist" below. `CONTRIBUTING.md` explains each item. -->

- [ ] A bug fix or a change of physics has a test that fails without it.
- [ ] A change of physics or algorithm updates its three places together: the Physics page `docs/<module>.md`, the test problems in `docs/tests-<area>.md`, and the section of `docs/howto-setup.md`.
- [ ] A change of results, defaults or interface has an entry in `next-release.md`, with how to get the old behaviour back.
- [ ] A new hot kernel has an allocation check in `test/test_performance.jl`.
- [ ] I ran `test/pre-pr.sh` on my own computer, on the commit of this pull request, and everything passed (`test/pre-pr.sh --docs-only` for a change to documentation alone). It runs the lint, the suite on Julia 1.10 and 1.13, the suite with bounds checking on (which CI does not run) and the docs build.
- [ ] I reviewed the change with `/code-review` in Claude Code, or the same in another agent, and fixed every real finding.

### Notes on the checklist

<!-- Why an item is left unticked, or marked [N/A] when the reason is not obvious; why a check failed and why that is acceptable; and what ran instead. Write "None." if there is nothing to explain. -->
