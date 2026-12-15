## What and why

<!-- What the change does, and the issue it closes, if any. -->

## Checklist

Delete the items that do not apply. `CONTRIBUTING.md` explains each one.

- [ ] A test that fails without the change.
- [ ] A new hot kernel has an allocation check in `test/test_performance.jl`.
- [ ] A change of physics or algorithm updates its three places together: the Physics page `docs/<module>.md`, the test problems in `docs/tests-<area>.md`, and the section of `docs/howto-setup.md`.
- [ ] A change of results, defaults or interface has an entry in `next-release.md`, with how to get the old behaviour back.
- [ ] I ran `test/pre-pr.sh` on my own computer, on the commit of this pull request, and everything passed (`test/pre-pr.sh --docs-only` for a change to documentation alone). It runs the suite on Julia 1.10 and 1.13, the suite with bounds checking on, which CI does not run, the docs build and the lint.
