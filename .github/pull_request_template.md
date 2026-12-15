## What and why

<!-- What the change does, and the issue it closes, if any. -->

## Checklist

Delete the items that do not apply. `CONTRIBUTING.md` explains each one.

- [ ] A test that fails without the change.
- [ ] A new hot kernel has an allocation check in `test/test_performance.jl`.
- [ ] A change of physics or algorithm updates its three places together: the Physics page `docs/<module>.md`, the test problems in `docs/tests-<area>.md`, and the section of `docs/howto-setup.md`.
- [ ] A change of results, defaults or interface has an entry in `next-release.md`, with how to get the old behaviour back.
- [ ] `test/ci.sh -j` passes locally (Julia 1.10 and 1.13).
- [ ] After a change to the docs, the README or a docstring, `julia --project=. docs/make.jl` ends with "every link and anchor resolves".
