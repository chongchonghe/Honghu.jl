<!-- The title and this body become the squash commit on `main`. Match the length to the change: a typo or a doc tweak gets one or two sentences and its checks; a physics or algorithm change gets bullets of facts. Do not restate the diff, narrate how you worked, list what stays the same, or explain what a Honghu reviewer already knows. Delete the Details section when the summary is enough; never write "None". -->

<!-- Summary, one or two sentences: what changes and why, and which results, defaults or interface change, if any. "Closes #n" if it closes an issue. -->

## Details

<!-- Only if the summary is not enough. Bullets: what changed and why, the headline numbers (a table for measurements), what the reviewer should look at closely. -->

## Checks

<!-- Keep every item. Mark it [x] when done, [N/A] when it does not apply, or leave it [ ] when it was not done. Explain under an item, as a second-level bullet, only what a reviewer needs: the evidence (the short commit hash, the test's name, a count), why an item is unticked or a check failed and what ran instead, or why [N/A] when that is not obvious. Most items need no explanation. Add an item for any other check that ran (a GPU run, a benchmark). `CONTRIBUTING.md` explains each item. -->

- [ ] `test/pre-pr.sh` passed on `<commit>` (`--docs-only` for documentation alone)
- [ ] `/code-review` run, real findings fixed
- [ ] Bug fix or physics change: a test that fails without it
- [ ] Physics or algorithm change: `docs/<module>.md`, `docs/tests-<area>.md` and `docs/howto-setup.md` updated together
- [ ] Results, defaults or interface change: entry in `next-release.md`, with how to get the old behaviour back
- [ ] New hot kernel: allocation check in `test/test_performance.jl`
