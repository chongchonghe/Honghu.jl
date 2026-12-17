<!-- The title and this body become the squash commit on `main`. Match the length to the change: a typo or a doc tweak gets one or two sentences and its checks; a physics or algorithm change gets bullets of facts. Do not restate the diff, narrate how you worked, list what stays the same, or explain what a Honghu reviewer already knows. Delete every part that does not apply; never write "N/A" or "None". -->

<!-- Summary, one or two sentences: what changes and why, and which results, defaults or interface change, if any. "Closes #n" if it closes an issue. -->

## Details

<!-- Only if the summary is not enough. Bullets: what changed and why, the headline numbers (a table for measurements), what the reviewer should look at closely. -->

## Checks

<!-- The first two items apply to every pull request; keep the others only where they apply. Put the evidence on the item's line: the short commit hash, the test's name, a count. An item left unticked says why in a few words. Add a line for any other check that ran (a GPU run, a benchmark). `CONTRIBUTING.md` explains each item. -->

- [ ] `test/pre-pr.sh` passed on `<commit>` (`--docs-only` for documentation alone)
- [ ] `/code-review` run, real findings fixed
- [ ] Bug fix or physics change: a test that fails without it
- [ ] Physics or algorithm change: `docs/<module>.md`, `docs/tests-<area>.md` and `docs/howto-setup.md` updated together
- [ ] Results, defaults or interface change: entry in `next-release.md`, with how to get the old behaviour back
- [ ] New hot kernel: allocation check in `test/test_performance.jl`
