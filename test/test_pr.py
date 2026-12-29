"""Tests of the rules in test/pr.py, without GitHub: `python3 test/test_pr.py`."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pr  # noqa: E402


def review(n, level="medium", covers=pr.WHOLE, blocking=0, sha="a" * 40, new_series=False):
    r = pr.parse_record(f"review/{n}", pr.describe(level, covers, blocking, new_series), str(n), sha)
    assert r is not None
    return r


DUE = [("b" * 40, "src/eos.jl")]


def step(tier, records, due=(), moved=False):
    return pr.review_step(tier, records, list(due), moved, 7, "c" * 40)


class Tiers(unittest.TestCase):
    def test_paths(self):
        for path, tier in {"src/eos.jl": "high", "ext/HonghuHDF5Ext.jl": "high", "src/output.jl": "medium",
                           "src/CLAUDE.md": "medium", ".claude/rules/docs.md": "medium", "CONTRIBUTING.md": "medium",
                           ".github/workflows/test.yml": "medium", "test/test_mhd.jl": "medium", "Project.toml": "medium",
                           "docs/mhd.md": "low", "README.md": "low", "docs/make.jl": "medium"}.items():
            self.assertEqual(pr.path_tier(path), tier, path)

    def test_words_of_a_source_file_are_low(self):
        old = '"""\n    f(x)\n\nOld words.\n"""\nf(x) = x\' + \'"\' # why\n#= a #= b =# =#\n'
        new = '"""\n    f(x)\n\nNew "words".\n"""\nf(x) = x\' + \'"\'   # because\n\n'
        self.assertEqual(pr.file_tier("src/a.jl", lambda: old, lambda: new), "low")

    def test_code_beside_words_is_not(self):
        for old, new in [("f(x) = x # a", "f(x) = 2x # a"),
                         ('error("a # b")', 'error("a # c")'),
                         ('s = """\n1\n"""', 's = """\n2\n"""'),
                         ("c = '#'; x = 1", "c = '#'; x = 2"),
                         ("y = x'; z = 'a'", "y = x'; z = 'b'"),
                         ('"a" * b', '"c" * b')]:
            self.assertEqual(pr.file_tier("src/a.jl", lambda: old, lambda: new), "high", new)

    def test_a_quote_between_backticks_hides_no_code(self):
        text = 'a = `echo "`\n"""\nWords.\n"""\nf(x) = {}x\n"""\nWords.\n"""\ng(x) = x\n'
        self.assertEqual(pr.file_tier("src/a.jl", lambda: text.format(1), lambda: text.format(2)), "high")

    def test_the_label_is_raised_and_only_the_maintainer_lowers_it(self):
        self.assertEqual(pr.wanted_tier(None, "medium", None, None), "medium")
        self.assertEqual(pr.wanted_tier("low", "high", None, None), "high")
        self.assertEqual(pr.wanted_tier("high", "low", None, None), "high")
        self.assertEqual(pr.wanted_tier("high", "high", "medium", "low"), "medium")
        self.assertEqual(pr.wanted_tier("medium", "high", "medium", "high"), "high")

    def test_only_words_of_the_maintainer_count(self):
        def comment(body, login=pr.MAINTAINER):
            return {"body": body, "user": {"login": login}, "created_at": "t"}
        self.assertEqual(pr.maintainer_tier([comment("fine\ntier: low")]), ("low", "t"))
        for c in [comment("🤖 done\ntier: low"), comment("<!-- x -->\n🤖\ntier: low"), comment("tier: low", "someone"),
                  comment("make it tier: low?"), comment(pr.HEADING + "\ntier: low")]:
            self.assertIsNone(pr.maintainer_tier([c]))


class Rounds(unittest.TestCase):
    def test_low_needs_none(self):
        self.assertIsNone(step("low", []))

    def test_first_reviews_the_whole_change(self):
        self.assertIn("whole change", step("medium", []))
        self.assertIn("reviewed ccccccc medium", step("medium", []))

    def test_done(self):
        self.assertIsNone(step("medium", [review(1)]))

    def test_a_later_commit_needs_a_review(self):      # pull request 106
        self.assertIn("bbbbbbb (src/eos.jl)", step("medium", [review(1)], DUE, True))
        self.assertIn("bbbbbbb", step("high", [review(1, "high"), review(2, "high", pr.CLOSING)], DUE, True))

    def test_findings_are_fixed_first(self):
        self.assertIn("Fix the 2", step("medium", [review(1, blocking=2)]))
        self.assertIn("/code-review medium aaaaaaa..HEAD", step("medium", [review(1, blocking=2)], DUE, True))
        self.assertIsNone(step("medium", [review(1, blocking=2)], [], True))

    def test_a_review_below_the_tier_does_not_count(self):
        self.assertIn("whole change", step("high", [review(1, "medium")]))
        self.assertIsNone(step("medium", [review(1, "high")]))

    def test_no_fourth_round(self):
        three = [review(1), review(2, covers=pr.SINCE), review(3, covers=pr.SINCE, blocking=1)]
        self.assertIn("3 rounds", step("medium", three, DUE, True))
        self.assertIn("/code-review", step("medium", [*three, review(4, covers=pr.SINCE, new_series=True)], DUE, True))
        skip = pr.parse_record("review/skip", "the suite covers it", "4", "b" * 40)
        self.assertIsNone(step("medium", [*three, skip]))

    def test_high_needs_a_closing_review_which_starts_a_series(self):
        first = [review(1, "high"), review(2, "high", pr.SINCE), review(3, "high", pr.SINCE)]
        self.assertIn("Closing review", step("high", first))
        closed = [*first, review(4, "high", pr.CLOSING)]
        self.assertIsNone(step("high", closed))
        self.assertIn("/code-review high", step("high", closed, DUE, True))

    def test_records_that_are_not_ours(self):
        for c, d in [("build", "ok"), ("review/x", "medium, whole change, 0 blocking"), ("review/1", None),
                     ("review/1", "medium"), ("review/1", "huge, whole change, 0 blocking")]:
            self.assertIsNone(pr.parse_record(c, d, "", ""))


class Label(unittest.TestCase):
    def label(self, tier, records, due=(), moved=False):
        return pr.review_label({"tier": tier, "records": records, "due": list(due), "moved": moved, "number": 7, "head": "c" * 40})

    def test_none_before_the_first_review(self):
        self.assertIsNone(self.label("medium", []))
        self.assertIsNone(self.label("low", []))

    def test_the_number_while_something_is_due(self):
        self.assertEqual(self.label("medium", [review(1, blocking=2)]), "review: 1")
        self.assertEqual(self.label("medium", [review(1), review(2, covers=pr.SINCE)], DUE, True), "review: 2")
        self.assertEqual(self.label("high", [review(1, "high")]), "review: 1")       # the closing review

    def test_done(self):
        self.assertEqual(self.label("medium", [review(1)]), "review: done")
        self.assertEqual(self.label("high", [review(1, "high"), review(2, "high", pr.CLOSING)]), "review: done")


class Comment(unittest.TestCase):
    def test_new_then_updated(self):
        new = pr.update_comment(None, [], False, "a" * 40)
        self.assertIn(pr.TODO, new)
        self.assertIsNotNone(pr.comment_step("medium", new))
        mine = new.replace(pr.TODO, r"none \1")
        ready = pr.update_comment(mine, [review(1)], True, "c" * 40)
        self.assertTrue(ready.startswith("## 🤖 Status: READY, at ccccccc\n"))
        self.assertIn("| 1 | aaaaaaa | medium | whole change | 0 |", ready)
        self.assertIn(r"**Not verified:** none \1", ready)
        self.assertEqual(pr.update_comment(ready, [review(1)], True, "c" * 40), ready)
        self.assertIsNone(pr.comment_step("medium", ready))

    def test_one_written_by_hand_gets_the_table(self):
        out = pr.update_comment("## 🤖 Status: READY, at 1\r\n\r\n**Review:** x", [review(1)], False, "c" * 40)
        self.assertEqual(out.count(pr.BEGIN), 1)
        self.assertTrue(out.endswith("**Review:** x"))


    def test_a_local_pass_is_out_of_date_after_a_push(self):
        head, old = "c" * 40, "a" * 40
        one = pr.update_comment(None, [], False, old, [(old, "1", "Julia 1.13.5: suite 9")])
        self.assertIn("**Local pass:** `test/pre-pr.sh` at aaaaaaa: Julia 1.13.5: suite 9\n" + pr.END, one)
        two = pr.update_comment(one, [review(1)], False, head, [(old, "1", "x")])
        self.assertIn("**Local pass:** OUT OF DATE, not on the head: `test/pre-pr.sh` at aaaaaaa: x", two)
        self.assertEqual(two.count("**Local pass:**"), 1)
        # the head's own pass is shown, even when an older commit's run ended later
        self.assertIn("at ccccccc: y", pr.update_comment(two, [], False, head, [(head, "1", "y"), (old, "2", "x")]))

    def test_no_local_pass_no_line(self):
        self.assertNotIn("Local pass", pr.update_comment(None, [review(1)], True, "c" * 40))


class Passed(unittest.TestCase):
    """`test/pr.py passed` on a pull request that is ready, at a head that its comment does not name yet."""

    def run_it(self, commit, behind=0, what="Julia 1.13.5: suite 9"):
        head, calls = "c" * 40, []
        body = pr.update_comment(None, [review(1)], True, "a" * 40)
        p = pr.Pull.__new__(pr.Pull)
        p.repo, p.number, p.head, p.draft, p.labels = "o/r", 7, head, False, []
        p.pr = {"base": {"ref": "main"}}
        p.comments = [{"id": 5, "body": body, "html_url": "u"}]
        p.commits, p.records, p.passes = [{"oid": head}], [review(1)], []
        p.load = lambda: None

        def gh(*args, data=None, **kw):
            calls.append((args, data and json.loads(data)))
            return json.dumps({"n": behind, "base": "e" * 40} if "compare" in args[1] else {"id": 5, "body": "", "html_url": "u"})
        with mock.patch.object(pr, "gh", gh), mock.patch.object(pr, "own_pull", lambda at_head: p), \
                mock.patch.object(pr, "git", lambda *a: commit), mock.patch("builtins.print"):
            pr.cmd_passed(argparse.Namespace(commit=commit, what=what))
        return body, calls

    def test_it_writes_the_record_and_the_line_and_nothing_else(self):
        body, calls = self.run_it("c" * 40)
        self.assertEqual([a[1] for a, _ in calls], ["repos/o/r/compare/main..." + "c" * 40, "repos/o/r/statuses/" + "c" * 40,
                                                    "repos/o/r/issues/comments/5"])
        self.assertEqual(calls[1][1], {"state": "success", "context": pr.LOCAL,
                                       "description": "Julia 1.13.5: suite 9; has main at eeeeeee"})
        new = calls[2][1]["body"]
        self.assertEqual(new.split("\n")[0], body.split("\n")[0])        # READY is not judged again
        self.assertIn("at ccccccc: Julia 1.13.5: suite 9; has main at eeeeeee", new)

    def test_a_branch_behind_main_says_so(self):
        self.assertIn("; 3 commit(s) behind main", self.run_it("c" * 40, behind=3)[1][1][1]["description"])

    def test_it_refuses_a_commit_that_is_not_pushed_and_a_long_text(self):
        for kw in [{"commit": "d" * 40}, {"commit": "c" * 40, "what": "x" * 140}]:
            with self.assertRaises(SystemExit):
                self.run_it(**kw)


class Verdict(unittest.TestCase):
    def test_ci_has_finished(self):
        def checks(**buckets):
            return [{"name": k, "bucket": v} for k, v in buckets.items()]
        self.assertFalse(pr.ci_finished([]))
        self.assertFalse(pr.ci_finished(checks(readiness="pass")))
        self.assertFalse(pr.ci_finished([{"name": n, "bucket": "pass"} for n in ("review/skip", pr.LOCAL)]))
        self.assertFalse(pr.ci_finished(checks(lint="pass", build="pending")))
        self.assertTrue(pr.ci_finished(checks(readiness="pending", lint="pass", deploy="skipping")))

    def test_states(self):
        facts = {"tier": "medium", "records": [], "due": [], "moved": True, "comment": "x", "number": 7, "head": "c" * 40}
        state, text = pr.ci_verdict(pr.MAINTAINER, facts)
        self.assertEqual(state, "pending")
        self.assertLessEqual(len(text), 140)
        self.assertEqual(pr.ci_verdict("dependabot[bot]", facts)[0], "success")
        self.assertEqual(pr.ci_verdict(pr.MAINTAINER, dict(facts, records=[review(1)]))[0], "success")


class Draft(unittest.TestCase):
    """A pull request leaves draft early, and `readiness` alone holds its merge."""

    def run_it(self, command, draft, records=(), conflicts=False):
        """Run a command on a pull request with a filled-in comment; the calls of `gh`, the heading and the output."""
        calls, said = [], []
        p = pr.Pull.__new__(pr.Pull)
        p.repo, p.number, p.head, p.draft, p.labels, p.checks = "o/r", 7, "c" * 40, draft, [], []
        p.records, p.passes, p.author = list(records), [], pr.MAINTAINER
        p.comments = [{"id": 5, "body": pr.HEADING + ": x\nmine", "html_url": "u"}]
        p.facts = lambda: {"tier": "medium", "records": p.records, "due": [], "moved": False, "comment": p.status_comment()["body"],
                           "number": 7, "head": p.head, "conflicts": conflicts}

        def gh(*args, data=None, **kw):
            calls.append(args)
            return json.dumps({"id": 5, "body": json.loads(data)["body"], "html_url": "u"} if "comments" in args[1] else {})
        with mock.patch.object(pr, "gh", gh), mock.patch.object(pr, "own_pull", lambda: p), \
                mock.patch.object(pr, "git", lambda *a: ""), mock.patch("builtins.print", said.append):
            command(argparse.Namespace(number=None))
        return [c[:2] for c in calls if c[0] == "pr"], p.comments[0]["body"].split("\n")[0], "\n".join(said)

    def test_it_opens_before_its_review(self):
        calls, heading, _ = self.run_it(pr.cmd_ready, True)
        self.assertEqual(calls, [("pr", "ready")])
        self.assertIn("WORK IN PROGRESS", heading)

    def test_next_leaves_draft_and_auto_merge_alone(self):
        calls, heading, said = self.run_it(pr.cmd_next, False)      # a review is due
        self.assertEqual(calls, [])
        self.assertIn("WORK IN PROGRESS", heading)
        self.assertIn("NEXT: Review the whole change", said)

    def test_next_asks_first_to_open_a_draft(self):
        for records in ([], [review(1)]):
            self.assertIn("NEXT: Open it for the maintainer", self.run_it(pr.cmd_next, True, records)[2])

    def test_ready_once_nothing_is_due(self):
        for command in (pr.cmd_next, pr.cmd_ready):
            self.assertIn("READY, at ccccccc", self.run_it(command, False, [review(1)])[1])

    def test_a_conflict_keeps_it_a_draft(self):
        with self.assertRaises(SystemExit):
            self.run_it(pr.cmd_ready, True, conflicts=True)


class Workflow(unittest.TestCase):
    """The session and the workflow write to a pull request at the same time."""

    def pull(self, labels):
        p = pr.Pull.__new__(pr.Pull)
        p.repo, p.number, p.labels = "o/r", 7, labels
        p.head, p.author, p.pr = "c" * 40, pr.MAINTAINER, {"state": "open"}
        return p

    def sync(self, error, labels=("tier: medium", "review: 1")):
        """Bring `labels` to `review: done` where the removal of one fails with `error`; the calls made."""
        calls = []

        def run(args, **kw):
            calls.append(args)
            failed = "DELETE" in args
            return subprocess.CompletedProcess(args, int(failed), "[]", error if failed else "")
        with mock.patch.object(pr.subprocess, "run", run), mock.patch("builtins.print"):
            self.pull(list(labels)).sync_labels({"tier": "medium", "records": [review(2)], "due": [], "moved": False,
                                                 "number": 7, "head": "c" * 40})
        return calls

    def test_a_label_that_is_gone_already(self):
        removed, added = self.sync("gh: Label does not exist (HTTP 404)")
        self.assertIn("repos/o/r/issues/7/labels/review:%201", removed)
        self.assertIn("repos/o/r/issues/7/labels", added)

    def test_labels_that_are_right_stay(self):
        self.assertEqual(self.sync("", ["tier: medium", "review: done", "bug"]), [])

    def test_another_error_is_not_hidden(self):
        with self.assertRaises(SystemExit):
            self.sync("gh: Resource not accessible by integration (HTTP 403)")

    def test_ci_writes_the_status_before_the_labels_and_corrects_both(self):
        done, due = [], [True, False, False]     # a review is recorded after the first read
        p = self.pull([])
        p.facts = lambda everything: {"tier": "medium", "records": [] if due.pop(0) else [review(1)], "due": [],
                                      "moved": False, "comment": "x", "number": 7, "head": p.head}
        p.set_status = lambda sha, context, state, text: done.append(state)
        p.sync_labels = lambda facts: done.append("labels")
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"issue": {"number": 7}}, f)
            f.flush()
            with mock.patch.dict(os.environ, GITHUB_REPOSITORY="o/r", GITHUB_EVENT_PATH=f.name), \
                    mock.patch.object(pr, "Pull", lambda repo, n: p), mock.patch("builtins.print"):
                pr.cmd_ci(None)
        self.assertEqual(done, ["pending", "labels", "success", "labels", "labels"])


if __name__ == "__main__":
    unittest.main()
