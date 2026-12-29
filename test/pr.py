#!/usr/bin/env python3
"""What does this pull request still need before it is READY?

The rules are those of CONTRIBUTING.md, "Pull requests". This script keeps the count for the
session that works on one, from what GitHub holds and not from what the session remembers:

  test/pr.py next                      what to do next; run it after every step
  test/pr.py reviewed 1a2b3c4 medium -b 2   record a finished review: the head commit that it
                                       read, and the number of its findings that block
  test/pr.py reviewed 1a2b3c4 high -b 0 --closing   ... the closing review of the High tier
  test/pr.py skip "reason"             the commits up to the head need no review of their own
                                       (rules 2 and 3 of "Rounds of review")
  test/pr.py ready                     set the status to READY and leave draft, if nothing is due
  test/pr.py passed 1a2b3c4 "what ran" record a local pass of every check on a commit; test/pre-pr.sh
                                       runs it, and it changes neither the draft nor the labels

`next` also does what needs no judgement: it raises the tier label to what the changed files
ask for, sets the label `review: n` or `review: done`, keeps the heading and the table of reviews of the status
comment, and puts a pull request that is no longer ready back to draft. With a number
(`next 111`) it only reads, for a pull request that is not this checkout's.

A review is recorded as a commit status, `review/1`, `review/2`, ..., on the commit it read.
A push therefore never carries an old review along: the script asks for another as soon as
later commits hold something that needs one. The record is the session's word: it catches a
review that was forgotten, not one that is claimed. A local pass is the commit status
`local/pre-pr.sh`, which GitHub lists beside the checks of CI, on that commit alone.

.github/workflows/readiness.yml runs `test/pr.py ci` from `main`, which sets the labels and the
commit status `readiness`. It needs only Python 3.9 and `gh`.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from urllib.parse import quote

MAINTAINER = "chongchonghe"
TIERS = ("low", "medium", "high")
LEVELS = ("low", "medium", "high", "xhigh", "max")
WHOLE, SINCE, CLOSING = "whole change", "commits since the last review", "closing review"
ROUNDS = 3  # of a series, CONTRIBUTING.md, "Rounds of review"
TODO = "TO FILL IN"
HEADING = "## 🤖 Status"
LOCAL = "local/pre-pr.sh"  # the commit status of a local pass
BEGIN, END = "<!-- reviews: written by test/pr.py -->", "<!-- end of reviews -->"


# --- the tier of a file ------------------------------------------------------------------

# Files of src/ and ext/ that only plot or write output (Medium).
OUTPUT = {"src/plotting.jl", "src/output.jl", "src/compare.jl", "ext/HonghuPlotsExt.jl"}
# Markdown that tells an agent or a contributor what to do: rules, not wording.
RULES = re.compile(r"(^|/)CLAUDE\.md$|^(CONTRIBUTING|REVIEW|RELEASING)\.md$|^\.claude/|^\.github/")


def path_tier(path):
    """The tier of a file whose code changed. It is the least the table of CONTRIBUTING.md
    gives: a tolerance in a test, a default in output code or a number in the docs asks for
    more than a script can see, and the session raises the label itself."""
    if RULES.search(path):
        return "medium"
    if path.endswith(".md") or path == "LICENSE":
        return "low"
    if path.startswith(("src/", "ext/")) and path not in OUTPUT:
        return "high"
    return "medium"


def julia_code(text):
    """Julia source without its comments, docstrings and blank space, to tell a change of the
    code from one of its words. Where it is unsure it keeps the text, so that a change counts."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("#=", i):
            depth, i = 1, i + 2
            while i < n and depth:
                if text.startswith("#=", i):
                    depth, i = depth + 1, i + 2
                elif text.startswith("=#", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
        elif c == "#":
            while i < n and text[i] != "\n":
                i += 1
        elif c in '"`':
            q = 3 * c if text.startswith(3 * c, i) else c
            j = i + len(q)
            while j < n and not text.startswith(q, j):
                j += 2 if text[j] == "\\" else 1
            j = min(n, j + len(q))
            line = text[text.rfind("\n", 0, i) + 1:i]
            # a string that opens at the first column and has no code after it is a docstring
            if c == "`" or line or text[j:j + 1] not in ("", "\n"):
                out.append(text[i:j])
            i = j
        elif c == "'":
            m = re.compile(r"'(\\[^\n]{1,9}?|[^'\\\n])'").match(text, i)
            out.append(m.group() if m else c)
            i = m.end() if m else i + 1
        else:
            out.append(c)
            i += 1
    return "\n".join(s for s in (re.sub(r"\s+", " ", x).strip() for x in "".join(out).split("\n")) if s)


def file_tier(path, old, new):
    """The tier of a changed file; `old()` and `new()` give its two texts."""
    tier = path_tier(path)
    if tier != "low" and path.endswith(".jl") and julia_code(old()) == julia_code(new()):
        return "low"
    return tier


def highest(tiers):
    return max(tiers, key=TIERS.index, default="low")


# --- the rules: what is due ---------------------------------------------------------------

def parse_record(context, description, created, sha):
    """A review or a skip from a commit status, or None."""
    if context == "review/skip":
        return {"kind": "skip", "reason": description, "created": created, "sha": sha}
    m = re.fullmatch(r"review/(\d+)", context)
    d = re.fullmatch(r"(\w+), (.+?), (\d+) blocking(, new series)?", description or "")
    if not m or not d or d[1] not in LEVELS or d[2] not in (WHOLE, SINCE, CLOSING):
        return None
    return {"kind": "review", "n": int(m[1]), "level": d[1], "covers": d[2], "blocking": int(d[3]),
            "new_series": bool(d[4]), "created": created, "sha": sha}


def describe(level, covers, blocking, new_series=False):
    return f"{level}, {covers}, {blocking} blocking" + (", new series" if new_series else "")


def series(tier, records):
    """The reviews of the current series, or None before the first review of the whole change at
    the level of the tier. The closing review starts the second series."""
    reviews = [r for r in records if r["kind"] == "review"]
    enough = [i for i, r in enumerate(reviews)
              if r["covers"] != SINCE and LEVELS.index(r["level"]) >= LEVELS.index(tier)]
    if not enough:
        return None
    starts = [i for i, r in enumerate(reviews) if r["covers"] == CLOSING or r["new_series"]]
    return reviews[max(enough[:1] + starts):]


def review_step(tier, records, due, moved, number, head):
    """What the rounds of review ask for next, or None. `records` are in order of time, `due` the
    commits after the last record that need a review, as (sha, why), and `moved` whether any
    commit came after it; `head` is the commit that a review now would read."""
    if tier == "low":
        return None
    current = series(tier, records)
    if current is None:
        return (f"Review the whole change: `/code-review {tier}`. Then record it: "
                f"`test/pr.py reviewed {head[:7]} {tier} -b <number of findings that block>`.")
    last = records[-1]
    if last["kind"] == "review" and last["blocking"] and not moved:
        return (f"Fix the {last['blocking']} blocking finding(s) of review {last['n']}, commit and push.")
    if due:
        what = "; ".join(f"{sha[:7]} ({why})" for sha, why in due)
        if len(current) >= ROUNDS:
            return (f"This series has had its {ROUNDS} rounds, and these commits have no review: {what}. "
                    "If you are confident in them, name them in the status comment and run "
                    "`test/pr.py skip \"<the checks that would fail if they were wrong>\"`. If not, ask the maintainer.")
        return (f"Review the commits since {last['sha'][:7]}: `/code-review {tier} {last['sha'][:7]}..HEAD`, for {what}. "
                f"Then `test/pr.py reviewed {head[:7]} {tier} -b <n>`. If they only answer a finding, in docs or rules, "
                "read their diff and run `test/pr.py skip \"<reason>\"` instead.")
    if tier == "high" and not any(r["kind"] == "review" and r["covers"] == CLOSING for r in records):
        return (f"Closing review: `/code-review high {number} --include-pre-existing`, post every finding as a thread, "
                f"judge them, then `test/pr.py reviewed {head[:7]} high -b <n> --closing`. If the first review is the only one "
                "that was due, post that one and record it so.")
    return None


def comment_step(tier, body):
    if tier == "low":
        return None
    if body is None:
        return "Create the status comment: `test/pr.py next`, from the checkout of the branch, does it."
    if TODO in body:
        return f"Fill in the status comment, where it says {TODO}: the checks by hand that the tier asks for, and the rest."
    return None


CONFLICT = "Merge `origin/main`: the branch conflicts with it."


def review_due(facts):
    return review_step(facts["tier"], facts["records"], facts["due"], facts["moved"], facts["number"], facts["head"])


def review_label(facts):
    """`review: done` once no review is due and every finding that blocks is fixed, before that
    `review: n` with the number of the last review, and None before the first one."""
    reviews = [r for r in facts["records"] if r["kind"] == "review"]
    if not reviews:
        return None
    return f"review: {reviews[-1]['n']}" if review_due(facts) else "review: done"


def steps(facts):
    """What is still due: the gates of the `readiness` check, and the rest."""
    gate = [review_due(facts),
            comment_step(facts["tier"], facts["comment"])]
    rest = []
    for url in facts.get("unanswered", ()):
        rest.append(f"Answer the review comment {url}")
    for name in facts.get("failed", ()):
        rest.append(f"CI failed or was cancelled: {name}. Fix what the change caused; rerun what it did not, and tell the maintainer.")
    return [s for s in gate if s], rest


def wanted_tier(label, floor, maintainer, floor_after):
    """The tier: the label, raised to what the files ask for. `maintainer` is a tier the
    maintainer set in a comment (or a later label), which holds but for files that only later
    commits touch (`floor_after`)."""
    return highest([maintainer, floor_after]) if maintainer else highest([t for t in (label, floor) if t])


def maintainer_tier(comments):
    """The last `tier: x` line that the maintainer wrote in a comment: (tier, time) or None.
    Sessions post from the same account, and open their comments with 🤖."""
    found = None
    for c in comments:
        text = re.sub(r"<!--.*?-->", "", c["body"], flags=re.S).strip()
        m = re.findall(r"^\s*tier: *(low|medium|high)\s*$", text, flags=re.M)
        if m and c["user"]["login"] == MAINTAINER and not text.startswith("🤖") and not text.startswith(HEADING):
            found = (m[-1], c["created_at"])
    return found


def local_pass(passes, head):
    """The local pass to show, of a list of (commit, time, what ran): one of the head if there is
    any, else the last."""
    return max(passes, key=lambda p: (p[0] == head, p[1]), default=None)


def local_line(shown, head):
    """The line of the status comment on a local pass. One of an older commit says nothing about
    the head, so the line then opens with that."""
    sha, _, what = shown
    return f"**Local pass:** {'' if sha == head else 'OUT OF DATE, not on the head: '}`test/pre-pr.sh` at {sha[:7]}: {what}"


def update_comment(body, records, ready, sha, passes=()):
    """The status comment with its heading, its table of reviews and its line on a local pass
    brought up to date; a new one for `body = None`. `ready = None` leaves the heading as it is.
    The rest belongs to the session."""
    head = f"{HEADING}: {'READY' if ready else 'WORK IN PROGRESS'}, at {sha[:7]}"
    rows = ["| Review | Commit | Level | Covers | Findings that block |", "|:---|:---|:---|:---|---:|"]
    for r in records:
        if r["kind"] == "skip":
            rows.append(f"| none | up to {r['sha'][:7]} | | {r['reason']} | |")
        else:
            rows.append(f"| {r['n']} | {r['sha'][:7]} | {r['level']} | {r['covers']} | {r['blocking']} |")
    shown = local_pass(passes, sha)
    table = "\n".join([BEGIN, *(rows if records else ["No review yet."]),
                       *(["", local_line(shown, sha)] if shown else []), END])
    if body is None:
        return "\n".join([head, "", table, "", f"**Findings:** {TODO}: one line per real finding and its fix, and per dismissed finding and the reason",
                          f"**Checks by hand:** {TODO}", f"**Performance:** {TODO}, or delete this line",
                          f"**Not verified:** {TODO}", f"**For the maintainer:** {TODO}", ""])
    body = body.replace("\r\n", "\n")
    if ready is not None:
        body = re.sub(r"^" + re.escape(HEADING) + r"[^\n]*", lambda _: head, body, count=1)
    if BEGIN in body and END in body:
        return body[:body.index(BEGIN)] + table + body[body.index(END) + len(END):]
    first, _, tail = body.partition("\n")
    return f"{first}\n\n{table}\n{tail}"


# --- GitHub -------------------------------------------------------------------------------

def gh(*args, data=None, ok=(0,), gone_ok=False):
    p = subprocess.run(["gh", *args], input=data, capture_output=True, text=True)
    if p.returncode not in ok and not (gone_ok and "HTTP 404" in p.stderr):
        raise SystemExit(f"gh {' '.join(args)[:200]}\n{p.stderr.strip()}")
    return p.stdout


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


COMMITS = """query($owner:String!,$name:String!,$n:Int!,$after:String){repository(owner:$owner,name:$name){
pullRequest(number:$n){commits(first:100,after:$after){pageInfo{hasNextPage endCursor} nodes{commit{
oid committedDate parents{totalCount} status{contexts{context description createdAt}}}}}}}}"""
THREADS = """query($owner:String!,$name:String!,$n:Int!){repository(owner:$owner,name:$name){pullRequest(number:$n){
reviewThreads(first:100){nodes{isResolved comments(last:1){totalCount nodes{body url}}}}}}}"""


class Pull:
    def __init__(self, repo, number):
        self.repo, self.number = repo, number
        self.pr = self.api(f"pulls/{number}")
        self.head, self.draft = self.pr["head"]["sha"], self.pr["draft"]
        self.labels = [x["name"] for x in self.pr["labels"]]
        self.author = self.pr["user"]["login"]
        self.comments = self.pages(f"issues/{number}/comments")
        self._files = {}

    def api(self, path, *args, **kw):
        out = gh("api", f"repos/{self.repo}/{path}", *args, **kw)
        return json.loads(out) if out.strip() else None

    def pages(self, path):
        # --paginate prints one array after the other; --slurp puts them in one
        return [x for page in self.api(f"{path}?per_page=100", "--paginate", "--slurp") for x in page]

    def graphql(self, query, after=None):
        owner, name = self.repo.split("/")
        args = ["-f", f"query={query}", "-f", f"owner={owner}", "-f", f"name={name}", "-F", f"n={self.number}"]
        out = json.loads(gh("api", "graphql", *args, *(["-f", f"after={after}"] if after else [])))
        return out["data"]["repository"]["pullRequest"]

    def load(self):
        self.commits, after = [], None
        while True:
            page = self.graphql(COMMITS, after)["commits"]
            self.commits += [x["commit"] for x in page["nodes"]]
            if not page["pageInfo"]["hasNextPage"]:
                break
            after = page["pageInfo"]["endCursor"]
        records = [parse_record(s["context"], s["description"], s["createdAt"], c["oid"])
                   for c in self.commits for s in (c["status"] or {"contexts": []})["contexts"]]
        self.records = sorted((r for r in records if r), key=lambda r: r["created"])
        self.passes = [(c["oid"], s["createdAt"], s["description"]) for c in self.commits
                       for s in (c["status"] or {"contexts": []})["contexts"] if s["context"] == LOCAL]
        self.files = self.pages(f"pulls/{self.number}/files")
        self.base = self.api(f"compare/{self.pr['base']['sha']}...{self.head}", "-q", "{sha: .merge_base_commit.sha}")["sha"]

    def text(self, path, sha):
        key = path, sha
        if key not in self._files:
            p = subprocess.run(["gh", "api", f"repos/{self.repo}/contents/{quote(path)}?ref={sha}",
                                "-H", "Accept: application/vnd.github.raw+json"], capture_output=True)
            if p.returncode and b"404" not in p.stderr:
                raise SystemExit(p.stderr.decode(errors="replace"))
            self._files[key] = "" if p.returncode else p.stdout.decode("utf-8", "replace")
        return self._files[key]

    def tier_of(self, f, old, new):
        """The tier of an entry of a list of changed files, between two commits."""
        before = f.get("previous_filename", f["filename"])
        t = file_tier(f["filename"], lambda: self.text(before, old), lambda: self.text(f["filename"], new))
        return highest([t, path_tier(before)]) if before != f["filename"] else t

    def commit_files(self, sha):
        """A commit's first parent and its changed files (against it)."""
        pages = self.api(f"commits/{sha}?per_page=100", "--paginate", "--slurp")
        return pages[0]["parents"][0]["sha"], [f for p in pages for f in p.get("files") or []]

    def due(self):
        """The commits after the last record that need a review, as (sha, why)."""
        self.moved, out = True, []
        if self.records:
            since = self.records[-1]["sha"]
            new = {c["sha"] for p in self.api(f"compare/{since}...{self.head}?per_page=100", "--paginate", "--slurp")
                   for c in p["commits"]}
            self.moved = since != self.head
        else:
            return out      # the whole change is due
        ours = {f["filename"] for f in self.files if path_tier(f["filename"]) != "low"}
        for c in self.commits:
            if c["oid"] not in new:
                continue
            parent, files = self.commit_files(c["oid"])
            if c["parents"]["totalCount"] > 1:
                # A merge of main: what it brought in had its review; what both sides changed has not.
                both = sorted(f["filename"] for f in files if f["filename"] in ours)
                if both:
                    out.append((c["oid"], "a merge that changes " + short(both)))
                continue
            hit = [f["filename"] for f in files if self.tier_of(f, parent, c["oid"]) != "low"]
            if hit:
                out.append((c["oid"], short(hit)))
        return out

    def tier(self):
        label = next((x[6:] for x in self.labels if x.startswith("tier: ") and x[6:] in TIERS), None)
        floor = highest(self.tier_of(f, self.base, self.head) for f in self.files)
        said = maintainer_tier(self.comments)
        if not said:
            return wanted_tier(label, floor, None, None)
        tier, when = said
        for e in self.pages(f"issues/{self.number}/events"):
            name = (e.get("label") or {}).get("name", "")
            if e["event"] == "labeled" and name.startswith("tier: ") and e["created_at"] > when:
                tier = name[6:]
        early, late = set(), {}
        for c in self.commits:
            if c["parents"]["totalCount"] > 1:
                continue
            _, files = self.commit_files(c["oid"])
            for f in files:
                if c["committedDate"] <= when:
                    early.add(f["filename"])
                else:
                    late[f["filename"]] = True
        after = highest(self.tier_of(f, self.base, self.head) for f in self.files
                        if f["filename"] in late and f["filename"] not in early)
        return wanted_tier(label, floor, tier, after)

    def status_comment(self):
        return next((c for c in self.comments if c["body"].startswith(HEADING)), None)

    def facts(self, everything=True):
        self.load()
        comment = self.status_comment()
        facts = {"number": self.number, "head": self.head, "tier": self.tier(), "records": self.records, "due": self.due(),
                 "moved": self.moved, "comment": comment and comment["body"]}
        if everything:
            facts["conflicts"] = self.pr["mergeable"] is False
            facts["unanswered"] = [
                t["comments"]["nodes"][0]["url"] for t in self.graphql(THREADS)["reviewThreads"]["nodes"]
                if not t["isResolved"] and not (t["comments"]["totalCount"] > 1 and t["comments"]["nodes"][0]["body"].lstrip().startswith("🤖"))]
            out = gh("pr", "checks", str(self.number), "-R", self.repo, "--json", "name,bucket", ok=(0, 1, 8))
            self.checks = json.loads(out or "[]")
            facts["failed"] = [c["name"] for c in self.checks if c["bucket"] in ("fail", "cancel")]
        return facts

    # what needs no judgement

    def sync_labels(self, facts):
        want = {f"tier: {facts['tier']}", review_label(facts)} - {None}
        have = {x for x in self.labels if re.fullmatch(r"tier: \w+|review: (\d+|done)", x)}
        for name in sorted(have - want):
            # The session and the workflow both do this after a review, so it may be gone already.
            gh("api", "-X", "DELETE", f"repos/{self.repo}/issues/{self.number}/labels/{name.replace(' ', '%20')}",
               gone_ok=True)
        if want - have:
            self.api(f"issues/{self.number}/labels", "--input", "-", data=json.dumps({"labels": sorted(want - have)}))
            for name in sorted(want - have):
                print(f"label: {name}")

    def sync_comment(self, tier, ready):
        old = self.status_comment()
        if tier == "low" and not old:
            return
        body = update_comment(old and old["body"], self.records, ready, self.head, self.passes)
        if old and old["body"].replace("\r\n", "\n") == body:
            return
        path = f"issues/comments/{old['id']}" if old else f"issues/{self.number}/comments"
        new = self.api(path, "-X", "PATCH" if old else "POST", "--input", "-", data=json.dumps({"body": body}))
        self.comments = [c for c in self.comments if c is not old] + [new]
        print(f"status comment: {new['html_url']}")

    def set_status(self, sha, context, state, description):
        self.api(f"statuses/{sha}", "--input", "-",
                 data=json.dumps({"state": state, "context": context, "description": description}))


def short(names, most=3):
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


# --- the commands -------------------------------------------------------------------------

def this_repo():
    return os.environ.get("GITHUB_REPOSITORY") or json.loads(gh("repo", "view", "--json", "nameWithOwner"))["nameWithOwner"]


def own_pull(at_head=True):
    """The pull request of the checked-out branch, whose head must be what is checked out."""
    out = json.loads(gh("pr", "view", "--json", "number,state"))
    if out["state"] != "OPEN":
        raise SystemExit(f"pull request {out['number']} is {out['state'].lower()}")
    pull = Pull(this_repo(), out["number"])
    here = git("rev-parse", "HEAD")
    if at_head and here != pull.head:
        raise SystemExit(f"the checkout is at {here[:7]} and the pull request at {pull.head[:7]}: push, or merge the remote branch, first")
    return pull


def ci_finished(checks):
    """Whether CI has run: right after a push no check is listed yet. The records of reviews and
    of a local pass are listed too, and are not CI."""
    buckets = [c["bucket"] for c in checks if c["name"] != "readiness" and not c["name"].startswith(("review/", "local/"))]
    return bool(buckets) and "pending" not in buckets


def cmd_next(args):
    pull = Pull(this_repo(), args.number) if args.number else own_pull()
    facts = pull.facts()
    if not args.number:
        if git("status", "--porcelain", "--untracked-files=no"):
            print("note: the checkout has changes that are not committed")
        pull.sync_labels(facts)
        before = steps(facts)[0]
        # READY is said by `ready` alone; `next` keeps it while nothing is due
        pull.sync_comment(facts["tier"], not pull.draft and not before)
        c = pull.status_comment()
        facts["comment"] = c and c["body"]
        if before and not pull.draft:
            gh("pr", "merge", str(pull.number), "-R", pull.repo, "--disable-auto", ok=(0, 1))
            gh("pr", "ready", str(pull.number), "-R", pull.repo, "--undo")
            pull.draft = True
            print("back to draft: it is no longer ready")
    gate, rest = steps(facts)
    print(f"pull request {pull.number} at {pull.head[:7]}, tier {facts['tier']}, "
          f"{sum(r['kind'] == 'review' for r in pull.records)} review(s), {'draft' if pull.draft else 'not a draft'}")
    todo = gate + rest
    if facts["conflicts"]:      # before a review, which the merge would outdate
        todo.insert(0, CONFLICT)
    if todo:
        print(f"NEXT: {todo[0]}")
        for s in todo[1:]:
            print(f"then: {s}")
    elif pull.draft:
        print("NEXT: Check that the title and the body agree with the code and that every check by hand still "
              "stands on this head. Then `test/pr.py ready`, unless you were told to keep it a draft.")
    elif not ci_finished(pull.checks):
        print(f"READY. NEXT: wait for CI in the background, `gh pr checks {pull.number} --watch`, then run this again.")
    else:
        print("READY, and CI has passed. NEXT: report to the maintainer, who merges.")


def cmd_reviewed(args):
    pull = own_pull(at_head=False)      # the fixes may be there already
    pull.load()
    reviews = [r for r in pull.records if r["kind"] == "review"]
    if args.amend:
        if not reviews:
            raise SystemExit("there is no review to correct")
        n, sha = reviews[-1]["n"], reviews[-1]["sha"]
        reviews = reviews[:-1]
    else:
        n = max((r["n"] for r in reviews), default=0) + 1
        sha = git("rev-parse", "--verify", "--quiet", args.commit + "^{commit}")
        if sha not in [c["oid"] for c in pull.commits]:
            raise SystemExit(f"{args.commit} is not a commit of pull request {pull.number} on GitHub")
    tier = pull.tier()
    covers = CLOSING if args.closing else WHOLE if args.whole or series(tier, reviews) is None else SINCE
    pull.set_status(sha, f"review/{n}", "success", describe(args.level, covers, args.blocking, args.new_series))
    print(f"review {n} of {sha[:7]}: {describe(args.level, covers, args.blocking, args.new_series)}")
    again(args, pull)


def cmd_skip(args):
    if len(args.reason) > 140:
        raise SystemExit("a commit status holds 140 characters: shorten the reason")
    pull = own_pull()
    pull.set_status(pull.head, "review/skip", "success", args.reason)
    print(f"no review needed up to {pull.head[:7]}: {args.reason}")
    again(args, pull)


def cmd_passed(args):
    """Only the record and its line: a run that ends in the background must not put a pull
    request back to draft, or turn off its auto-merge, as `next` may."""
    pull = own_pull(at_head=False)      # a later commit may be there already
    pull.load()
    sha = git("rev-parse", "--verify", "--quiet", args.commit + "^{commit}")
    if sha not in [c["oid"] for c in pull.commits]:
        raise SystemExit(f"{args.commit} is not a commit of pull request {pull.number} on GitHub: push it first")
    base = pull.pr["base"]["ref"]
    behind = pull.api(f"compare/{base}...{sha}", "-q", "{n: .behind_by, base: .base_commit.sha}")
    what = f"{args.what}; " + (f"{behind['n']} commit(s) behind {base}" if behind["n"] else f"has {base} at {behind['base'][:7]}")
    if len(what) > 140:
        raise SystemExit(f"a commit status holds 140 characters, and this has {len(what)}: {what}")
    pull.set_status(sha, LOCAL, "success", what)
    print(f"recorded a local pass of {sha[:7]} on pull request {pull.number}: {what}")
    # the new record last, as GitHub may not list it yet; "~" sorts after any time
    pull.passes = [p for p in pull.passes if p[0] != sha] + [(sha, "~", what)]
    if pull.status_comment():
        pull.sync_comment(None, None)


def again(args, pull):
    """`next` after a record, unless the fixes wait to be pushed: it would refuse, and the record
    would look as if it had failed."""
    if git("rev-parse", "HEAD") != pull.head:
        print("NEXT: Push, then run `test/pr.py next`.")
        return
    args.number = None
    cmd_next(args)


def cmd_ready(args):
    pull = own_pull()
    facts = pull.facts()
    gate, rest = steps(facts)
    if facts["conflicts"]:
        rest.insert(0, CONFLICT)
    if gate or rest:
        print("NOT READY")
        for s in gate + rest:
            print(f"due: {s}")
        sys.exit(1)
    pull.sync_labels(facts)
    pull.sync_comment(facts["tier"], True)
    if pull.draft:
        gh("pr", "ready", str(pull.number), "-R", pull.repo)
    print(f"READY at {pull.head[:7]}. NEXT: wait for CI in the background, `gh pr checks {pull.number} --watch`, "
          "then `test/pr.py next`.")


def ci_verdict(author, facts):
    """The state and the text of the `readiness` status."""
    if author != MAINTAINER:
        return "success", "from outside: the maintainer decides which reviews it needs"
    gate, _ = steps(facts)
    if gate:
        text = re.sub(r"`", "", gate[0])
        return "pending", text if len(text) <= 140 else text[:137] + "..."
    n = sum(r["kind"] == "review" for r in facts["records"])
    return "success", f"tier {facts['tier']}, {n} review(s), nothing due"


def cmd_ci(args):
    repo = this_repo()
    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as f:
        event = json.load(f)
    if "pull_request" in event:
        numbers = [event["pull_request"]["number"]]
    elif "issue" in event:
        numbers = [event["issue"]["number"]]
    else:
        pulls = json.loads(gh("api", f"repos/{repo}/commits/{event['sha']}/pulls"))
        numbers = [p["number"] for p in pulls if p["state"] == "open"]
    for n in numbers:
        # Two runs can overlap, and the one that read the older state may write last. So each
        # reads again after it wrote, until what it wrote is still true.
        written = None
        for _ in range(5):
            pull = Pull(repo, n)
            if pull.pr["state"] != "open":
                break
            facts = pull.facts(everything=False)
            answer = pull.head, *ci_verdict(pull.author, facts)
            # The status first, which holds the merge; the labels only show it.
            if answer != written:
                pull.set_status(pull.head, "readiness", *answer[1:])
                print(f"{n} at {pull.head[:7]}: {answer[1]}: {answer[2]}")
            if pull.author == MAINTAINER:
                pull.sync_labels(facts)
            if answer == written:
                break
            written = answer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("next", help="what to do next")
    s.add_argument("number", nargs="?", type=int, help="another pull request, only read")
    s.set_defaults(run=cmd_next)
    s = sub.add_parser("reviewed", help="record a review")
    s.add_argument("commit", help="the head commit that the review read, not that of its fixes")
    s.add_argument("level", choices=LEVELS)
    s.add_argument("-b", "--blocking", type=int, required=True, help="the findings that block")
    s.add_argument("--closing", action="store_true", help="the closing review of the High tier")
    s.add_argument("--whole", action="store_true", help="it read the whole change again")
    s.add_argument("--new-series", action="store_true", help='the maintainer said "go on" after a third round')
    s.add_argument("--amend", action="store_true", help="correct the record of the last review")
    s.set_defaults(run=cmd_reviewed)
    s = sub.add_parser("skip", help="the commits up to the head need no review")
    s.add_argument("reason")
    s.set_defaults(run=cmd_skip)
    s = sub.add_parser("passed", help="record a local pass, for test/pre-pr.sh")
    s.add_argument("commit")
    s.add_argument("what", help="what ran, in a few words")
    s.set_defaults(run=cmd_passed)
    sub.add_parser("ready", help="leave draft, if nothing is due").set_defaults(run=cmd_ready)
    sub.add_parser("ci", help="for the workflow").set_defaults(run=cmd_ci)
    args = p.parse_args()
    if getattr(args, "blocking", 0) < 0:
        p.error("-b takes 0 or more")
    args.run(args)


if __name__ == "__main__":
    main()
