---
name: steward
description: House rules for the watch of a Honghu pull request (/ship, /steward)
user-invocable: false
disable-model-invocation: true
---

# Watching a Honghu pull request

`CONTRIBUTING.md`, "Pull requests", holds the rules, and `REVIEW.md` those of a review. Read both first, and follow "The routine" (`test/pr.py next`) without asking between steps. The watch goes on after its last step, until the pull request is merged or closed. Where your own defaults differ, these rules win. The watch adds:

- **At each check-in,** merge `main` into the branch, and before each push the branch's remote head: the author pushes too, and their commits are part of the change to review. If a merge changes one of these files, reread it.
- **Report only in the one status comment,** whose heading opens with `## 🤖 Status`. Edit it in place, and create it only if there is none and the tier asks for one. Do not post a review, a check, a push or a readiness report as a comment of its own; the threads of the closing review of the High tier are the one exception.
- **Change the title or the body** only for a serious fault (`REVIEW.md`, "The description and the status comment"), and give the replacement text.
- **Keep it brief:** nothing the description or the threads already say.
