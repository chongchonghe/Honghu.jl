---
applyTo: "docs/**/*.md,README.md"
excludeAgent: "cloud-agent"
---

# Reviewing a Honghu docs page

A docs page is a claim about the code; review it as one.

- Check each equation, parameter, default, keyword argument and function name on the page against the source in `src/` at the head commit. Quote the sentence and the line of code that disagree.
- A test problem's page gives exact initial and boundary conditions and run parameters, so another code could set it up from the page alone. Check them against the problem's setup in `src/problems/` and `docs/make_figures.jl`.
- Every figure and number on a page comes from `docs/make_figures.jl`. A number that no target there produces is a finding.
- A results table shows the scheme that fails beside the one that works, as rows of the same table.
- Code blocks a reader runs are self-contained, `using Honghu` included.
- Boris labels are exactly "no Boris", "Boris correction" and "adaptive Boris correction".
- The prose states what was chosen and what the test showed; it does not rank Honghu against Quokka or another code.
