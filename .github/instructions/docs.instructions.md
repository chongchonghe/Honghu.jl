---
applyTo: "docs/**/*.md,README.md"
excludeAgent: "cloud-agent"
---

# Checks for a Honghu docs page

- Each equation, parameter, default, keyword argument and function name on the page agrees with the source in `src/`.
- A test problem's page gives exact initial and boundary conditions and run parameters, enough for another code to set it up from the page alone, and they agree with the problem's setup in `src/problems/` and `docs/make_figures.jl`.
- Every figure and number on a page comes from `docs/make_figures.jl`.
- A results table shows the scheme that fails beside the one that works, as rows of the same table.
- Code blocks a reader runs are self-contained, `using Honghu` included.
- Boris labels are exactly "no Boris", "Boris correction" and "adaptive Boris correction".
- The prose states what was chosen and what the test showed; it does not rank Honghu against Quokka or another code.
