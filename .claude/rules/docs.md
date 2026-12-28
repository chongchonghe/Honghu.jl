---
paths:
  - "docs/**"
  - "README.md"
---

# Documentation

`docs/documentation.md` explains the site and how to update each kind of page; follow its section for the page you edit ("Which page a text goes in", "A physics module", "A test problem", "What fails the build"). What it does not say, or what is most often missed:

- **Only the full build checks links and anchors:** `test/ci.sh --docs-only` ends with "every link and anchor resolves". It builds in a copy on the local disk, because Quarto hangs on a network file system; `julia --project=. docs/make.jl` builds in place and leaves the site in `docs/_site`, for a checkout on a local disk. `--generate-only` rewrites the git-ignored `docs/index.qmd` and the reference pages, for a quick `quarto preview docs`.
- **A `[`name`](@ref)` to an undocumented name needs the docstring written,** not the brackets removed. A new source file with docstrings needs a line in `PAGES` of `docs/make.jl`.
- **Every code block a reader runs is self-contained,** `using Honghu` included.
- **A new topic is a section of an existing page.** Published pages keep their file names, because their URLs are cited. The README is a short front page.
- **Every figure and number comes from `docs/make_figures.jl`,** the front page's GIFs from `docs/make_animations.jl`. Only running these redraws `docs/figures/`; the suite's `--figures` writes to `figures/`.
- **A results table shows the scheme that fails beside the one that works,** as rows of the same table made by the same target.
- **Boris labels** are exactly "no Boris", "Boris correction" (`GlobalBoris`) and "adaptive Boris correction" (`AdaptiveBoris`): the Boris correction is an approximation, so its absence is not "no correction".
- **State the evidence, not a ranking:** what was chosen and what the test showed, never that Honghu is "ahead of" Quokka.
- **`notes/` holds development records off the site.** A record meant for the site goes in `docs/` and under "Notes" in `SECTIONS`. Notes has one page and is a plain navbar link, so a second page also needs a Notes sidebar in `docs/_quarto.yml`.
