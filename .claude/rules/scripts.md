---
paths:
  - "examples/**"
  - "docs/make_figures.jl"
  - "docs/make_animations.jl"
---

# Scripts and figures

- **A new example** `include`s `examples/common.jl` (flags `--no-plot`, `--outdir=DIR`; positional arguments in `OPTS`), guards its plotting with `PLOTTING`, routes every output path through `outpath`, and ends with `plotting_note()`. Its figures come from `plotstate` / `plotpanels`, not raw Plots calls.
- **Figures are on by default in examples and off in the test suite,** where `--figures` (or `HONGHU_FIGURES=1`) runs `docs/make_figures.jl --outdir=figures` in a subprocess.
- **Each script's header gives its command line.**
