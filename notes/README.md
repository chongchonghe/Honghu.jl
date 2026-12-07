# Development notes

Records of investigations and measurements that stay in the repository but are not pages on the documentation site: what was tried, what it bought, and the scripts that reproduce the numbers. A note that should be on the site belongs in `docs/` instead, listed in the `NOTES` of `docs/make.jl`.

- `performance-findings.md`: single-core optimisation of the cell kernels (vectorisation, subnormals, `StaticRows`, the ARM exception), and the comparison with Athena++. Its scripts are in `performance-experiments/`.
- `dependencies.md`: why each package is in its tier of `Project.toml`, with the measurements behind the decisions (OrdinaryDiffEq, BracketingNonlinearSolve's `Brent`, LinearSolve's `SimpleLUFactorization`, what was written in-tree instead).
- `development-log.md`: how the code began, up to v0.1.0: the original request, the design decisions, the first bugs and verification, and the follow-ups to the release. Frozen; not updated since.
- `handoff-m2-max-benchmark.md`: how to measure Honghu and AthenaK on an M2 Max Mac Studio with the scripts of the M5 Max comparison, and what to add to `docs/performance.md`.
