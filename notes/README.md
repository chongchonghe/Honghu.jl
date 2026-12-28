# Development notes

Records of investigations and measurements that stay in the repository but are not pages on the documentation site: what was tried, what it bought, and the scripts that reproduce the numbers. A note that should be on the site belongs in `docs/` instead, listed in the `NOTES` of `docs/make.jl`.

- `performance-findings.md`: single-core optimisation of the cell kernels (vectorisation, subnormals, `StaticRows`, the ARM exception), and the comparison with Athena++. Its scripts are in `performance-experiments/`.
- `dependencies.md`: why each package is in its tier of `Project.toml`, with the measurements behind the decisions (OrdinaryDiffEq, BracketingNonlinearSolve's `Brent`, LinearSolve's `SimpleLUFactorization`, what was written in-tree instead).
- `development-log.md`: how the code began, up to v0.1.0: the original request, the design decisions, the first bugs and verification, and the follow-ups to the release. Frozen; not updated since.
- `cfl-sweep/`: the scripts behind the default Courant number of 0.3 per active direction: the error and the stability of waves against it in 1D, 2D and 3D (`dimension.jl`, `stability.jl`, `axis.jl`, `axis_mhd.jl`, `periods.jl`), whether round-off grows in a strong blast (`twins.jl`: not at any Courant number up to 0.9 without cooling; with a runaway cooling, at 0.4 too), the problems of `Problems` (`problems.jl`), and the supernova remnant (`remnant.jl`, and Quokka's step rule in `quokka_rule.jl`).
