---
paths:
  - "Project.toml"
  - "test/*/Project.toml"
  - "src/Honghu.jl"
  - "ext/**"
  - "test/test_quality.jl"
  - "notes/dependencies.md"
---

# Dependencies

Use a package when it earns its place, in the right tier, and measure its cost before letting it into an inner loop (bytes and evaluations per call; `test/test_rootfind.jl` pins what made `Brent` acceptable). `notes/dependencies.md` has the reasoning and the measurements. The tiers, strongest preference first:

| Tier | What goes there | Cost to a user who doesn't use it |
|:---|:---|:---|
| `[weakdeps]` + `ext/` | a feature a user can plausibly not want at all: plotting, IO formats, analysis | nothing |
| `[extras]` / test target, and `test/ka` | anything only the test suite uses | nothing |
| `[deps]` | anything the package itself calls, on any path a user might take | load and precompile time, every run |

- **A dependency required for a code path goes in `[deps]`,** whatever it costs: behind an extension boundary it is untested in most checkouts. One exception, by the maintainer's decision: FFTW, which the default gravity solver needs on the CPU, is loaded by the user (`notes/dependencies.md`); do not move it to `[deps]`.
- **`src/plotting.jl` is the pattern for a weak one:** stubs and docstrings in `src/`, methods in `ext/`, a fallback that names the package to load.
- **Import by name** (`using OrdinaryDiffEq: ODEProblem, ...`): the whole package exports `step!`, as this one does. `test/test_quality.jl` checks this with ExplicitImports, and ambiguities, piracy and `[compat]` entries with Aqua.
