# CLAUDE.md

Honghu is a 3D radiation-magnetohydrodynamics code in pure Julia: a method-of-lines Euler and constrained-transport MHD solver, two-moment (M1) radiation, and modules for self-gravity, particles, sinks, supernovae, photoionization chemistry and cooling. `docs/overview.md` describes the methods.

Honghu works at the frontier of numerical methods: each part of the scheme takes the algorithm, the design and the performance that the evidence supports. New methods are developed here first (the adaptive RSLA, the adaptive Boris correction).

## Where the rules are

Claude Code loads a nested `CLAUDE.md` or a rule file when you open a file it covers. Read it yourself when it is not in your context.

| Before you | Read |
|:---|:---|
| change or review `src/` or `ext/` | `src/CLAUDE.md`: invariants, performance and device rules, and the index of the physics modules' rules |
| edit `docs/` or `README.md` | `.claude/rules/docs.md` |
| write an example or a figure target | `.claude/rules/scripts.md` |
| add a package or an import | `.claude/rules/dependencies.md` |
| write a GPU script | `test/amdgpu/CLAUDE.md` |
| open a pull request, or push to one | `CONTRIBUTING.md`, "Pull requests" |
| review a pull request | `REVIEW.md` |
| make a release | `RELEASING.md` |

## Choosing a method

[Quokka](https://github.com/quokka-astro/quokka) is a baseline, not the target. Its source is at `$QUOKKA_PATH`: read it to learn how it does something and to compare results. Whether a design would port to Quokka never decides a choice.

Other codes whose source is on this machine:

- `$ATHENA_PATH`: [Athena++](https://github.com/PrincetonUniversity/athena), a production MHD code in C++ for CPUs.
- `$ATHENAK_PATH`: [AthenaK](https://github.com/IAS-Astrophysics/athenak), a performance-portable version of Athena++, built on Kokkos, for CPUs and GPUs.
- `$AETHER_PATH`: [Aether.jl](https://github.com/MHDFlows/Aether.jl), compressible hydrodynamics and MHD with multifluid dust in Julia, on KernelAbstractions.jl, for CPUs and GPUs.

A shell that is not interactive may not have these variables: then take the path from `grep _PATH= ~/.bashrc`. Where one is not set at all, read the code on GitHub.

1. **Survey before writing.** List Quokka's method, those of other current codes (Athena++, AthenaK, RAMSES, AREPO, ...) and the recent literature. Pick the one that wins on accuracy, robustness and cost, and state the reason in one line.
2. **Show the evidence.** Run the chosen method and Quokka's as rows of one results table, made by one `docs/make_figures.jl` target. Give the reason in the docstring and on the Physics page, and add a departure to "Where Honghu departs from Quokka" in `docs/overview.md`. `BracketedCoupling` is the model: over 240 test cells it fails none where Quokka's Newton iteration (`QuokkaCoupling`) fails 75.
3. **Keep Quokka's method as code only when it earns its place:** as an independent cross-check, or to reproduce a Quokka run in an agreement test.

## Commands

```bash
julia --project=test/ka -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'  # once, and when test/ka/Project.toml changes
julia --project=. -t 4 test/runtests.jl             # full suite, ~3.5 min
julia --project=. -t 4 test/runtests.jl mhd boris   # only test_mhd.jl and test_boris.jl
test/ci.sh -j --bounds                              # the suite as CI runs it: Julia 1.13, and again with bounds checking
test/pre-pr.sh [--docs-only | --no-docs]            # optional: every check of CI, on this machine
test/pr.py next                                     # what the branch's pull request still needs; run it after every step
test/ci-gpu.sh [name ...]                           # every test/amdgpu script, on a machine with an AMD or NVIDIA GPU
test/ci.sh --docs-only                              # build and check the docs site (needs quarto)
julia --project=. -t auto docs/make_figures.jl [name ...]  # figures and numbers of docs/tests-*.md, ~20 min for all
julia --project=. -e 'include("src/Honghu.jl")'     # syntax check without precompiling
```

Run the suite this way, not with `Pkg.test`, whose bounds checking changes what the allocation tests measure. Benchmarks are `test/benchmarks*.jl` and `test/gpu/`; each script's header gives its command line.

## Making a change

- **Go to the end without asking.** A change you are asked to make runs through the routine in `CONTRIBUTING.md`, "The routine": code, its own tests, a pull request open for the maintainer at once, then reviews, checks and fixes beside CI, READY. Read it before the first commit. Its next step is never a question for the maintainer, so do not end a turn by offering one, in the text or in the app's buttons; the four reasons to stop are listed there. A question, or a request to look into something, is answered and not turned into a change.
- **Work on a branch in its own worktree,** and leave the main checkout on `main`: `git worktree add .claude/worktrees/<name> -b feat/<name>`.
- **A change to physics or an algorithm changes its documentation in the same commit:** `docs/<module>.md`, its test problems in `docs/tests-<area>.md` (with a row in `docs/verification.md`), and its section of `docs/howto-setup.md`.
- **A change to results, defaults or the interface** gets an entry in `next-release.md`, with how to get the old behaviour back.
- **After an edit to the docs, the README or a docstring,** run the full docs build.

## Style

- Every exported name has a docstring saying what it is *for*.
- Comments explain *why*, and cite the paper and equation of a formula that is not obvious (`Minoshima & Miyoshi (2021) eq. 23`).
- Concrete types in struct fields; `where {T}` on kernels; `@inbounds` only in loops whose ranges are provably safe.
- Leave adjacent code that the task does not touch as it is.

## Testing changes

A physics change needs a test that fails without it. In order of preference:

1. **An invariant that holds exactly:** conservation on periodic boundaries, direction isotropy, `|F| <= cE`, positivity without floor repairs (`nrepaired(sim) == 0`), a state that a read cannot perturb (`sim.U == U0` after every accessor). These need no retuning when the scheme improves.
2. **An analytic solution** (`sod_exact`, `diffusion_exact`, the radiation drag law).
3. **An order of accuracy** measured from two or more resolutions, where the answer is only asymptotically right.

Another code (Quokka, Athena++, AthenaK) is the reference only for a problem with no exact answer, and then as a peer. Every tolerance states its reason: round-off for an exact invariant, or a measured error with a margin.
