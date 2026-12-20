# Contributing to Honghu.jl

Thank you for your interest in Honghu. Bug reports, questions, suggestions and code are all welcome. Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).

## Asking questions and reporting problems

Use the [issue tracker](https://github.com/chongchonghe/Honghu.jl/issues). It has templates for bug reports, feature requests and questions.

A good bug report has:

- the Julia version (`versioninfo()`) and the Honghu version or commit;
- the smallest script that shows the problem, ideally built from one of the problems in `Honghu.Problems`;
- what you expected, and what happened instead, with the full error message if there is one.

For a numerical problem, such as a wrong answer, a crash deep in a run or a loss of conservation, say which problem, resolution and time step it appears at, and whether it changes with resolution or with the reconstruction and Riemann solver.

## Proposing a change

1. For anything beyond a small fix, open an issue first to discuss the idea.
2. Fork the repository and make your change on a branch.
3. Run `test/pre-pr.sh` and make it pass (see "Before a pull request" below).
4. Open a pull request that refers to the issue; the template lists what to check. A change to physics or to a numerical method fills its "Physics and numerics" section: the decisions, what the method guarantees and what the tests show, with numbers. CI runs the test suite on Julia 1.10 and 1.13, lints the workflows and shell scripts, and builds the documentation site. `test/pre-pr.sh` runs before the pull request opens, and CI tests every later push; the maintainer reviews the change and enables auto-merge, and GitHub merges it once CI has passed on the head. A failed run is explained first, and a failure found after the merge is fixed in a pull request of its own.

What a change is expected to include:

- **A test that would fail without it.** For physics, prefer invariants that must hold exactly (conservation on periodic boundaries, direction isotropy, positivity without floor repairs) over thresholds tuned to the current scheme. The section "Testing changes" in `CLAUDE.md` describes the patterns the suite uses.
- **No allocation in hot loops.** `test/test_performance.jl` checks that every hot kernel allocates almost nothing per cell. Extend it if you add a kernel.
- **Kernels that run on any device.** A kernel goes through `launch!`, and `test/test_portable.jl` checks it on KernelAbstractions' CPU backend and on a `JLArray` against the threaded CPU. Nothing in `src/` or `ext/` depends on a GPU vendor's package.
- **A docstring for every exported name**, saying what it is for. Cross-references are written as ``[`name`](@ref)``, and the documentation build fails if `name` has no docstring.
- **Matching style.** Follow the code around the change, and keep comments to the reasons that are not obvious from the code. `CLAUDE.md` describes the layout of the source, the invariants the code relies on and the performance rules.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `ci:`, `chore:`).

GitHub Copilot reviews each pull request, by the checks in `.github/copilot-instructions.md` and `.github/instructions/`. Answer each of its comments, and every other reviewer's: fix what is real, and say with evidence why the rest is not. Every review thread is resolved before the merge: the author resolves a thread whose finding was fixed, and the maintainer resolves the rest after reading the evidence. A reviewer's comments are findings; only the maintainer decides what a pull request must change.

On the maintainer's own pull requests, `/ship` in Claude Code reviews the change, fixes what it finds, answers the comments and watches the pull request by the house rules in `.claude/skills/steward/SKILL.md` until the maintainer merges it.

## Before a pull request

```bash
test/pre-pr.sh               # everything below that runs on your computer
test/pre-pr.sh --docs-only   # a change to documentation alone: the lint and the docs build
test/pre-pr.sh --no-docs     # all but the docs build, on a machine without Quarto
```

`test/pre-pr.sh` runs every check that runs reliably on your own computer, at the same time where they can be: the lint of the workflows and shell scripts, the suite on every Julia version of CI, the suite with bounds checking on (which only this script runs; see "Other checks"), and then the documentation build. It needs [juliaup](https://github.com/JuliaLang/juliaup), [uv](https://docs.astral.sh/uv/) and [Quarto](https://quarto.org/); on a machine without Quarto, `--no-docs` runs the rest, and the docs build is then run with `--docs-only` on a machine that has it. The pull request template asks whether it passed on the commit you push. CI then repeats the suite on x86 Linux, where Honghu takes code paths (AVX-512) that other CPUs do not, and builds the site it deploys.

## Running the tests

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'           # once
julia --project=test/ka -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'  # KernelAbstractions and FFTW for the suite; again when test/ka/Project.toml changes
julia --project=. -t 4 test/runtests.jl                       # the full suite, about 3.5 min
```

To check a change the way CI will, before pushing, run `test/ci.sh`. It runs the suite on every Julia version of the CI matrix (installing the missing ones with [juliaup](https://github.com/JuliaLang/juliaup)), each in a copy of the working tree with its environment resolved afresh in a depot of its own, so that a compat problem on the oldest version shows up here and not only on GitHub. Both workflows call the same script, so the two cannot drift apart.

```bash
test/ci.sh                    # every CI version, one after the other
test/ci.sh -j                 # all at the same time, a log file each
test/ci.sh -v 1.10 mhd boris  # one version, some test files
test/ci.sh --docs             # and the documentation build
```

The suite is run directly rather than through `Pkg.test`, because `Pkg.test` turns bounds checking on, and that changes what the allocation tests measure.

## Other checks

The suite includes `test/test_quality.jl`, which runs [Aqua.jl](https://github.com/JuliaTesting/Aqua.jl) (method ambiguities, type piracy, unbound type parameters, stale dependencies, `[compat]` entries) and [ExplicitImports.jl](https://github.com/JuliaTesting/ExplicitImports.jl) (no `using Pkg` that brings in a whole package, no unused import). A new dependency needs a `[compat]` entry, and a new import names what it uses: `using Printf: @printf`, not `using Printf`.

`test/pre-pr.sh` also runs the suite with `--check-bounds=yes --depwarn=error`: every `@inbounds` is off, so an index out of range throws instead of reading or writing the next entry of the array, and a call to a deprecated function is an error. `test_performance.jl` is left out of that run, since its limits assume `@inbounds` is on. It takes about 1.5 times as long as the suite, so CI does not run it, and it is yours to run before a pull request. Alone:

```bash
test/ci.sh -v 1.13 --bounds-only           # the newest version, as test/pre-pr.sh runs it
test/ci.sh -v 1.13 --bounds-only mhd       # ... or some test files
```

The workflow `.github/workflows/lint.yml` checks the workflows and the shell scripts, and `test/pre-pr.sh` runs the same checks first. Alone, with [uv](https://docs.astral.sh/uv/) installed:

```bash
# security faults of the workflows
uvx zizmor@1.33.1 --offline .
# workflow syntax and expressions, ShellCheck on run: blocks
uvx --with shellcheck-py==0.12.0.1 --from actionlint-py==1.7.12.25 actionlint
# the shell scripts
git ls-files -z '*.sh' | xargs -0 uvx --from shellcheck-py==0.12.0.1 shellcheck
```

Every action in a workflow is pinned to a commit SHA, with its release in a comment (`actions/checkout@<sha> # v7.0.1`). ShellCheck and actionlint are pinned to a release, the same in `lint.yml`, `test/pre-pr.sh` and the commands above, so that a new release with new warnings cannot fail the lint on one side only; a new release is taken by changing the version in all three places. Dependabot proposes new releases of the actions and of the Julia dependencies once a week.

## Building the documentation

The site is built from the docstrings, the README and the hand-written pages in `docs/` with [Quarto](https://quarto.org/) 1.9 or newer:

```bash
julia --project=. docs/make.jl                  # full build into docs/_site
julia --project=. docs/make.jl --generate-only  # write the pages only, then `quarto preview docs`
```

The build is strict: an unresolved ``[`name`](@ref)``, a source file with docstrings but no reference page, or a broken link fails it. [The documentation](https://chongchonghe.github.io/Honghu.jl/documentation.html) explains the system and how to update each kind of page.

## License

Honghu is released under the [MIT License](LICENSE). By contributing, you agree that your contributions are released under the same license.
