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
3. Run the test suite and, if you changed docstrings or documentation, the documentation build (see below).
4. Open a pull request that refers to the issue. CI runs the test suite on Julia 1.10 and 1.13 and builds the documentation site; both must pass. `test/ci.sh` runs the same checks locally (see below).

What a change is expected to include:

- **A test that would fail without it.** For physics, prefer invariants that must hold exactly (conservation on periodic boundaries, direction isotropy, positivity without floor repairs) over thresholds tuned to the current scheme. The section "Testing changes" in `CLAUDE.md` describes the patterns the suite uses.
- **No allocation in hot loops.** `test/test_performance.jl` checks that every hot kernel allocates almost nothing per cell. Extend it if you add a kernel.
- **A docstring for every exported name**, saying what it is for. Cross-references are written as ``[`name`](@ref)``, and the documentation build fails if `name` has no docstring.
- **Matching style.** Follow the code around the change, and keep comments to the reasons that are not obvious from the code. `CLAUDE.md` describes the layout of the source, the invariants the code relies on and the performance rules.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `ci:`, `chore:`). A pull request is squash-merged into one commit on `main`, whose title is the pull request's title and whose body is its description. So give the pull request a Conventional Commits title, and fill in the sections of the description template in place of their guidance text: say why the change is needed, what it does, its effect on results, and how it was tested. Write it to be read in `git log` years later, and keep it current when the change grows during review. Do not start a line of the description with `#`: git drops such lines from a commit message when it is amended or rebased.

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

## Building the documentation

The site is built from the docstrings, the README and the hand-written pages in `docs/` with [Quarto](https://quarto.org/) 1.9 or newer:

```bash
julia --project=. docs/make.jl                  # full build into docs/_site
julia --project=. docs/make.jl --generate-only  # write the pages only, then `quarto preview docs`
```

The build is strict: an unresolved ``[`name`](@ref)``, a source file with docstrings but no reference page, or a broken link fails it. [The documentation](https://chongchonghe.github.io/Honghu.jl/documentation.html) explains the system and how to update each kind of page.

## License

Honghu is released under the [MIT License](LICENSE). By contributing, you agree that your contributions are released under the same license.
