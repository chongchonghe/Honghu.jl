# Handoff: Honghu and AthenaK on an M2 Max Mac Studio

For a Claude Code session on an Apple M2 Max Mac Studio, in a clone of Honghu.jl. Written 2026-12-08 on the M5 Max laptop where the first measurements were made.

## Goal

Measure Honghu and AthenaK on the M2 Max with the same benchmark, settings and thread counts (1 and 4) as on the M5 Max, and add the M2 Max rows to the comparison. Success: both codes measured one after the other on the M2 Max, the rows in `docs/performance.md` ("Speed against AthenaK") beside the M5 Max ones, in a pull request whose CI passes.

## Where things stand

- PR #10 (https://github.com/chongchonghe/Honghu.jl/pull/10, branch `perf/athenak-bench`) adds AthenaK measured on the M5 Max, the build-and-run script, and the M5 Max rows. CI passed on it; when this note was written it was open, not merged. Check whether it is merged before you branch: start from `main` if it is, from `perf/athenak-bench` if not.
- The benchmark, its settings and the M5 Max results are described in `docs/performance.md`, section "Speed against AthenaK"; read it first. The two scripts:
  - Honghu: `julia --project=. test/benchmarks_athenak.jl` (1 and 4 threads by default; `--threads=a,b` to choose). It prints the docs table and the README table.
  - AthenaK: `notes/performance-experiments/athenak_linear_wave.sh [--build] ATHENAK_DIR [THREADS] [NLIM]`; `--help` explains the build, the runs and the timing.
- M5 Max results (Mzcps, hydro / MHD): AthenaK 3.93 / 1.75 on 1 core and 13.68 / 6.16 on 4; Honghu 13.32 / 5.41 and 34.46 / 14.28.
- An open point from the M5 Max run: per core, AthenaK there was no faster than its published M1 Pro number divided by its 8 cores, although the chip is newer. The compiler (Apple clang 21 or Homebrew clang 23) and the Kokkos backend (OpenMP or Serial) did not change that by more than 2%. The M2 Max numbers may help tell whether this is the chip or the build; record what you find.

## Setup on the new machine

- Julia through juliaup with the channels 1.10 and 1.13 (`juliaup add 1.10`), as `CLAUDE.md` ("Commands") lists; instantiate the package and `test/ka` as it says.
- AthenaK at commit c5a0d7f9 (the commit used on the M5 Max), with `git submodule update --init` for Kokkos. The script expects Apple clang and Homebrew's `libomp`; Homebrew clang 23 needs `-include iterator` for Kokkos 4.7.2, as `docs/performance.md` says. Do not modify AthenaK's source.

## Rules

- Follow `CLAUDE.md`: a branch in a worktree under `.claude/worktrees/`, never `main`; Conventional Commits with no attribution lines.
- Land the work as a pull request: merge `main` into the branch when it moves, never rewrite or force-push a pushed branch, and watch GitHub CI (Tests, Docs) until both pass.
- This is a change of documentation and scripts: rebuild the docs with `julia --project=. docs/make.jl` (it must end with "every link and anchor resolves"); do not run the test suite. If you change Julia code, run `test/ci.sh -j` before pushing.
- Before measuring: the Mac on AC power and not in low power mode (`pmset -g`); nothing else heavy running; both codes measured in the same session, one after the other, best of three runs per case (both scripts do this). Record the CPU model and core counts (`sysctl machdep.cpu.brand_string hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu`), the Julia version and AthenaK's compiler.
- Name the scheme by its parts (PLM of the primitive variables with the van Leer limiter, LLF, SSP-RK2, Courant number 0.3), never "AthenaK's scheme".
- Markdown: one paragraph per line; LaTeX math, not Unicode symbols.

## Decisions for the user

- Whether the README's "Speed" table gets M2 Max rows, or stays with one machine and the M2 Max goes to `docs/performance.md` only.
- Whether to measure more thread counts on the M2 Max (for example all 12 cores, closer to how AthenaK's paper measured its CPUs).

## Suggested skills

- `superpowers:using-git-worktrees` to set up the branch.
- `superpowers:verification-before-completion` before reporting numbers or a passing CI.
