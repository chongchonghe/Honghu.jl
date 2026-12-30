# Dependencies: decisions and measurements

Why each package is where it is in `Project.toml`, with the measurements behind the decisions. `.claude/rules/dependencies.md` keeps the rules; this note keeps the reasoning, moved there on 2026-12-05.


**Use a package when it earns its place.** There is no prohibition here, and no
credit for hand-writing something a library does better. Justify the choice, put
it in the right tier, and move on.

The tiers, strongest preference first:

| Tier | What goes there | Cost to a user who doesn't use it |
|:---|:---|:---|
| `[weakdeps]` + `ext/` | a feature a user can plausibly not want at all — plotting, IO formats, analysis | nothing |
| `[extras]` / test target | anything used only by the test suite | nothing |
| `[deps]` | anything the package itself calls, on any path a user might take | load and precompile time, paid by everyone, every run |

Prefer a weak dependency when the feature is genuinely optional, because the
extension mechanism makes that free: the methods appear when the user loads the
package and are absent otherwise. `src/plotting.jl` is the pattern — stubs and
docstrings in `src/`, implementations in `ext/`, and a fallback that tells the
caller which package to load rather than throwing `MethodError`. **`Plots`** is
the worked example: the four plotting entry points live in
`ext/HonghuPlotsExt.jl`, and a compute node never pays for the ~100-package
plotting stack.

**`AbstractFFTs`** is another weak dependency, for the default solver of
`SelfGravity` and `solver = :fft`. It is the interface that FFTW, AMDGPU and CUDA all implement and load, so one
extension serves the CPU and every device without naming any of them, and a run on a GPU
needs no further package. FFTW itself is not a dependency, by the maintainer's choice, although
a run on the CPU with self-gravity needs it: the user loads it, a missing one is an error
that says so, and `solver = :multigrid` needs no transform. The suite has FFTW in
`test/ka`, as the reference solution for the multigrid and for the solver's own tests.

`OrdinaryDiffEq` used to be another, and is not any more. It is a hard
dependency, and the reasoning is worth keeping because it is what the tiers
actually mean:

- Two things need it. `OrdinaryDiffEqChem` is one reused OrdinaryDiffEq integrator
  per workspace: it was the default chemistry integrator, and is now the
  independent check of `RosenbrockChem`, which writes the same method out as a loop
  because no library integrator runs in a device kernel. The other is `AdaptiveCoupling`, the error-controlled reference, and
  it is the only coupling path that *can* need it: the other two eliminate the
  group block algebraically, which is possible after an implicit step is taken
  and not along an ODE trajectory. A solver behind an extension boundary is one
  that most checkouts never run: OrdinaryDiffEq was simply not installed here,
  `test_coupling_adaptive.jl` skipped itself, and the suite reported a clean 1027
  passes with a third of the coupling code unexercised. A dependency that is
  *required for a code path* does not belong in `[weakdeps]`, whatever it costs.
- What it costs, measured: `using Honghu` goes from 0.035 s to 1.53 s, and a
  fresh install precompiles ~190 packages instead of none. Wall time of a run is
  unaffected. That is real and it is the price of the decision.
- One `[deps]` entry, not three. It used to be three: OrdinaryDiffEq 7 is a slim
  meta-package that exports only Tsit5, the Verner methods, `Rosenbrock23`,
  `Rodas5P` and `FBDF`, so `ImplicitEuler` had to come from `OrdinaryDiffEqSDIRK`
  and `NLNewton` from `OrdinaryDiffEqNonlinearSolve`. Both went with
  `ImplicitEulerStepper`. Removing them changed the manifest not at all, since
  they were already inside OrdinaryDiffEq's closure — but naming a package in
  `[deps]` says this code calls it, and it no longer does.
- **Import selectively.** `using OrdinaryDiffEq: ODEProblem, ODEFunction, solve,
  successful_retcode, Rosenbrock23, init, solve!, reinit!, SciMLLogging` and
  not `using OrdinaryDiffEq`, because it exports `step!` and so does this
  package; a blanket import would make `step!(sim)` ambiguous for every user with
  both in scope. The first five names are `AdaptiveCoupling`'s (`Rosenbrock23` is
  the default algorithm of `OrdinaryDiffEqChem` too), and `init`, `solve!`, `reinit!`
  and `SciMLLogging` are `OrdinaryDiffEqChem`'s: it builds one integrator per
  workspace and re-aims it at each cell, and passes `SciMLLogging.None()` so that a
  failing cell is reported through its `ChemStats` and not by a warning per cell.
  `using LinearAlgebra: lu!, ldiv!` is there for the same reason as the first
  (`dot` and `norm`), and `using LinearSolve: SimpleLUFactorization` takes the one
  name that is used; the comments in `src/Honghu.jl` say why for each, and the
  list there is the one to keep this in step with.

`SciMLBase` and `BracketingNonlinearSolve` are the other two: `BracketedCoupling`
hands its one scalar equation, per cell, per step, through SciMLBase's
`IntervalNonlinearProblem` interface to BracketingNonlinearSolve's `Brent`. Both
were already inside OrdinaryDiffEq's closure and already loaded, so they cost
nothing.

`BracketingNonlinearSolve` is the worked example of a library measured in an
inner loop, found wanting, fixed upstream and taken back. It was adopted first,
after a gate measured 0 bytes per solve and no failures over the 240-cell
sweep. Its `Brent` then turned out to be a transcription of textbook pseudocode
rather than of Brent's algorithm: no minimum step, and `f(c)` recomputed every
iteration. On the coupling's equation that meant 20.1 evaluations a cell and 70
in the worst, against 7.7 and 12 for an in-tree `ZBrent` of about 60 lines, so
`ZBrent` became the default and the package went test-only. The fix went
upstream (SciML/NonlinearSolve.jl#1340, released in 1.12.8). Measured again on
the sweep, the library's `Brent` matched `ZBrent` in every count, answer and
timing, so `ZBrent` was deleted and BracketingNonlinearSolve is back in `[deps]`
with compat 1.12.8, since raised to 1.16: up to 1.15 the library evaluated the
right end of the bracket even when the left end was the root, which the loop of
`src/brent.jl` does not, and the test that compares the points the two visit
failed. `test/test_rootfind.jl`
pins the two properties that made the difference, one evaluation per point and
the minimum step, on the library's `Brent`, so a release that lost either fails
the suite. Two things about bracketing
root-finders that are easy to get wrong, both handled in
`solve_coupling(::BracketedCoupling, …)`:

- **Every method stops on bracket width, never on the residual.** Where the
  residual is what you promise — here it is the cell's energy-conservation
  error — the tolerance has to be converted by the function's derivative, or the
  promise silently loosens by that factor.
- **A function argument that is only passed through is not specialised on.**
  `_energy_bracket(G::F, s) where {F}` rather than `(G, s)`: without the type
  parameter the same code allocated 2.8 kB a cell.

`LinearSolve` is there for a measured reason, and for one name. `OrdinaryDiffEqChem`,
once the default chemistry integrator, is one reused OrdinaryDiffEq integrator per row
of cells, and it solves a 4x4 linear system at every stage. The integrator's
default factorisation and solve call OpenBLAS (`dgetrf`, `dgetrs`), whose buffer
allocation takes one global lock on every call, so the threads of the chemistry
step queued behind it: one `24^3` step took 85 ms on one thread and 184 ms on four,
2.2 times *slower*. `GenericLUFactorization` does not help, because its solve is
still `dgetrs` (76 and 176 ms). LinearSolve's `SimpleLUFactorization`, a dense LU
written in Julia, takes 74 and 20 ms with the same step counts and the same answer
(four cells from cold neutral to hot ionized agree to `7e-9` or better).
It was already inside OrdinaryDiffEq's closure, so it adds no package; it is
named in `[deps]` because `src/Honghu.jl` calls it. `AdaptiveCoupling`'s default
`Rosenbrock23()` has the same OpenBLAS default and is probably slowed in the same
way when run threaded; that was not measured, and not changed.

The `[deps]` list is `Printf`, `Dates`, `LinearAlgebra` (all stdlibs),
`OrdinaryDiffEq`, `LinearSolve`, `SciMLBase` and `BracketingNonlinearSolve`. The bar for `[deps]` is still real — this code is
meant to run on compute nodes where a large tree is a liability — but it is a
bar, not a wall, and "the package calls it" clears it.

**`CodecZlib`** is in `[deps]` since 2026-12-20, because the default cooling
table ships gzip-compressed (`data/cooling/CloudyData_UVB=HM2012_resampled.csv.gz`,
92 kB instead of 255 kB on disk) and every run with `read_cooling_table()` reads it.
Git already stores the plain CSV compressed (92.9 kB as a blob, against 92.5 kB for
`gzip -9`), so the repository and a clone are no smaller; what shrinks is the file in
every checkout and installed copy, and it no longer diffs as text. It brings one more
package, TranscodingStreams, and Zlib_jll, which Julia itself ships; loading it takes
7 ms once precompiled (0.24 s cold) on an Apple M5 Max. Only
`GzipDecompressorStream` is imported. A plain `.csv` still reads as before.

Three things were considered and written in-tree instead, each on merit rather
than principle, and each is worth revisiting if the calculus changes:

- `StaticArrays` — would replace `src/staticvec.jl`, 58 lines that are already
  allocation-free and deliberately *not* an `AbstractArray` so a stray broadcast
  cannot allocate. Note that this one is now *load-bearing* for the ODE solvers:
  an `SVec`'s element type is fixed, so no dual number can flow through
  `coupling_rhs`, which is why they are handed an analytic Jacobian and `tgrad`.
- `HDF5` / `WriteVTK` — would replace a validated ~200-line writer in
  `src/output.jl`. HDF5 has since come in for reading, not writing, and as a weak
  dependency (`ext/HonghuHDF5Ext.jl`): `read_table` reads Quokka's resampled
  cooling tables in their own HDF5 files. Loading HDF5 took 0.29 s on an Apple M5
  Max, paid only by a user who loads it; reading the 30 x 200 table takes 0.5 ms
  once compiled, as the CSV copy does. The default table stays that CSV, so
  cooling needs no HDF5 library.
- a generic nonlinear solver — the arrowhead elimination in `src/newton.jl` is
  `O(NG)` and forms no matrix, and `QuokkaCoupling` around it is 0 bytes and
  ~1 μs a cell. `ImplicitEuler` was in the tree for a while as the measurement of
  that claim rather than an assertion of it — at four groups it was 10 kB and 8×
  the wall time for the same answer to the same tolerance — and it is now gone
  with `DirectCoupling`.

What has not changed: keep hot kernels allocation-free, and don't let a
dependency into an inner loop without measuring what it costs there. The package
default, `BracketedCoupling`, allocates nothing per cell -- it reduces the step
to one scalar unknown, so it does not even reach `src/newton.jl`, and the
root-finder it calls was measured at zero bytes before it was let in.
