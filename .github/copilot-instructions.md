# Checks for a Honghu pull request

Honghu is a radiation-magnetohydrodynamics code: it solves equations, and a passing test suite does not show that the physics or the numerical method is right. Besides the code, check the following.

## The title and body

They become the squash commit on `main`, so a false statement in them is a defect. Check that they are true of the code at the head commit:

- the methods, functions, files and defaults they name;
- every number (an error, a measured order, a timing, a count of tests), which must come from a test, a script or a figure in the repository, or from a run the body names;
- every test they name, and what it is said to check;
- every decision they state (a method chosen, an alternative rejected);
- each checklist item marked `[x]` or `[N/A]`;
- a change to results, defaults or the interface has an entry in `next-release.md`.

## Docs pages

- A changed docs page, `README.md` or docstring agrees with the code: equations, parameters, defaults, keywords, test setups.
- A change to physics or to a numerical method in `src/` changes its page `docs/<module>.md`, its test problems in `docs/tests-<area>.md` and its section of `docs/howto-setup.md` with it.

## Physics and numerics

- Each new or changed test can fail: it would fail with the change reverted, or with the new term set to zero.
- Each tolerance has a reason: round-off for an exact invariant, a measured error with a margin, or an order of accuracy measured from two or more resolutions. A tolerance loosened without an explanation is a defect.
- Results are judged against the truth: an exact solution, an exact invariant (conservation on periodic boundaries, direction isotropy, positivity without floor repairs) or a measured order of accuracy. Agreement with another code counts only where no exact answer exists.
- Conservation, positivity, stability or an order of accuracy that is claimed is either guaranteed by construction or tested.
- Formulas: signs, factors of 2 and 4π, units, and whether the conserved or the primitive state, of the stage or of the step, is read. A formula matches the paper and equation it cites.
- The regimes at the edges: vacuum, the optically thin and thick limits, stiff source terms, a time step at the CFL bound, inactive directions, a ghost width at its minimum.

## Conventions of the code

- State arrays are `(nvar, i, j, k)`; face `f` along a direction is the low-side face of cell `f`.
- A direction with `n[d] == 1` is inactive: code that indexes `j±1` checks `grid.active[d]` first.
- Conversion kernels (`cons2prim!`, `rad_cons2prim!`), accessors and `timestep` only read the state; they never floor or repair it.
- Hot kernels do not allocate in the cell loop (a closure that captures a reassigned variable allocates), threaded reductions do not use `threadid()`, and `@inbounds` is used only where the range is provably safe. A new kernel has an allocation check in `test/test_performance.jl`.
- Device code depends on no GPU vendor's package and reads a device array only through a kernel or a whole-array copy. A new field of a struct with a device form (an `Adapt.adapt_structure` in `ext/`, a `_..._to` conversion in `on_backend`) is carried by that form.
- A convergence loop throws on a NaN residual (an `isfinite` check) and caps its iterations: `while r > tol` alone is false for NaN and returns a NaN answer silently.
