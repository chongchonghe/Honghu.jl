# Checks for a Honghu pull request

Honghu is a radiation-magnetohydrodynamics code. A passing test suite does not show that the physics or the numerical method is right, so check these besides the code.

## The title and body

They become the squash commit on `main`. Check against the code at the head commit:

- the methods, functions, files, defaults and tests they name, and the decisions they state;
- each checklist item marked `[x]` or `[N/A]`;
- a change to results, defaults or the interface is stated, and has an entry in `next-release.md`.

A number, a test count or a hash of the branch's own commits in the body goes stale at the next push. Suggest removing it, as a minor note, without checking its value.

## Physics and numerics

- Each new or changed test would fail with the change reverted, or with the new term set to zero.
- Each tolerance has a reason: round-off for an exact invariant, a measured error with a margin, or an order of accuracy from two or more resolutions. A tolerance loosened without an explanation is a defect.
- Results are judged against an exact solution, an exact invariant or a measured order of accuracy. Agreement with another code counts only where no exact answer exists.
- A claim of conservation, positivity, stability or an order of accuracy is guaranteed by construction or tested.
- Each formula matches the paper and equation it cites: signs, factors of 2 and 4π, units, conserved or primitive state, of the stage or of the step.
- The edges are handled: vacuum, the optically thin and thick limits, stiff source terms, a time step at the CFL bound, inactive directions, the smallest ghost width.
- A change to physics or a numerical method in `src/` changes `docs/<module>.md`, `docs/tests-<area>.md` and its section of `docs/howto-setup.md` with it, and they agree with the code. So does a changed docstring: equations, defaults, keywords.

## Conventions of the code

- State arrays are `(nvar, i, j, k)`; face `f` along a direction is the low-side face of cell `f`.
- Code that indexes `j±1` checks `grid.active[d]` first.
- Conversion kernels (`cons2prim!`, `rad_cons2prim!`), accessors and `timestep` only read the state.
- With MHD, a read of the internal energy subtracts `magnetic_energy` and a write adds it back.
- Hot kernels do not allocate in the cell loop (a closure that captures a reassigned variable does), and a new one has an allocation check in `test/test_performance.jl`. Threaded reductions do not use `threadid()`. `@inbounds` stands only where the range is provably safe.
- Nothing in `src/` or `ext/` depends on a GPU vendor's package, and a device array is read only by a kernel or a whole-array copy.
- A convergence loop caps its iterations and does not take a NaN residual for convergence: a grid-wide solve throws, a per-cell solve counts the failure in `Diagnostics`.
