# Handoff: the hydrodynamic Courant number, 0.3/0.4 to 0.9

Written 2026-12-25 on Setonix, whose queue was full. Continue on a machine with an AMD GPU. This file is a working record: delete it before the pull request is ready.

## State

- **Branch `feat/cfl-0.9`**, stacked on `docs/snr-gpu-quokka` (draft PR #76, the benchmark against Quokka; CI passed at 7221b11). It adds only this folder. **Nothing in `src/` has changed yet, and no pull request is open for it.**
- PR #76 lands as a squash. After that, bring `main` in with `git merge origin/main`; do not rebase.
- **The sweep has never run.** Its Setonix jobs were cancelled while queued. The three sweep scripts are checked for syntax only, so expect to fix small errors. `quokka_rule.jl` has run.

## What the maintainer asked for

- Honghu should not use a Courant number of 0.3; it should use 0.9.
- The Boris step needs 0.9 as well *if* its Courant number is defined the same way. The maintainer recalled that it uses one signal speed, not three, and asked to confirm. Confirmed, see the next section.

## Facts, read in the code

| Step | Rule | Where | Default |
|:--|:--|:--|:--|
| Honghu, hydro and MHD | `C / max sum_d (abs(v_d) + c_d)/dx_d` | `hydro_timestep`, `_hydro_timestep_cons` in `src/hydro_system.jl` | 0.4 (`src/simulation.jl:622`, docstring at 446) |
| Honghu, Boris | `C h / max S`, one `S` per cell from `abs(u)` and the largest of the three fast speeds | `boris_timestep` in `src/boris.jl` | `0.9/D`, `D` the active directions |
| Quokka | `C dx / max(abs(v) + c)`, growing at most 1.1 times per step | `computeTimestep` in its `src/simulation.hpp` | 0.3 |

- `sn_remnant` sets `cfl=0.3` (`src/problems/supernova.jl`), Quokka's number under a different definition. Other explicit 0.3s: `git grep -n "cfl *= *0.3"`.
- For Boris, `0.9/D` is already the counterpart of 0.9 in the summed rule: equal where the fast speed dominates. The maintainer did not ask to redefine it, so the plan leaves it alone.

## Measured

Honghu's remnant at 64^3, n_H = 1, on the CPU (`quokka_rule.jl`):

| Rule | steps | p_r,max / P_snr | floor repairs |
|:--|--:|--:|--:|
| Honghu's, C = 0.3 | 143 | 0.8835 | 0 |
| Quokka's, C = 0.3 | 61 | 0.8929 | 156 |
| Quokka's, C = 0.3, growth cap 1.1, first step 1e10 s | 72 | 0.8893 | 180 |
| Quokka itself (GPU) | 70 | 0.8737 | not recorded |

The two rules' rates differ by 2.0 to 2.7 over the run, 2.35 on average, so Quokka's 0.3 is about 0.7 in Honghu's definition here.

## Open risks at 0.9

- **Floor repairs.** The remnant needs some at about 0.7 and none at 0.3. The published table (`docs/tests-particles.md` §4) already has up to 4013 at 0.3 at other densities, so compare each density with its own 0.3 run.
- **The atmosphere.** With PPM, HLLC and SSP-RK2, the default scheme, it grows a spurious flow that a Courant number of 0.1 removes (`docs/tests-gravity.md`). A larger step may make it worse.
- **The checkerboard.** HLLD with SSP-RK2 grows one above a directional sum of 1 (`docs/boris.md`), so 0.9 leaves a margin of 10%.

## Next steps

1. Check out and set up (ROCm for AMDGPU.jl: `test/amdgpu/README.md`, "ROCm"):

   ```bash
   git fetch origin && git switch feat/cfl-0.9
   julia --project=test/amdgpu -e 'using Pkg; Pkg.instantiate()'
   ```

2. Run the sweep at 0.3, 0.4, 0.6, 0.8 and 0.9:

   ```bash
   julia --project=test/amdgpu -t 8 notes/cfl-sweep/remnant.jl      # GPU: 64^3 remnant, six densities
   julia --project=test/amdgpu -t 16 notes/cfl-sweep/stability.jl   # CPU: wave convergence, growth of grid noise
   julia --project=test/amdgpu -t 16 notes/cfl-sweep/problems.jl    # CPU: Sod, Sedov, Orszag-Tang, KH, atmosphere
   ```

3. If 0.9 holds, make it the default without a Boris correction (`src/simulation.jl`) and in `sn_remnant`. If a case breaks, report the case and the largest value that works to the maintainer before choosing another default.
4. Follow the change through: the docstrings, `test/test_boris.jl:228` (asserts 0.4), `docs/hydrodynamics.md` §2.4, the "Courant number" rows of `docs/tests-*.md`, `docs/howto-setup.md`, the figures (`docs/make_figures.jl`), and `next-release.md` (old behaviour: `cfl = 0.4`, and `cfl = 0.3` in `sn_remnant`). Run the full suite. Keep a problem that must match a Quokka or AthenaK run at that run's step, with the reason beside it.
5. Rerun `test/amdgpu/sn_remnant_quokka.jl` and update "A supernova remnant against Quokka" in `docs/performance.md`, with a word on the two definitions of the Courant number. Its numbers are from one GCD of an MI250X: on another GPU, rerun Quokka too (`test/amdgpu/quokka_SNRemnant/README.md`), or keep the devices apart in the table.

## Open question for the maintainer

`cfl_radiation` defaults to 0.3 and is a separate number, also over a sum of directions. The sweep does not cover it, and whether it should change was not discussed.
