# How to run and analyse a simulation

This guide shows how to run a simulation fast, write and read its output, plot it, compare numerical schemes, and reproduce the numbers of the documentation and of the papers. [How to set up a simulation](howto-setup.md) shows how to build one.

## Run on many threads

Honghu runs as one process and spreads its loops over cells across Julia's threads. The number of threads is fixed when Julia starts:

```bash
julia --project=. -t 6 script.jl                  # 6 threads
julia --project=. -t auto script.jl               # as many threads as Julia counts cores
JULIA_NUM_THREADS=6 julia --project=. script.jl   # the same as -t 6
julia -t auto script.jl                           # with Honghu installed as a package
```

`Threads.nthreads()` gives the number in a running session, and the summary `run!` prints at the end says how many threads the run used. The loops are over rows of cells, so a 1D run uses one thread whatever `-t` asks for.

### On a compute node

From 8 threads on, the hydrodynamic sweeps work on boxes of cells that fit in cache, which lets them scale after the memory bandwidth saturates; this is the default, `Simulation(tile = :auto)`, and it is off on Apple Silicon, where it was slower. When a job has the whole node, pin one thread to each physical core:

```bash
JULIA_EXCLUSIVE=1 julia --project=. -t 32 script.jl   # on a 32-core node whose CPUs 0 to 31 are the physical cores
```

`lscpu -e` shows which CPUs are the physical cores. Pinning gains about 10% at 32 threads. Do not pin a job that uses part of the node: pinned to CPUs 0 to 15, a 16-thread run uses only two of the four L3 caches and is 20% slower than unpinned. Hyperthreads (`-t 64` on that node) add about 5%. [Performance](performance.md) has the measured scaling and the memory a run needs.

## Write output and restart

`run!` writes a VTK snapshot every `dtout` into `outdir`, and shortens the steps so that it lands exactly on the output times:

```julia
using Honghu
sim, tmax = Honghu.Problems.kelvin_helmholtz(n = 128)
run!(sim; tmax = 0.5, outdir = "kh", dtout = 0.1)   # kh/data_00000.vti ... data_00005.vti
```

ParaView and VisIt open the `.vti` files directly, and read a numbered series as a time series in simulation time: each file carries its time and step as field data, `TimeValue` for ParaView and `TIME` and `CYCLE` for VisIt. yt has no reader for `.vti` files (its VTK frontend reads only Athena 4.x's legacy `.vtk`); in Python, read them with the `vtk` package or PyVista, and pass the arrays to `yt.load_uniform_grid` if you want yt's analysis. `run!(...; output_precision = Float32)` writes the snapshots in single precision, at half the size; the default keeps the simulation's precision. The files hold derived fields such as velocity and pressure; for the exact state, save a checkpoint. The particles of a simulation, if it has any, are written as a text table next to each snapshot. Single files are written with:

```julia
write_vtk(sim, "kh/final")                       # one VTK file, kh/final.vti
write_vtk(sim, "kh/final32"; precision = Float32) # the same in single precision
write_line(sim, "kh/cut_x.txt"; dir = 1)         # a text table along x through the middle
save_checkpoint(sim, "kh/restart")               # kh/restart.honghu, the whole state
```

All of these, `run!` with `outdir`, `load_checkpoint!` below and `field` take a simulation on a GPU ([`on_backend`](reference/simulation.qmd#on_backend)) as they take one on the CPU. They copy what they need to the host, so each costs a transfer of the state.

A checkpoint restores a simulation built with the same grid and physics, and the run continues to the bit:

```julia
sim2, _ = Honghu.Problems.kelvin_helmholtz(n = 128)
load_checkpoint!(sim2, "kh/restart.honghu")
run!(sim2; tmax = 1.0, outdir = "kh", dtout = 0.1)   # goes on with kh/data_00006.vti
```

`load_checkpoint!` refuses a file whose cell counts, box or stored variables (radiation, magnetic field, mass scalars, the entropy of `DualEnergy`, particles, turbulence driving) do not match the simulation's, and a file written in the checkpoint format of an earlier Honghu. It cannot check what the file does not hold, such as the equation of state, the opacities, the boundary conditions or the threshold of `DualEnergy`: set those up as in the first run.

### Run a script again

Every simulation has a unique run ID, `run_id(sim)`: the time in UTC at which it was built and a suffix, such as `20261227T031522Z-3F9A1C07`. Its snapshots, particle tables and checkpoints all hold it, so a file says which run wrote it: `RunID` in the field data of a `.vti`, the second line of a table, the last lines of a checkpoint.

A script can be executed again in the same folder, and nothing of the earlier run is lost. `run!` and `save_checkpoint` first rename its files, to `_old` and its ID:

```
kh/data_00000.vti ...                                   the run you started last
kh/data_old20261227T031522Z-3F9A1C07_00000.vti ...      the run before, a series of its own in ParaView
kh/restart_old20261227T031522Z-3F9A1C07.honghu          its checkpoint
```

- **A new simulation** starts at `data_00000.vti` and sets every older snapshot of that `basename` aside.
- **The same simulation, run on,** goes on after its last snapshot in the folder.
- **A simulation restored from a checkpoint** is a new run that descends from the one that saved it. It goes on after the snapshots up to the checkpoint, and sets the later ones aside. `load_checkpoint!` gives it its new ID.

A run that saves to one checkpoint name again and again keeps only its last. A copy of a simulation, by `deepcopy` or `on_backend`, has the run ID of the original: if both write, give each a `basename` or a folder. Files later than the simulation that writes, by snapshot number or step, are set aside even if they have its ID. Files without an ID, from an earlier version or cut off as they were written, are renamed with a random hash in place of the ID, such as `data_old5D20E1B4_00000.vti`.

Old runs take disk space until you delete them: `rm kh/*_old*` removes all of them, and `rm kh/*_old20261227T031522Z-3F9A1C07*` one. Two simulations that run at the same time need a `basename` or a folder each.

### Start from a Quokka run

[`read_quokka`](reference/output.qmd#read_quokka) reads the gas of a Quokka
checkpoint (`chk*`) or plotfile (`plt*`), the whole domain or a cuboid of it:
density, momentum, total energy and the passive scalars, with Quokka's time and
step. [`quokka_to_checkpoint`](reference/output.qmd#quokka_to_checkpoint) writes
it as a Honghu checkpoint, and
[`load_quokka!`](reference/output.qmd#load_quokka-bang) loads it straight into a
simulation. A checkpoint holds no geometry, so it needs the run's inputs file (or
`xlo` and `xhi`); a plotfile carries its own.

```julia
using Honghu
pc = Honghu.CGS.parsec
# a 64-cell cube around (500 pc, 500 pc, 0), from a run in cgs
file, s = quokka_to_checkpoint("run1/chk0766219", "restart"; inputs = "TallBoxSf.in",
                               center = [500pc, 500pc, 0.0], box_size = 64)
sim = Simulation(; n = s.n, xlo = s.xlo, xhi = s.xhi, nscalars = s.nscalars,
                 eos = IdealGas(gamma = 5 / 3))  # the gamma and the other physics of the run
load_checkpoint!(sim, file)
```

For cold, fast-moving gas give the simulation `dual_energy = DualEnergy()`. Quokka keeps
the temperature of such gas in an internal energy, Honghu in an entropy, and both
ways of loading compute the one from the other. A plotfile without the field
`gasInternalEnergy` gives a warning: the temperature is then the small difference of
total and kinetic energy, which can be wrong in cold, fast-moving gas. A checkpoint always has it.
For a run with `hydro.use_dual_energy = 0` pass `inputs`, for a plotfile too: its internal
energy lacks the heat of shocks, and is then left out. If it was switched off on the command
line, which the inputs file does not show, pass `internal_energy = false`.

The cuboid is `corner` or `center`, and `box_size`. Integers are cells, counted
from 1 (AMReX's index plus 1); floats are coordinates: the size is
rounded to whole cells and the corner to the nearest cell face, and `s.xlo` and
`s.xhi` give the box that was read. Without them the whole domain is read. Not read are derived plotfile
fields, AMR levels above 0 and particles; radiation, dust, magnetic fields and isothermal runs are refused. A `gamma` other than
Quokka's gives a warning, and so does output of before December 2026, which does not say its
`gamma`: check yourself that such a run was not isothermal.
The checkpoint loads only into a simulation without particles and turbulence
driving; `load_quokka!` also takes one that has them. Either way the snapshots of
`run!` start at `data_00000.vti`.

## Plot and animate

`field(sim, name)` returns any named quantity as a plain `(nx, ny, nz)` array, with its label, and needs no plotting package:

```julia
rho, label = field(sim2, :density)
available_fields(sim2)   # :density, :vx, :speed, :pressure, :temperature, :mach, ...
```

With radiation the list includes `:Erad`, `:Trad`, `:Fx` and the reduced flux, and with groups each group has its own entry, such as `:Erad_2`. Loading Plots adds the plotting functions. They choose the form from the dimension: a line in 1D, a map in 2D, a slice through the middle in 3D.

```julia
using Plots
plot(sim2)                                          # a Plots recipe, so plot and plot! work
plotstate(sim2, var = :pressure, logscale = true)   # one quantity
plotpanels(sim2)                                    # density, speed, pressure, temperature, and radiation if present
savefig(plotstate(sim2), "kh.png")
```

Before Plots is loaded, these functions print how to load it. `animate_run` takes the place of `run!`: it runs to `tmax`, draws a frame at `nframes` evenly spaced times, and writes a GIF, with no snapshots on disk. Its other keywords go to `plotstate`:

```julia
sim, tmax = Honghu.Problems.kelvin_helmholtz(n = 128)
animate_run(sim; tmax = 2.0, nframes = 40, var = :density, fps = 20,
            filename = "kh.gif", c = :magma)
```

In the REPL or VS Code, `display(p)` opens a figure in a window. A script run as `julia script.jl` exits when it ends, which closes the window: add `readline()` after `display`, or save the figure with `savefig`. The scripts in `examples/` set `ENV["GKSwstype"] = "100"`, which draws off-screen; set it to `"gksqt"` to see their windows.

## Compare schemes

`compare` runs a problem with several schemes at several resolutions, scores each run with the problem's metrics, prints a table with the convergence rates, and writes it to a file stamped with the git commit. To sweep one keyword of `Simulation`, name it and give the values:

```julia
using Honghu
const P = Honghu.Problems
compare(P.sod_shock_tube, :riemann, (HLLC(), LLF()); sizes = (64, 128, 256, 512))
```

The REPL shows the returned table, which ends:

```
  variant        size       cells       steps      wall_s  l1_density
  HLLC             64          64          92    0.003026    0.009971
  HLLC            128         128         186     0.00323    0.004772
  ...
  LLF             512         512         751      0.0304    0.001756
  (zero for every run: floors, newton_mean, newton_max, newton_failures)
  convergence rate, -dlog(metric)/dlog(size):
  variant  l1_density
  HLLC           0.95
  LLF            0.97
```

Each row also holds the steps, the wall time, the floor repairs and the Newton iterations, so a lower error can be traced to a smaller step or to the floors. The first run of each variant is a warm-up and is not timed. When a variant changes several keywords, give a `NamedTuple` per variant:

```julia
compare(P.radhydro_shock, (P1 = (closure = EddingtonClosure(),),
                           M1 = (closure = LevermoreClosure(),)); sizes = (64, 128))
```

When variants differ in anything else, such as the initial condition, give each one as a function from the resolution to `(sim, tmax)`, and the metrics explicitly:

```julia
compare(["small" => n -> P.smooth_advection(; n, amplitude = 0.1),
         "large" => n -> P.smooth_advection(; n, amplitude = 0.5)];
        sizes = (64, 128, 256), metrics = default_metrics(P.smooth_advection))
```

A problem with a reference solution has `default_metrics`; for any other, pass `metrics = (; name = sim -> number)`. Simulations already built run at their one resolution, so they give no convergence rate, and need `tmax`:

```julia
a, _ = P.sod_shock_tube(n = 256, riemann = HLLC())
b, _ = P.sod_shock_tube(n = 256, riemann = LLF())
compare("HLLC" => a, "LLF" => b; tmax = 0.2, metrics = default_metrics(P.sod_shock_tube))
```

`plotcompare` draws the error against resolution from the written tables, so a figure can be redrawn without running anything. With several tables it puts the same schemes on different problems side by side:

```julia
using Plots
compare(P.smooth_advection, :riemann, (HLLC(), LLF()); sizes = (64, 128, 256))
plotcompare("sod_shock_tube_riemann_compare.txt", "smooth_advection_riemann_compare.txt")
```

[`examples/compare_schemes.jl`](https://github.com/chongchonghe/Honghu.jl/blob/main/examples/compare_schemes.jl) compares the Riemann solvers and the reconstructions on a shock tube and a smooth wave.

## Run the tests and the benchmarks

From a clone, install the test environment once, then run the suite, about 2900 tests in about 3.5 minutes on 4 threads:

```bash
julia --project=test/ka -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'   # KernelAbstractions and FFTW; again when test/ka/Project.toml changes
julia --project=. -t 4 test/runtests.jl
julia --project=. -t auto test/runtests.jl --figures         # also draw the verification figures, into figures/
julia --project=. -t 4 test/runtests.jl mhd boris           # some test files only
```

The figures of a test run go to `figures/` at the root of the clone, which git ignores. To redraw the figures of the site in `docs/figures/`, run `julia --project=. -t auto docs/make_figures.jl`, with the names of some figures to redraw only those.

`test/ci.sh` runs what GitHub CI runs, the suite on every Julia version of the CI matrix, each with its environment resolved afresh, and with `--bounds` the suite with bounds checking on; `test/ci.sh --help` lists its options. [CONTRIBUTING.md](https://github.com/chongchonghe/Honghu.jl/blob/main/CONTRIBUTING.md) says more.

The benchmarks are not part of the suite. The first prints the cost per cell and per kernel of [Performance](performance.md), on one thread; the second times one thread count of the scaling with threads:

```bash
julia --project=. -t 1 test/benchmarks.jl            # 128^3; an argument sets n
julia --project=. -t 8 test/benchmarks_parallel.jl   # run once per thread count
```

## Reproduce published results

The figures and tables of the test-problem pages are made by `docs/make_figures.jl`, which runs only the figures named on its command line and prints the numbers it plots. All of them take about 20 minutes on 18 threads, most of it the Stromgren spheres and the gravitational collapse:

```bash
julia --project=test/ka -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'   # once: FFTW, for the comparison of the gravity solvers
julia --project=. -t auto docs/make_figures.jl                    # all figures
julia --project=. -t auto docs/make_figures.jl sod radshock mhd   # some of them
julia --project=. -t auto docs/make_animations.jl kh              # an animation of the front page
```

The adaptive reduced speed of light paper (He, Krumholz & Wibking 2026) has every number and data file of its Section 5 in two scripts, which write CSV files into `--outdir`. All sections take about 8 minutes on 4 threads, and a section name runs one section:

```bash
julia --project=. -t 4 examples/irsla_paper.jl --outdir=arsa                 # all sections
julia --project=. -t 4 examples/irsla_paper.jl --outdir=arsa checkerboard    # one section
julia --project=. -t 4 examples/linear_waves_rhd.jl --outdir=arsa            # the linear waves
```
