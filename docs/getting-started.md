# Getting started

In this tutorial you install Honghu, run a shock tube and compare it with the exact solution, then run a 2D instability, a 3D blast wave and a radiation problem. Each step takes seconds to a minute on a laptop. Type the code into the Julia REPL, section by section.

## 1. Install

You need [Julia](https://julialang.org/downloads/) 1.10 or newer. Start Julia, and install Honghu and Plots:

```julia
using Pkg
Pkg.develop(url = "https://github.com/chongchonghe/Honghu.jl")
Pkg.add("Plots")
```

`Pkg.develop` clones the repository into `~/.julia/dev/Honghu`, where you can read and change the source. Load both packages:

```julia
using Honghu, Plots
```

If you want the example scripts and the test suite as well, work from a clone instead. Clone the repository, install its dependencies once, and start Julia in it with several threads:

```bash
git clone https://github.com/chongchonghe/Honghu.jl
cd Honghu.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -t auto
```

Plots must then be installed in your global environment, `julia -e 'using Pkg; Pkg.add("Plots")'`, and loaded with `using Honghu, Plots` as above.

## 2. A shock tube

A simulation is a grid, an equation of state and boundary conditions. Make a 1D tube of 256 cells, filled with an ideal gas, open at both ends:

```julia
sim = Simulation(n = (256, 1, 1), eos = IdealGas(gamma = 1.4), boundaries = Boundaries(Outflow()))
```

Fill it with a gas at rest, dense and at high pressure on the left, thin and at low pressure on the right:

```julia
set_initial_conditions!(sim) do x, y, z
    x < 0.5 ? (rho = 1.0, p = 1.0) : (rho = 0.125, p = 0.1)
end
```

Run it to $t = 0.2$:

```julia
run!(sim, tmax = 0.2)
```

`run!` prints what it is doing and, at the end, how many steps it took and how fast. Now look at the result:

```julia
plotpanels(sim)
```

You see the density, speed, pressure and temperature. From left to right: a rarefaction, where the gas expands smoothly; a contact, where the density jumps but the pressure does not; and a shock.

This is the shock tube of Sod (1978), and its exact solution is known. Draw it over the density:

```julia
x = coordinates(sim.grid, 1)
rho, _ = field(sim, :density)
exact = [Honghu.Problems.sod_exact(xi, sim.t)[1] for xi in x]
scatter(x, vec(rho), label = "Honghu", ms = 2)
plot!(x, exact, label = "exact", xlabel = "x", ylabel = "density")
```

![Honghu (dots) against the exact solution, at t = 0.2 with 256 cells.](figures/sod.png)

The two agree everywhere except within a few cells of the jumps. Measure the difference, the relative $L_1$ error of the density:

```julia
l1 = default_metrics(Honghu.Problems.sod_shock_tube).l1_density
l1(sim)
```

It is $2.5\times10^{-3}$.

## 3. Change the Riemann solver

The flux between two cells comes from a Riemann solver. The default, HLLC, resolves the contact. LLF is simpler and more diffusive. Run the same tube with it; the problem `sod_shock_tube` builds the simulation you built by hand, and passes other keywords to `Simulation`:

```julia
sim_llf, tmax = Honghu.Problems.sod_shock_tube(n = 256, riemann = LLF())
run!(sim_llf; tmax)
l1(sim_llf)
```

The error is $3.3\times10^{-3}$, 30% larger. Plot the two together around the contact, at $x = 0.69$, which LLF spreads over more cells:

```julia
rho_llf, _ = field(sim_llf, :density)
plot(x, vec(rho), label = "HLLC", xlims = (0.6, 0.8), xlabel = "x", ylabel = "density")
plot!(x, vec(rho_llf), label = "LLF")
```

## 4. A 2D instability

The problems in `Honghu.Problems` come ready to run: each returns the simulation and its end time. Run the Kelvin-Helmholtz instability, a dense slab sliding past lighter gas, on $256^2$ cells, and save a snapshot every 0.2 for ParaView:

```julia
sim, tmax = Honghu.Problems.kelvin_helmholtz(n = 256)
run!(sim; tmax = 2.0, outdir = "kh", dtout = 0.2)
plotstate(sim, var = :density, c = :magma)
```

In 2D, `plotstate` draws a map. The two shear layers have rolled up into vortices:

![The density of the Kelvin-Helmholtz instability at t = 0.8, 1.4 and 2.0, on 256^2 cells.](figures/kh.png)

The folder `kh` now holds `data_00000.vti` to `data_00010.vti`, which ParaView opens as one time series. To watch the instability grow, run it again as an animation:

```julia
sim, tmax = Honghu.Problems.kelvin_helmholtz(n = 128)
animate_run(sim; tmax = 2.0, nframes = 50, var = :density, filename = "kh.gif", c = :magma)
```

Open `kh.gif` in a browser.

## 5. A 3D blast wave on several threads

Honghu spreads its work over threads. Check how many you have:

```julia
Threads.nthreads()
```

If this is 1, quit Julia and start it again with `julia -t auto` (or `julia --project=. -t auto` in a clone). Then run a point explosion in a $96^3$ box, the Sedov blast:

```julia
using Honghu, Plots
sim, tmax = Honghu.Problems.sedov_blast(n = 96)
run!(sim; tmax)
plotstate(sim, var = :density)
```

In 3D, `plotstate` shows the slice through the middle of the box. The last line `run!` printed gives the number of threads and the speed in cell updates per second. The shock is a sphere on a Cartesian grid, at the radius of the similarity solution, $R = 1.15\,(E t^2/\rho)^{1/5} = 0.35$:

![The density in the mid-plane, and of every cell against its radius, with the Sedov-Taylor radius.](figures/sedov.png)

## 6. A radiation problem

Now add radiation. A cold, opaque slab is heated from its left side by a hot wall, and the radiation diffuses in: this is a Marshak wave. In code units, with $c = a_r = 1$, give the radiation physics: the speed of light, the radiation constant and an opacity:

```julia
rad = RadiationPhysics(c = 1.0, chat = 1.0, a_rad = 1.0, opacity = ConstantOpacity(300.0),
                       beta_order = 0)
```

The wall holds the radiation at the energy density of $T = 1$, $E = a_r T^4 = 1$, with no flux; the other side is open. The gas does not move (`hydro = false`), but it is heated by the radiation:

```julia
wall = Fixed((1.0, 0.0, 0.0, 0.0))   # (E, Fx, Fy, Fz)
sim = Simulation(n = (256, 1, 1), eos = IdealGas(gamma = 5/3, cv = 1.0),
                 radiation = rad, hydro = false, boundaries = Boundaries(Outflow()),
                 radiation_boundaries = Boundaries((wall, Outflow()), (Outflow(), Outflow()),
                                                   (Outflow(), Outflow())))
set_initial_conditions!(sim) do x, y, z
    (rho = 1.0, T = 1e-4)
end
run!(sim; tmax = 1.0)
```

The initial radiation energy is $a_r T^4$, in equilibrium with the cold gas. Plot the two temperatures near the wall:

```julia
x = coordinates(sim.grid, 1)
Trad, _ = field(sim, :Trad)
Tgas, _ = field(sim, :temperature)
plot(x, vec(Trad), label = "T_rad", xlims = (0, 0.12), xlabel = "x", ylabel = "temperature")
plot!(x, vec(Tgas), label = "T_gas", ls = :dash)
```

![$T_\mathrm{rad}$ (solid) and $T_\mathrm{gas}$ (dashed) at t = 0.1, 0.3 and 1; your plot is the curve at t = 1.](figures/marshak.png)

The radiation runs ahead, and the gas follows behind it: at the front the two temperatures differ, and behind it they are equal.

## 7. Where to go next

- [How to set up a simulation](howto-setup.md): your own problems, and how to add radiation in groups, a magnetic field, self-gravity, particles and photochemistry.
- [How to run and analyse a simulation](howto-run.md): output and restarts, plotting, threads, and comparing schemes.
- The Physics menu explains the equations and the methods, starting from the [Overview of the methods](overview.md).
- [Test problems and verification](verification.md) lists every built-in problem and what it tests.
