# Honghu.jl

[![](https://zenodo.org/badge/DOI/10.5281/zenodo.23569081.svg)](https://doi.org/10.5281/zenodo.23569081)

<p align="center"><img src="docs/figures/honghu-logo.png" alt="Honghu.jl logo" width="300"></p>

Honghu is named after 鸿鹄 (hóng hú), an ancient Chinese term for the large, high-flying swan.

Honghu is a three-dimensional radiation-magnetohydrodynamics code in pure Julia, created and written by [Chong-Chong He](https://chongchonghe.github.io/) ([He 2026](https://doi.org/10.5281/zenodo.23569082)). It solves the Euler equations or ideal MHD with constrained transport, coupled to two-moment (M1) radiation transport (grey or multigroup), self-gravity, gravitating and sink particles, supernova feedback from star particles, photoionization chemistry, radiative cooling and turbulence driving, in one, two or three dimensions on a uniform Cartesian grid. New algorithms for astrophysical radiation MHD are designed and tested here before they are used in large simulations.

Honghu aims at the frontier of numerical methods. For each part of the scheme it uses the best algorithm that the evidence supports, written as short, allocation-free kernels for one cell, which the same code runs multithreaded on a CPU and on a GPU, for every physics module. Many of its methods come from [Quokka](https://github.com/quokka-astro/quokka), a GPU-accelerated adaptive-mesh code for astrophysical radiation hydrodynamics and MHD ([Wibking & Krumholz 2022](https://scixplorer.org/abs/2022MNRAS.512.1430W/abstract)). The author is a core developer of Quokka and the first author of the papers on its radiation time integration, multigroup radiation and particle methods ([He, Wibking & Krumholz 2024a](https://scixplorer.org/abs/2024MNRAS.531.1228H/abstract), [2024b](https://scixplorer.org/abs/2024MNRAS.535.3059H/abstract); [He et al. 2026](https://scixplorer.org/abs/2026OJAp....959235H/abstract)). Honghu is not a port of Quokka: where a method that Quokka uses is not the best available, Honghu uses a better one, and the documentation names the test that decided it ([where Honghu departs from Quokka](docs/overview.md#where-honghu-departs-from-quokka)). A method proven here on a uniform grid can still move into Quokka's adaptive-mesh GPU runs. Honghu itself runs on one shared-memory node. Its short kernels also make it a code that students can read and run on a laptop.

## Methods developed with Honghu

Both methods replace a global approximation that slows waves everywhere with a local one, derived from a von Neumann stability analysis of the scheme, that acts only in the cells that need it.

- **Adaptive reduced speed of light approximation (ARSA)** ([He, Krumholz & Wibking 2026](https://scixplorer.org/abs/2026arXiv261121353H/abstract)). The reduced speed of light approximation (RSLA) eases the time step of radiation hydrodynamics, but in optically thick gas it makes thermal relaxation too slow. ARSA sets the reduction factor $\hat c/c$ in each cell and frequency group from the stability bound of the IMEX update, with no tunable parameter, and restores $\hat c = c$ where the exchange with the gas damps the unstable modes. On the Mach 5 supercritical radiative shock its $L_1$ error is 0.17%, against 3.39% for the RSLA at the same cost; the gain is smaller where radiation holds much of the heat capacity. [Method](docs/radiation.md#the-adaptive-rsla).
- **Adaptive Boris correction** ([He 2026](https://scixplorer.org/abs/2026arXiv261200378H/abstract)). In strongly magnetised, low-density plasma the Alfvén speed sets an explicit time step far below that of the flow. The Boris correction caps the wave speeds with an extra inertia, but slows the waves in every cell. The adaptive Boris correction gives each cell the smallest inertia that keeps it stable at the step set by a floor $c_{B,0}$, from the stability bound of the HLL or HLLD update, and is ideal MHD wherever the fast waves fit the step. For an Alfvén pulse in dense gas next to a light, magnetised region, it keeps the error of the run with no Boris (0.83%) with 50 times fewer steps, where the Boris correction has an error of 55%; in a standing wave that fills the domain, the varying inertia does not conserve the wave energy. [Method](docs/boris.md), [tests](docs/tests-mhd.md#boris-correction).

## Physics and numerical methods

| Physics                                                                                                                                          | Numerical methods                                                                                                                                                                                                                                                  |
|:-------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [Hydrodynamics](docs/hydrodynamics.md), with passive scalars                                                                                     | finite volumes, PCM, PLM or PPM reconstruction, shock flattening, HLLC or LLF, SSP Runge-Kutta; optional dual energy                                                                                                                                              |
| [Ideal MHD](docs/mhd.md)                                                                                                                         | HLLD, LLF or HLL; constrained transport with the Q26 EMF ([Kriel et al. 2026](https://scixplorer.org/abs/2026arXiv260910816K/abstract)) and the averaging of Londrillo & Del Zanna (2004); the Boris correction and the [adaptive Boris correction](docs/boris.md) |
| [Radiation](docs/radiation.md): the M1 moment equations, grey or in frequency groups, mixed frame, with dust-gas thermal coupling                | HLL transport; IMEX PD-ARS, with the matter-radiation coupling implicit; the standard or adaptive reduced speed of light                                                                                                                                           |
| [Self-gravity](docs/gravity.md)                                                                                                                  | FFT or geometric multigrid; periodic or isolated boundaries                                                                                                                                                                                                         |
| [Particles](docs/particles.md) that gravitate with the gas, sinks that accrete it and form from it, and massive stars that explode as supernovae | cloud-in-cell deposit and interpolation, kick-drift-kick; Bondi-Hoyle-Lyttleton accretion (Krumholz et al. 2004) and Jeans formation, as Quokka; supernovae as heat plus the terminal momentum where the remnant is unresolved (He et al. 2026)                    |
| [Photochemistry](docs/photochemistry.md): hydrogen photoionization, with its heating and cooling                                                 | networks generated by JAFF; an error-controlled Rosenbrock integrator or backward Euler per cell                                                                                                                                                                   |
| [Radiative cooling](docs/cooling.md) from a table resampled from Grackle, or a law of your own                                                   | operator split; the table's rate integrated exactly per cell (Townsend 2009), or an adaptive Heun-Euler pair                                                                                                                                                       |
| [Turbulence driving](docs/hydrodynamics.md#turbulence-driving) towards a velocity dispersion                                                     | Fourier modes driven by an Ornstein-Uhlenbeck process (Federrath et al. 2010), TurbGen's pattern to round-off, on a GPU too                                                                                                                                        |

The [overview of the methods](docs/overview.md) says how a step combines the modules, and lists the limitations: no adaptive mesh refinement and no MPI.

## Speed

On one core of an Apple M5 Max laptop, a $128^3$ blast wave runs at 8.3 million cell updates per second with hydrodynamics, 3.3 million with radiation and 3.4 million with MHD. The MHD speeds on CPUs in this section were measured before MHD fused its reconstruction into the Riemann solver, which makes it faster on many cores, and on one core slower by a few percent with PLM, which they use, and 11% with PPM, the default ([Performance](docs/performance.md#a-test-run-on-a-cpu-and-gpu-node)). Two comparisons with the Athena codes, on their own test problems, put these numbers in context.

### Compared with the CPU code Athena++

Athena++ ([Stone et al. 2020](https://scixplorer.org/abs/2020ApJS..249....4S/abstract)) is a production MHD code in C++, written for CPUs. On one core, Honghu as of November 2026, before that change, ran Athena++'s own MHD blast wave at 91% of Athena++'s speed.

> Athena++'s MHD blast wave (`inputs/mhd/athinput.blast`: PLM, HLLD, CFL 0.3, periodic boundaries) at $128^3$ as one block, 40 steps with no output, on one core of an AMD Threadripper PRO 7975WX (Zen 4). Speed in million cell updates per second.

| Code     | Build                                                                | Speed |
|:---------|:---------------------------------------------------------------------|------:|
| Athena++ | Intel icpx, `-O3 -ipo -qopenmp-simd -march=native -fp-model=precise` |  2.91 |
| Honghu   | Julia 1.13                                                           |  2.64 |

### Compared with the GPU code AthenaK

AthenaK ([Stone et al. 2024](https://scixplorer.org/abs/2024arXiv240916053S/abstract)) is a performance-portable version of Athena++, built on Kokkos and optimised for GPUs. The paper reports its speed on CPUs and GPUs for the 3D linear-wave test. Honghu ran the same test with [the same setup](docs/performance.md#speed-against-athenak), on CPUs and on an AMD MI210, the single-die version of the MI250 of AthenaK's paper, where the whole step, hydrodynamic or MHD, runs on the device and gives the CPU's answer to the bit.

> Performance of AthenaK and Honghu on 8 CPUs and 1 GPU. Speed in million cell updates per second. 3D linear wave: PLM of the primitive variables with the van Leer limiter, the LLF (Rusanov) Riemann solver, SSP-RK2 (Heun's method, AthenaK's `rk2`) and a Courant number of 0.3. On CPUs, $128^3$ as one block; on GPUs, $512\times256\times256$. Honghu's grid is one uniform block, with ghost cells only at the domain boundary; AthenaK divides the GPU grid into $128^3$ MeshBlocks, each with its own layer of ghost cells, which it fills from the neighbouring blocks at every stage. The AthenaK rows are the numbers its paper reports, on its authors' machines; An MI250 has two graphics compute dies (GCDs) and an MI210 one, with the same number of compute units and the same memory per die; AthenaK's GPU number is taken to be for one GCD (its paper does not say).

| Code                | Device                     | Hydro |  MHD |
|:--------------------|:---------------------------|------:|-----:|
| AthenaK (published) | Apple M1 Pro (8 CPU cores) |    34 |   11 |
| Honghu              | Apple M2 Max (8 CPU cores) |  34.8 | 17.0 |
| Honghu              | Apple M5 Max (8 CPU cores) |  52.7 | 23.0 |
| AthenaK (published) | AMD MI250 GPU (one GCD)    |   405 |  190 |
| Honghu              | AMD MI210 GPU (one GCD)    |   475 |  217 |

[Performance](docs/performance.md) has the builds and flags, the differences between the schemes, Honghu on 1, 4 and 8 cores and on other GPU grids, the cost of each kernel and the scaling with threads. To run on a GPU, build the simulation on the CPU and move it to the device:

```julia
using Honghu, AMDGPU, KernelAbstractions
sim, tend = Honghu.Problems.linear_wave(nx = 512, ny = 256, nz = 256, reconstruction = PLM(VanLeer()),
                                        riemann = LLF(), integrator = SSPRK2(), cfl = 0.3)
gpu = Honghu.on_backend(sim, Honghu.KABackend(ROCBackend(); Honghu.MI250X_WORKGROUPS...))
while gpu.t < tend
    step!(gpu)
end
```

## Verification

The test suite compares Honghu with exact and analytic solutions: the Sod shock tube, radiation diffusion, the Mach 3 radiative shock of Lowrie & Edwards (2008) with its Zel'dovich spike, the radius of a Sedov blast, Jeans waves, Bondi-Hoyle accretion and the growth of a Strömgren sphere. It measures the order of convergence of sound, Alfvén and fast magnetosonic waves and of the Poisson solvers, and checks conservation on periodic boundaries and that the same problem gives the same answer along x, y and z. MHD shock tubes are compared with Quokka's runs, since Honghu has no exact MHD Riemann solver, and Marshak waves are checked for their expected behaviour, without a reference solution.

[Test problems](docs/verification.md) lists the built-in problems, with a reference solution where there is one, and links one page per area with their setups and results. The figures on those pages are made by scripts in `docs/`.

## Why Honghu

For over a decade, [pyro](https://github.com/python-hydro/pyro2) ([Zingale 2014](https://scixplorer.org/abs/2014A%26C.....6...52Z/abstract); [Harpole et al. 2019](https://scixplorer.org/abs/2019JOSS....4.1265H/abstract)) has been a standard way to learn computational hydrodynamics through readable 2D finite-volume solvers in Python. Honghu brings that style (short kernels, built-in test problems, and single-call execution and plotting) to three dimensions, ideal MHD with constrained transport, and grey or multigroup M1 radiation.

- Honghu runs current methods of production radiation-MHD codes, including the stiffly accurate IMEX integrator for radiation hydrodynamics ([He, Wibking & Krumholz 2024a](https://scixplorer.org/abs/2024MNRAS.531.1228H/abstract)), second order and accurate in the diffusion limit even in cells many mean free paths thick; mixed-frame multigroup radiation transport ([He, Wibking & Krumholz 2024b](https://scixplorer.org/abs/2024MNRAS.535.3059H/abstract)); the constrained transport of [Kriel et al. (2026)](https://scixplorer.org/abs/2026arXiv260910816K/abstract), whose EMF scheme matches the accuracy of existing schemes, is more stable in reconnection-dominated flows, runs 25 to 60% faster on GPUs, and keeps $\nabla\cdot\mathbf{B}$ at round-off; and HLLC and HLLD with the low-dissipation and carbuncle corrections of [Minoshima & Miyoshi (2021)](https://scixplorer.org/abs/2021JCoPh.44610639M/abstract).
- Every hot kernel is multithreaded and allocation-free, guarded by allocation tests in the suite.
- Adding an equation of state, opacity law, Riemann solver, reconstruction scheme, coupling solver, or speed-of-light limiter takes a type and a few methods. Julia's multiple dispatch compiles user types into the core kernels; see [How to add your own physics](docs/howto-setup.md#add-your-own-physics).
- Honghu depends on three standard libraries and four SciML packages; plotting is a package extension that loads only when you load Plots. It is tested on the current Julia release, 1.13, in CI, and every page of the [documentation site](https://chongchonghe.github.io/Honghu.jl/) is published as both HTML and Markdown (bundled in `honghu-docs.md` and indexed by `llms.txt`).

| Kelvin-Helmholtz instability | Sedov blast |
|:---:|:---:|
| ![Kelvin-Helmholtz](docs/figures/kh.gif) | ![Sedov blast](docs/figures/sedov.gif) |
| $512^2$, PPM + SSPRK3 | density in the mid-plane slice, $64^3$, PPM + SSPRK3 |
| M1 radiation shadow | Orszag-Tang MHD vortex |
| ![shadow](docs/figures/shadow.gif) | ![Orszag-Tang](docs/figures/orszag_tang.gif) |
| $500\times200$, a beam striking an opaque clump; colour is $\log_{10}E_r$ over ten decades | density, $256^2$, HLLD + constrained transport, PPM + SSPRK2 |

## Install

Honghu requires Julia 1.13 or newer. In the Julia REPL, in the environment of your own project:

```julia
using Pkg; Pkg.develop(url = "https://github.com/chongchonghe/Honghu.jl")
Pkg.add("Plots")   # optional, for plotting
```

[Getting started](docs/getting-started.md) also shows how to work from a clone.

## A first run

A shock tube in five lines, and its plot:

```julia
using Honghu
sim = Simulation(n = (256, 1, 1), eos = IdealGas(gamma = 1.4), boundaries = Boundaries(Outflow()))
set_initial_conditions!(sim) do x, y, z
    x < 0.5 ? (rho = 1.0, p = 1.0) : (rho = 0.125, p = 0.1)
end
run!(sim, tmax = 0.2)

using Plots       # if installed
plotpanels(sim)   # density, speed, pressure, temperature
```

## Documentation

The [documentation site](https://chongchonghe.github.io/Honghu.jl/) has six menus:

- [Getting started](docs/getting-started.md), a tutorial: install Honghu, then run and plot problems in 1D, 2D and 3D.
- How-to guides, for a task at hand: [How to set up a simulation](docs/howto-setup.md) (built-in problems, your own problem, radiation, source terms, your own physics) and [How to run and analyse a simulation](docs/howto-run.md) (threads, output, plotting, comparing schemes).
- Physics, the equations and numerical methods: an [overview of the methods](docs/overview.md), and one page per module, linked in [the table above](#physics-and-numerical-methods).
- Test problems: [every built-in problem](docs/verification.md), and one page per area with each problem's setup, reference solution and results: [hydrodynamics](docs/tests-hydrodynamics.md), [radiation](docs/tests-radiation.md), [MHD](docs/tests-mhd.md), [self-gravity](docs/tests-gravity.md), [particles](docs/tests-particles.md), [photochemistry](docs/tests-photochemistry.md) and [cooling](docs/tests-cooling.md).
- Reference: the [API](https://chongchonghe.github.io/Honghu.jl/reference/), built from every docstring, and [performance](docs/performance.md).
- Notes: [how this documentation is built](docs/documentation.md).

Each page is also published as Markdown, and `honghu-docs.md` holds all of them in one file.

## References

- [He (2026)](https://doi.org/10.5281/zenodo.23569082), Zenodo, doi:10.5281/zenodo.23569082: Honghu.jl v0.1.0, this code
- [Wibking & Krumholz (2022)](https://scixplorer.org/abs/2022MNRAS.512.1430W/abstract), *MNRAS* 512, 1430: Quokka
- [He, Wibking & Krumholz (2024a)](https://scixplorer.org/abs/2024MNRAS.531.1228H/abstract), *MNRAS* 531, 1228: an asymptotically correct implicit-explicit time integration for radiation hydrodynamics, in Quokka
- [He, Wibking & Krumholz (2024b)](https://scixplorer.org/abs/2024MNRAS.535.3059H/abstract), *MNRAS* 535, 3059: mixed-frame multigroup radiation hydrodynamics, in Quokka
- [He et al. (2026)](https://scixplorer.org/abs/2026OJAp....959235H/abstract), *The Open Journal of Astrophysics* 9, 159235: GPU-accelerated particle-mesh interactions, in Quokka
- [He, Krumholz & Wibking (2026)](https://scixplorer.org/abs/2026arXiv261121353H/abstract), arXiv:2611.21353: the adaptive reduced speed of light approximation (`StabilityBound`), in Honghu
- [He (2026)](https://scixplorer.org/abs/2026arXiv261200378H/abstract), arXiv:2612.00378: the adaptive Boris correction (`AdaptiveBoris`)
- [Kriel et al. (2026)](https://scixplorer.org/abs/2026arXiv260910816K/abstract), arXiv:2609.10816: Quokka's MHD module, its constrained transport and the Q26 EMF
- [Stone et al. (2020)](https://scixplorer.org/abs/2020ApJS..249....4S/abstract), *ApJS* 249, 4: Athena++, in the speed comparison
- [Stone et al. (2024)](https://scixplorer.org/abs/2024arXiv240916053S/abstract), arXiv:2409.16053: AthenaK, in the speed comparison
- [Colella & Woodward (1984)](https://scixplorer.org/abs/1984JCoPh..54..174C/abstract), *JCP* 54, 174: PPM
- [Toro (2009)](https://doi.org/10.1007/b79761), *Riemann Solvers and Numerical Methods for Fluid Dynamics*: HLLC, exact Riemann solver
- [Miyoshi & Kusano (2005)](https://scixplorer.org/abs/2005JCoPh.208..315M/abstract), *JCP* 208, 315: HLLD
- [Minoshima & Miyoshi (2021)](https://scixplorer.org/abs/2021JCoPh.44610639M/abstract), *JCP* 446, 110639: low-dissipation HLLD, and its HLLC limit
- [Londrillo & Del Zanna (2004)](https://scixplorer.org/abs/2004JCoPh.195...17L/abstract), *JCP* 195, 17: EMF averaging for constrained transport
- [Levermore (1984)](https://scixplorer.org/abs/1984JQSRT..31..149L/abstract), *JQSRT* 31, 149: M1 closure
- [Balsara (1999)](https://scixplorer.org/abs/1999JQSRT..61..617B/abstract), *JQSRT* 61, 617: frozen-Eddington-tensor wave speeds
- [Skinner & Ostriker (2013)](https://scixplorer.org/abs/2013ApJS..206...21S/abstract), *ApJS* 206, 21: M1 wave speeds, reduced speed of light
- [Chu et al. (2019)](https://scixplorer.org/abs/2019JCoPh.389...62C/abstract), *JCP* 389, 62: IMEX PD-ARS
- [Vaytet et al. (2011)](https://scixplorer.org/abs/2011JQSRT.112.1323V/abstract), *JQSRT* 112, 1323: multigroup M1, and the frequency-dependent Marshak wave
- [Lowrie & Edwards (2008)](https://scixplorer.org/abs/2008ShWav..18..129L/abstract), *Shock Waves* 18, 129: radiative shock solutions
- [Zingale (2014)](https://scixplorer.org/abs/2014A%26C.....6...52Z/abstract), *Astronomy and Computing* 6, 52; [Harpole et al. (2019)](https://scixplorer.org/abs/2019JOSS....4.1265H/abstract), *JOSS* 4, 1265: pyro

## Contributing, support and citing

Questions, bug reports and feature requests are welcome on the [issue tracker](https://github.com/chongchonghe/Honghu.jl/issues). [CONTRIBUTING.md](https://github.com/chongchonghe/Honghu.jl/blob/main/CONTRIBUTING.md) explains how to report a problem, how to propose a change, and how to run the tests and the documentation build. Everyone taking part is expected to follow the [code of conduct](https://github.com/chongchonghe/Honghu.jl/blob/main/CODE_OF_CONDUCT.md). Honghu is maintained by its author, who reads every issue and decides what is merged.

If you use Honghu in your research, please cite the Zenodo record of the version you used; for v0.1.0 that is [10.5281/zenodo.23569082](https://doi.org/10.5281/zenodo.23569082). Every release is archived on Zenodo, and the DOI [10.5281/zenodo.23569081](https://doi.org/10.5281/zenodo.23569081) always resolves to the latest version; each version also has its own DOI, listed on that page. [CITATION.cff](https://github.com/chongchonghe/Honghu.jl/blob/main/CITATION.cff) holds the metadata, and GitHub's "Cite this repository" button formats it.

## License

MIT; see [LICENSE](https://github.com/chongchonghe/Honghu.jl/blob/main/LICENSE).

## Author

[Chong-Chong He](https://chongchonghe.github.io/) (chongchong.he@anu.edu.au).
