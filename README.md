# Honghu.jl

[![](https://zenodo.org/badge/DOI/10.5281/zenodo.23569081.svg)](https://doi.org/10.5281/zenodo.23569081)

<p align="center"><img src="docs/figures/honghu-logo.png" alt="Honghu.jl logo" width="300"></p>

Honghu is named after 鸿鹄 (hóng hú), an ancient Chinese term for the large, high-flying swan.

**Three-dimensional radiation magnetohydrodynamics in pure Julia, at the frontier of numerical methods: written for method development, teaching, and laptop runs.**

Honghu ([He 2026](https://doi.org/10.5281/zenodo.23569082)) solves the Euler equations, or the equations of ideal MHD, coupled to the two-moment (M1) radiation transport equations (grey or multigroup) in one, two, or three dimensions on a uniform Cartesian grid. New numerical methods are developed and tested in Honghu first, and go into production runs with [Quokka](https://github.com/quokka-astro/quokka), a GPU code for astrophysical radiation hydrodynamics ([Wibking & Krumholz 2022](https://scixplorer.org/abs/2022MNRAS.512.1430W/abstract); [He, Wibking & Krumholz 2024a](https://scixplorer.org/abs/2024MNRAS.531.1228H/abstract), [2024b](https://scixplorer.org/abs/2024MNRAS.535.3059H/abstract); [He et al. 2026](https://scixplorer.org/abs/2026OJAp....959235H/abstract)), once they are proven. Honghu shares Quokka's baseline algorithms and writes them in compact, readable Julia, so that students can study them and developers can test new ideas quickly.

## Speed against Athena++

Athena++ ([Stone et al. 2020](https://scixplorer.org/abs/2020ApJS..249....4S/abstract)) is a production MHD code in C++, tuned for Intel CPUs and compilers. On one core of an AMD Threadripper PRO 7975WX (Zen 4), Honghu runs Athena++'s own MHD blast at **91% of Athena++'s speed**. The problem is `inputs/mhd/athinput.blast` (PLM, HLLD, CFL 0.3, periodic) at $128^3$ as one block, 40 steps, no output:

| Code | Build | Mcell-updates/s |
|:---|:---|---:|
| Athena++ | Intel icpx, `-O3 -ipo -qopenmp-simd -march=native -fp-model=precise` | 2.91 |
| **Honghu** | Julia 1.13 | **2.64** |


[Performance](docs/performance.md) has the builds, the flags, the differences between the two schemes, and the cost of each kernel.

## Why Honghu

For over a decade, [pyro](https://github.com/python-hydro/pyro2) ([Zingale 2014](https://scixplorer.org/abs/2014A%26C.....6...52Z/abstract); [Harpole et al. 2019](https://scixplorer.org/abs/2019JOSS....4.1265H/abstract)) has been a standard way to learn computational hydrodynamics through readable 2D finite-volume solvers in Python. Honghu brings that style (short kernels, built-in test problems, and single-call execution and plotting) to three dimensions, ideal MHD with constrained transport, and grey or multigroup M1 radiation.

- **C++ performance implemented in Julia.** On one core of an Apple M5 Max laptop, a $128^3$ blast wave runs at 8.3 million cell updates per second with hydrodynamics, 3.3 million with radiation, and 3.4 million with MHD; on four cores, hydrodynamics reaches 23 million. Every hot kernel is multithreaded and allocation-free, guarded by allocation tests in the suite (see [Performance](docs/performance.md)). On one core of a Linux server, Honghu runs Athena++'s MHD blast at 91% of the speed of Athena++ compiled with `icpx` (see [the comparison](#speed-against-athena) above).
- **The frontier of numerical methods.** Honghu is where new methods are developed and tested before they go into production codes such as Quokka. The adaptive reduced speed of light approximation ([He, Krumholz & Wibking 2026](https://scixplorer.org/abs/2026arXiv261121353H/abstract)) is an example: developed in Honghu, it is 20 times more accurate than the standard reduced speed of light approximation on a radiative shock, at the same cost. A Brent's method fix found here was upstreamed to SciML's BracketingNonlinearSolve.
- **State-of-the-art methods, shared with Quokka.** Honghu runs the methods of Quokka's production simulations: a stiffly accurate implicit-explicit (IMEX) integrator for radiation hydrodynamics ([He, Wibking & Krumholz 2024a](https://scixplorer.org/abs/2024MNRAS.531.1228H/abstract)), second order and correct in the diffusion limit even in cells many mean free paths thick; mixed-frame multigroup radiation transport ([He, Wibking & Krumholz 2024b](https://scixplorer.org/abs/2024MNRAS.535.3059H/abstract)); the constrained transport of Quokka's MHD module ([Kriel et al. 2026](https://scixplorer.org/abs/2026arXiv260910816K/abstract)), whose new EMF scheme is as accurate as the best existing ones, more stable in reconnection-dominated flows and 25 to 60% faster on GPUs, and which keeps $\nabla\cdot\mathbf{B}$ at round-off; and HLLC and HLLD Riemann solvers with the low-dissipation and carbuncle corrections of [Minoshima & Miyoshi (2021)](https://scixplorer.org/abs/2021JCoPh.44610639M/abstract). Its kernels transliterate to Quokka's C++ and back, so a method proven here goes straight into GPU production runs.
- **Verified against exact solutions.** Over 2600 tests check exact Riemann solutions, analytic diffusion and Marshak waves, the Sedov blast, the Lowrie & Edwards radiative shocks (including the Zel'dovich spike), measured convergence orders, and exact conservation, directional isotropy, and positivity. Every figure on the site is generated by scripts in `docs/`; see [hydrodynamics](docs/tests-hydrodynamics.md) and [radiation](docs/tests-radiation.md).
- **Extensible without overhead.** Adding an equation of state, opacity law, Riemann solver, reconstruction scheme, coupling solver, or speed-of-light limiter only requires defining a type and a few methods. Julia's multiple dispatch compiles user types into the core kernels without overhead; see [How to add your own physics](docs/howto-setup.md#add-your-own-physics).
- **Light and well documented.** Honghu depends on three standard libraries and four SciML packages; plotting is a package extension that loads only when you load Plots. It is tested on Julia 1.10 (LTS) and newer in CI, and every page of the [documentation site](https://chongchonghe.github.io/Honghu.jl/) is published as both HTML and Markdown (bundled in `honghu-docs.md` and indexed by `llms.txt`).

| Kelvin-Helmholtz instability | Sedov blast |
|:---:|:---:|
| ![Kelvin-Helmholtz](docs/figures/kh.gif) | ![Sedov blast](docs/figures/sedov.gif) |
| $512^2$, PPM + SSPRK3 | density in the mid-plane slice, $64^3$, PPM + SSPRK3 |
| **M1 radiation shadow** | **Orszag-Tang MHD vortex** |
| ![shadow](docs/figures/shadow.gif) | ![Orszag-Tang](docs/figures/orszag_tang.gif) |
| $500\times200$, a beam striking an opaque clump; colour is $\log_{10}E_r$ over ten decades | density, $256^2$, HLLD + constrained transport, PPM + SSPRK2 |

## Install

Honghu requires Julia 1.10 or newer. In the Julia REPL, in the environment of your own project:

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

- **[Getting started](docs/getting-started.md)**, a tutorial: install Honghu, then run and plot problems in 1D, 2D and 3D.
- **How-to guides**, for a task at hand: [How to set up a simulation](docs/howto-setup.md) (built-in problems, your own problem, radiation, source terms, your own physics) and [How to run and analyse a simulation](docs/howto-run.md) (threads, output, plotting, comparing schemes).
- **Physics**, the equations and numerical methods: an [overview of the methods](docs/overview.md), [hydrodynamics](docs/hydrodynamics.md), [radiation, with the matter-radiation coupling](docs/radiation.md), [MHD](docs/mhd.md), [self-gravity](docs/gravity.md), [particles](docs/particles.md) and [photochemistry](docs/photochemistry.md).
- **Test problems**: [every built-in problem](docs/verification.md), and one page per area with each problem's setup, reference solution and results: [hydrodynamics](docs/tests-hydrodynamics.md), [radiation](docs/tests-radiation.md), [MHD](docs/tests-mhd.md), [self-gravity](docs/tests-gravity.md), [particles](docs/tests-particles.md) and [photochemistry](docs/tests-photochemistry.md).
- **Reference**: the [API](https://chongchonghe.github.io/Honghu.jl/reference/), built from every docstring, and [performance](docs/performance.md).
- **Notes**: the design notes and measurements behind the methods, and [how this documentation is built](docs/documentation.md).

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
