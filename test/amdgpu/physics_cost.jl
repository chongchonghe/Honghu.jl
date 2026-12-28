# What each piece of physics costs on one GPU, in nanoseconds per cell update.
#
#   julia --project=test/amdgpu -t 8 test/amdgpu/physics_cost.jl [n] [blocks] [--backend=cpu]
#
# One case per row, each adding one thing to a case above it, all on n^3 cells (default 128
# on a GPU, 48 on the CPU) with PPM, HLLC (HLLD with MHD) and SSP-RK2. A cell update is one
# whole step of one cell: both Runge-Kutta stages of the gas and every radiation substep with
# its implicit coupling and chemistry. So `ns = time of a step / number of cells`.
#
# The number of radiation substeps is set, not left to the flow: the reduced speed of light
# asks for more of them than `max_radiation_substeps`, which then shortens the gas step until
# exactly that many fit. Every substep has the same Courant number in every case. The script
# counts the substeps and the solver's steps, and fails if a case took another number.
#
#  - Radiation: a hot sphere full of radiation in a moving gas with a power-law opacity, the
#    flow of `radiation_gpu.jl`, in a periodic box.
#  - Photochemistry: the D-type front, hydrogen with one ionizing band. "Transport only" is
#    the same box and three species without the chemistry, so the rows below it show the burn.
#  - Self-gravity: the gas of the sphere with the default solver, in the periodic box and with
#    outflow faces, whose gravity is isolated. Its density changes in every step, so every
#    step solves.
#
# A step is timed in blocks of about a second. The table gives the median block and the
# fastest; when they differ by more than a few per cent, another program was on the device
# and the run is worth repeating. It is not one of the unattended scripts (`*_gpu.jl`).

include(joinpath(@__DIR__, "common.jl"))

const NCELL = length(ARGS_POS) >= 1 ? parse(Int, ARGS_POS[1]) : throughput_grid(gpu=128, cpu=48)
const NBLOCK = length(ARGS_POS) >= 2 ? parse(Int, ARGS_POS[2]) : 7
ON_GPU && Main.AMDGPU.allowscalar(false)
FFTW.set_num_threads(Threads.nthreads())     # one unless told otherwise; the CPU's self-gravity

const GAS = (; reconstruction=PPM(), integrator=SSPRK2())

function sphere(n; groups=0, substeps=1, mhd=false, dust=false, gravity=nothing, bc=Periodic())
    rad = groups == 0 ? nothing :
          RadiationPhysics(; c=20.0, chat=5.0, a_rad=1.0,
                           groups=groups == 1 ? Honghu.GREY : RadiationGroups(0.1, 20.0, groups),
                           opacity=PowerLawOpacity(kappa0=30.0, rho0=1.0, T0=1.0, m=0.0, n=-0.5),
                           (dust ? (; dust=BateKetoDust(coefficient=1e2)) : (;))...)
    sim = Simulation(; n=(n, n, n), GAS..., riemann=mhd ? HLLD() : HLLC(), mhd, radiation=rad,
                     max_radiation_substeps=substeps, eos=IdealGas(gamma=5 / 3, cv=1.5),
                     boundaries=Boundaries(bc), gravity, BUILD_KW...)
    set_initial_conditions!(sim) do x, y, z
        hot = (x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2 < 0.06
        s = (rho=1 + 0.5sinpi(2x), vx=0.3, vy=-0.2sinpi(2y), p=hot ? 3.0 : 0.5)
        s = mhd ? (; s..., bx=0.5, by=0.2, bz=0.1) : s
        groups == 0 ? s : (; s..., Erad=hot ? 5.0 : 0.1)
    end
    return sim
end

front(n; substeps, solver) =
    Honghu.Problems.dtype_front(; n, solver, GAS..., max_radiation_substeps=substeps, BUILD_KW...)[1]
# the box of the front with its band and its three species, and no chemistry
function front_transport(n; substeps)
    a = front(8; substeps, solver=BackwardEulerChem())
    g = a.grid
    sim = Simulation(; n=(n, n, n), xlo=g.xlo, xhi=g.xhi, GAS..., radiation=a.radiation, eos=a.eos,
                     boundaries=a.boundaries, radiation_boundaries=a.radiation_boundaries,
                     nscalars=3, max_radiation_substeps=substeps, BUILD_KW...)
    u = a.U[:, g.lo...]
    set_initial_conditions!((x, y, z) -> (rho=u[1], p=Honghu.pressure(a.eos, u[1], u[5]),
                                          X=Tuple(u[6:8] ./ u[1]), Erad=0.0), sim)
    return sim
end

ros, be = RosenbrockChem(), BackwardEulerChem()
# (label, radiation substeps, the simulation on n^3 cells)
const CASES = [
    ("hydro", 0, n -> sphere(n)),
    ("hydro + grey radiation", 1, n -> sphere(n; groups=1, substeps=1)),
    ("hydro + grey radiation", 3, n -> sphere(n; groups=1, substeps=3)),
    ("hydro + 4 radiation groups", 1, n -> sphere(n; groups=4, substeps=1)),
    ("hydro + 4 radiation groups", 3, n -> sphere(n; groups=4, substeps=3)),
    ("hydro + 4 radiation groups + dust", 1, n -> sphere(n; groups=4, substeps=1, dust=true)),
    ("hydro + 3 species + ionizing band, transport only", 1, n -> front_transport(n; substeps=1)),
    ("... + H photoionization, RosenbrockChem", 1, n -> front(n; substeps=1, solver=ros)),
    ("... + H photoionization, RosenbrockChem", 3, n -> front(n; substeps=3, solver=ros)),
    ("... + H photoionization, BackwardEulerChem", 1, n -> front(n; substeps=1, solver=be)),
    ("... + H photoionization, BackwardEulerChem", 3, n -> front(n; substeps=3, solver=be)),
    ("MHD", 0, n -> sphere(n; mhd=true)),
    ("MHD + grey radiation", 1, n -> sphere(n; mhd=true, groups=1, substeps=1)),
    ("MHD + 4 radiation groups", 3, n -> sphere(n; mhd=true, groups=4, substeps=3)),
    ("hydro + self-gravity, periodic", 0, n -> sphere(n; gravity=SelfGravity(G=1.0))),
    ("hydro + self-gravity, isolated", 0, n -> sphere(n; gravity=SelfGravity(G=1.0), bc=Outflow())),
]

function timed(mk)
    dev = ON_GPU ? device_sim(mk) : mk()
    steps(k) = (@elapsed begin
                    for _ in 1:k
                        step!(dev)
                    end
                    synchronize()
                end) / k
    steps(2)
    k = clamp(ceil(Int, 1 / steps(2)), 1, 200)
    d = dev.diag
    before = (d.steps, d.rad_substeps, d.chem_cells, d.chem_steps)
    ts = sort!([steps(k) for _ in 1:NBLOCK])
    ds, dr, dc, dw = (d.steps, d.rad_substeps, d.chem_cells, d.chem_steps) .- before
    dr % ds == 0 || error("$dr radiation substeps in $ds steps")
    d.newton_failures == 0 || error("$(d.newton_failures) failed coupling solves")
    out = (; median=ts[(end + 1) ÷ 2], best=ts[1], substeps=dr ÷ ds, work=dc == 0 ? NaN : dw / dc,
           failures=d.chem_failures, finite=ON_GPU ? finite_state(dev) : all(isfinite, dev.U))
    dev = nothing
    GC.gc()
    return out
end

function main()
    ok = true
    hydro = NaN
    @printf("\n%d^3 cells, PPM, SSP-RK2, median and fastest of %d blocks\n\n", NCELL, NBLOCK)
    println("| # | physics | radiation substeps | ns per cell update | fastest | relative to hydro | Mzcps | chemistry solver steps per cell |")
    println("|--:|:--|--:|--:|--:|--:|--:|--:|")
    for (m, (label, nsub, mk)) in enumerate(CASES)
        r = try
            timed(() -> mk(NCELL))
        catch e
            e isa ArgumentError || rethrow()     # refused on this device by name
            println("| $m | $label | $(nsub == 0 ? "--" : nsub) | not on a device | | | | |")
            continue
        end
        ns, best = (1e9 / NCELL^3) .* (r.median, r.best)
        m == 1 && (hydro = ns)
        r.substeps == nsub || (ok = false; println("CASE $m TOOK $(r.substeps) SUBSTEPS"))
        ok &= r.finite
        @printf("| %d | %s | %s | %.2f | %.2f | %.1f | %.1f | %s |\n", m, label, nsub == 0 ? "--" : nsub,
                ns, best, ns / hydro, 1e3 / ns, isnan(r.work) ? "" : @sprintf("%.1f", r.work))
        r.failures > 0 && println("CASE $m HAD $(r.failures) FAILED CHEMISTRY SOLVES")
        record!(; test="physics_cost", kind="throughput", grid="$(NCELL)^3", scheme="$label, $nsub substeps",
                steps=NBLOCK, mzcps=1e3 / ns, ns_per_cell=ns, finite=r.finite)
        flush(stdout)
    end
    return ok
end
exit(main() ? 0 : 1)
