# Reading Quokka checkpoints and plotfiles. data/quokka/mini is real output of the smallest size: PassiveScalar of Quokka 25.03 (commit ee7e2ed) on 8 x 4 x 4
# cells in 2 boxes, written by 2 MPI ranks to 2 files, with one scalar. It holds the checkpoint
# and the plotfile of step 2 and the inputs file. It varies along x only and has a
# box per file, so the finding of a value in the files is tested on data/quokka/cells, written by make_cells.jl.
# States are compared exactly: the reader copies values and does no arithmetic on them.
#
# This file is to take about a second in the suite, where compilation is all that counts. So the
# tests, which run once, are interpreted, as a module of their own; what needs neither the full
# reader nor a `Simulation` is tested on the function that does it; and there is one type of
# `Simulation`.
module TestQuokkaIO
Base.Experimental.@compiler_options compile=min optimize=0 infer=false
using Test, Honghu

const MINI = joinpath(@__DIR__, "data", "quokka", "mini")
# The largest `f(x)`, and whether all are true. Loops: a broadcast or a generator is compiled for
# its types, for longer than all these take.
function most(f, xs)
    m = -Inf
    for x in xs
        m = max(m, f(x))
    end
    return m
end
function every(f, xs)
    for x in xs
        f(x) || return false
    end
    return true
end
const QCHK, QPLT, QINPUTS = joinpath.(MINI, ("chk0000002", "plt0000002", "inputs.toml"))

# `read_quokka` without its keywords, each set of which is a compilation.
read_at(dir; T=Float64, corner=nothing, box_size=nothing, xlo=nothing, xhi=nothing, inputs=nothing, eint=nothing) =
    Honghu._read_quokka(T, dir, corner, nothing, box_size, xlo, xhi, inputs, nothing, eint)

@testset "Quokka: checkpoint, plotfile and cuboids" begin
    # A checkpoint is read by Quokka's fixed component order, a plotfile by field name.
    c, p = read_quokka(QCHK; inputs=QINPUTS), read_quokka(QPLT)
    @test c.kind === :checkpoint && p.kind === :plotfile
    @test c.U == p.U && c.eint == p.eint && size(c.U) == (6, 8, 4, 4) && size(c.eint) == (8, 4, 4)
    @test c.t == p.t > 0 && c.step == p.step == 2 && c.dt > 0 && p.dt == 0   # a plotfile has no dt
    @test c.xlo == p.xlo == (-1.0, 0.0, 0.0) && c.xhi == p.xhi == (1.0, 1.0, 1.0)
    @test c.nscalars == 1 && c.gamma == p.gamma == 1.4
    # the scalar is not constant, and the two energies agree to round-off
    @test c.U[6, 1, 1, 1] != c.U[6, 8, 1, 1]
    @test most(I -> abs(c.U[5, I] - (c.U[2, I]^2 + c.U[3, I]^2 + c.U[4, I]^2) / 2c.U[1, I] - c.eint[I]), CartesianIndices(c.n)) < 1e-14
    # The fixture moves along x only, so the order of the rows is tested by itself.
    names = ["z-GasMomentum", "scalar_0", "gasEnergy", "gasInternalEnergy", "x-GasMomentum", "gasDensity", "y-GasMomentum"]
    @test Honghu._quokka_components(:plotfile, names, 7, QPLT, nothing) == ([5, 4, 6, 0, 2, 1], 1, 3)

    # a cuboid across the boundary of the boxes, between cells 4 and 5
    s = read_at(QPLT; corner=[3, 2, 1], box_size=[4, 2, 3])
    shift = CartesianIndex(2, 1, 0)
    @test every(I -> s.eint[I] == p.eint[I+shift], CartesianIndices(s.n))
    @test every(q -> every(I -> s.U[q, I] == p.U[q, I+shift], CartesianIndices(s.n)), 1:6)
    @test s.cell_lo == (3, 2, 1) && s.n == (4, 2, 3) && s.domain_n == (8, 4, 4)
    @test s.xlo == (-0.5, 0.25, 0.0) && s.xhi == (0.5, 0.75, 0.75)
    @test read_at(QCHK; xlo=(-1, 0, 0), xhi=1, corner=[3, 2, 1], box_size=[4, 2, 3]).U == s.U
    f32 = read_at(QPLT; T=Float32)
    @test every(q -> f32.U[q] == Float32(p.U[q]), 1:length(p.U))

    # In `cells` a value says its component and cell, in boxes split along y and z, three of them in
    # one file, and the last in Float32 with ghost cells: a wrong offset, stride or box shows.
    value(q, i, j, k) = 1000q + 100i + 10j + k
    dir = joinpath(@__DIR__, "data", "quokka", "cells")
    for (corner, n) in (([1, 1, 1], (3, 4, 6)), ([2, 2, 2], (2, 2, 3)), ([1, 4, 5], (1, 1, 2)))
        w = @test_logs (:warn, r"does not say its gamma") read_at(dir; xlo=0, xhi=1, corner, box_size=n)
        at(q, I) = value(q, I[1] + corner[1] - 2, I[2] + corner[2] - 2, I[3] + corner[3] - 2)
        @test w.n == n && every(q -> every(I -> w.U[q+1, I] == at(q, I), CartesianIndices(n)), 0:4)
        @test every(I -> w.eint[I] == at(5, I), CartesianIndices(n))
    end

    # more boxes than are read at once
    v, whole = Honghu._vismf_header(dir), read_at(dir; xlo=0, xhi=1, inputs=nothing)
    for batch in (1, 3)
        U, e = fill(NaN, 5, 3, 4, 6), fill(NaN, 1, 3, 4, 6)
        Honghu._read_boxes!(U, e, v, (0, 0, 0), (2, 3, 5), [0, 1, 2, 3, 4], 5, batch)
        @test U == whole.U && every(q -> e[q] == whole.eint[q], 1:72)
    end

    # the forms a cuboid comes in, on 16 x 8 x 24 cells of 0.1 from 0: the first cell, and the counts
    N, dx = (16, 8, 24), (0.1, 0.1, 0.1)
    region(corner, center, box_size) = Honghu._quokka_region(N, (0.0, 0.0, 0.0), dx, corner, center, box_size)
    @test region(nothing, nothing, nothing) == ((1, 1, 1), N)
    @test region([9, 1, 17], nothing, nothing) == ((9, 1, 17), (8, 8, 8))
    @test region(nothing, nothing, 3) == ((1, 1, 1), (3, 3, 3))
    @test region((0.42, 0.12, 0.48), nothing, [0.7, 0.5, 1.3]) == ((5, 2, 6), (7, 5, 13))
    @test region(nothing, [8, 4, 12], [7, 5, 13]) == ((5, 2, 6), (7, 5, 13))
    @test region(nothing, [8, 4, 12], 4) == ((6, 2, 10), (4, 4, 4))
    @test region(nothing, (0.75, 0.35, 1.15), [7, 5, 13]) == ((5, 2, 6), (7, 5, 13))
    # a size in coordinates is the same number of cells wherever the cuboid is
    @test every(q -> region((0.01q, 0.0, 0.0), nothing, 0.64)[2] == (6, 6, 6), 0:10)
    for (corner, center, box_size) in (([1, 1, 1], [4, 4, 4], 2), (nothing, [4, 4, 4], nothing),
                                       ([10, 1, 1], nothing, [8, 1, 1]), ([0, 1, 1], nothing, nothing),
                                       ([17, 1, 1], nothing, nothing), ([1.6, 0.0, 0.0], nothing, nothing),
                                       (nothing, [1, 4, 12], 4), ((1, 1.0, 1), nothing, 2),
                                       ([1, 1], nothing, 2), (nothing, nothing, 0.04))
        @test_throws ArgumentError region(corner, center, box_size)
    end
end

@testset "Quokka: what is not read is refused or named" begin
    hydro = ["gasDensity", "x-GasMomentum", "y-GasMomentum", "z-GasMomentum", "gasEnergy", "gasInternalEnergy"]
    comps(names; ns=nothing) = Honghu._quokka_components(:plotfile, names, length(names), "plt", ns)
    for name in ("radEnergy-Group0", "x-RadFlux-Group0", "radEnergy", "x-RadFlux", "x-BField",
                 "dustDensity-Group0", "x-DustMomentum-Group0")
        @test_throws "not read" comps(push!(copy(hydro), name))
    end
    @test_throws "no field gasEnergy" comps(filter(!=("gasEnergy"), hydro))
    @test_throws "not nscalars" comps(hydro; ns=1)
    # a scalar with a name of its own cannot be told from a derived field, whose name may begin alike
    @test (@test_logs (:warn, r"not read: radial_velocity") comps(push!(copy(hydro), "radial_velocity")))[2] == 0
    @test (@test_logs (:warn, r"no internal energy.*can be wrong in cold") comps(hydro[1:5])) == (0:4, 0, nothing)

    chk(ncomp, ns=nothing; dir=QCHK) = Honghu._quokka_components(:checkpoint, String[], ncomp, dir, ns)
    @test chk(9)[2] == 3
    # four variables after the hydro ones may be a group of dust
    @test_throws "pass nscalars = 4" chk(10)
    @test chk(10, 4) == ([0, 1, 2, 3, 4, 6, 7, 8, 9], 4, 5)
    @test_throws "not 1 scalars" chk(6, 1)
    dir = mktempdir()
    write(joinpath(dir, "metadata.yaml"), "constants:\n  a_rad: 7.5e-15\n")
    @test_throws "radiation" chk(6; dir)
    write(joinpath(dir, "metadata.yaml"), "")
    touch(joinpath(mkdir(joinpath(dir, "Level_0")), "Face_x_H"))
    @test_throws "magnetic field" chk(6; dir)
    # finer levels and particles are left out with a warning
    amr = cp(QPLT, joinpath(dir, "plt"))
    lines = readlines(joinpath(amr, "Header"))
    lines[2+parse(Int, lines[2])+3] = "1"            # the finest level
    write(joinpath(amr, "Header"), join(lines, "\n"))
    mkdir(joinpath(amr, "Star_particles"))
    @test (@test_logs (:warn, r"2 levels") (:warn, r"Star_particles") read_quokka(amr)).step == 2
    @test_throws "isothermal" Honghu._quokka_gamma("chk", "eos:\n  gamma: 1\n  cs_isothermal: 1\n")
    @test (@test_logs (:warn, r"does not say its gamma") Honghu._quokka_gamma("chk", "")) === nothing
    @test_throws "no geometry" read_quokka(QCHK)
    @test_throws ArgumentError read_quokka(@__DIR__)
end

@testset "Quokka: the inputs file" begin
    dir = mktempdir()
    file = joinpath(dir, "inputs")
    table(text) = (write(file, text); Honghu._inputs_table(file))
    off(text) = Honghu._inputs_no_dual_energy(table(text))
    key = "hydro.use_dual_energy"
    # as in Quokka: 1 is on, the last value counts, a table's names have its prefix, and
    # several definitions may share a line
    @test every(off, ("$key = 0  # off", "[hydro]\nuse_dual_energy = 0", "$key = 1\n$key = 0", "$key = false",
                    "$key = 0.0", "$key = 2", "amr.v = 0 $key = 0",
                      "amr.derived_vars = []\n[hydro]\nuse_dual_energy = 0",
                      "problem.labels = [\"run #1\"]\n[hydro] # a table\nuse_dual_energy = 0"))
    @test every(!off, ("", "$key = 0\n$key = 1", "[other]\n$key = 0", "$key = true", "$key = 1 amr.v = 0",
                     "[hydro]\n[zoom-region]\nuse_dual_energy = 0", "# $key = 0"))
    box(text) = Honghu._inputs_geometry(table(text), file)
    want = ((0.0, 0.0, -1.0), (2.0, 1.0, 1.0))
    @test box("geometry.prob_lo = 0 0 -1\ngeometry.prob_hi = 2. 1. 1.") == want
    @test box("[geometry]\nprob_lo = [\n  0, 0,\n  -1]\nprob_hi = [2, 1, 1]\n[other]\nprob_hi = [3, 3, 3]") == want
    @test box("geometry.prob_lo = \\\n[0, 0, -1]\ngeometry.prob_hi = # upper corner\n[2, 1, 1]") == want
    # another table's names are its own, whatever its name looks like
    known = "[geometry]\nprob_lo = [0, 0, -1]\nprob_hi = [2, 1, 1]\n"
    @test box(known * "[zoom.\"a b\"]\nprob_lo = [5, 5, 5]") == want
    @test (@test_logs (:warn, r"not followed") box(known * "[a b]\nprob_lo = [5, 5, 5]")) == want
    # a comment in Latin-1
    write(file, "$key = 1  # ", 0xe9, " on by default\n")
    @test !Honghu._inputs_no_dual_energy(Honghu._inputs_table(file))
    @test_throws "no geometry.prob_lo: pass xlo" box("amr.v = 0")
    @test_throws "2*1 1 1 is not three numbers: pass xlo" box("geometry.prob_lo = 0 0 0\ngeometry.prob_hi = 2*1 1 1")
    for text in ("FILE = other.toml", "#if (AMREX_SPACEDIM == 3)", "#ifdef AMREX_USE_GPU", "#endif", "[a b]")
        @test_logs (:warn, r"lines that are not followed") table(text)
    end
    @test_logs table("# if the box is changed, change amr.n_cell too")
    # The internal energy of a run without dual energy is not used. A plotfile has its own box.
    write(file, "$key = 0")
    @test (@test_logs (:warn, r"switches hydro.use_dual_energy off") read_at(QPLT; inputs=file)).eint === nothing
    @test read_at(QPLT; inputs=file, eint=true).eint !== nothing
    @test read_quokka(QPLT; internal_energy=false).eint === nothing
end

@testset "Quokka: into a simulation and a checkpoint" begin
    s = read_quokka(QCHK; inputs=QINPUTS)
    make(; n=s.n, xhi=s.xhi, nscalars=1, gamma=s.gamma, rho=0.0) =
        Simulation(; n, xlo=s.xlo, xhi, nscalars, eos=IdealGas(; gamma), floors=Floors(; rho), dual_energy=DualEnergy())
    cells = CartesianIndices(s.n)
    a = make()
    ghosts = CartesianIndex(a.grid.lo .- 1)
    same(sim) = every(q -> every(I -> sim.U[q, I+ghosts] == s.U[q, I], cells), 1:6)
    K(sim, I) = sim.hw.dual.K[1, I+ghosts]
    old = run_id(a)
    load_quokka!(a, s)
    # Quokka's step and time, and a new run, whose snapshots start at 0
    @test same(a) && (a.t, a.dt, a.step) == (s.t, s.dt, 2)
    @test run_id(a) != old && isempty(a.run.history) && a.run.written == 0
    @test every(I -> iszero(K(a, I)), cells)       # the total energy can tell the internal one: it counts
    @test_logs (:warn, r"gamma = 1.4, the simulation 1.6") load_quokka!(make(gamma=1.6), s)
    # the forms that take a path and the keywords of `read_quokka`
    @test same(load_quokka!(make(), QCHK; inputs=QINPUTS))
    for other in (make(n=(4, 4, 4)), make(xhi=(2.0, 1.0, 1.0)), make(nscalars=0))
        @test_throws ArgumentError load_quokka!(other, s)
    end

    # Gas at Mach ~1e7, of which the total less the kinetic energy keeps about two digits: the
    # entropy is that of the internal energy. A density floor is above half of the cells.
    v = 1e7
    for I in cells
        rho = 1.0 + isodd(sum(Tuple(I)))
        s.U[1, I], s.U[2, I], s.U[5, I], s.eint[I] = rho, rho * v, rho * v^2 / 2 + 1, 1.0
    end
    load_quokka!(a, s)
    # round-off of `exp` and `log`
    @test most(I -> abs(K(a, I) * s.U[1, I]^1.4 / 0.4 - 1), cells) < 1e-13
    b = load_quokka!(make(rho=1.5), s)
    @test nrepaired(b) > 0 && every(I -> b.U[1, I+ghosts] >= 1.5, cells)
    dir = mktempdir()
    # a converted file is loaded the same, floors, ghost cells and entropy included
    file, _ = quokka_to_checkpoint(s, joinpath(dir, "c"))
    x = make(rho=1.5)
    load_checkpoint!(x, file)
    @test x.U == b.U && x.hw.dual.K == b.hw.dual.K && (x.t, x.dt, x.step) == (b.t, b.dt, b.step)
    @test nrepaired(x) == nrepaired(b) && length(x.run.history) == 1 && x.run.history[1].count == 0
    # saved again it is a file of Honghu's, restored as it is
    y = load_checkpoint!(make(rho=1.8), save_checkpoint(x, joinpath(dir, "d")))
    @test y.U == x.U && nrepaired(y) == 0
    # converting again keeps the first file, which is of another run; without the internal
    # energy the entropy is left to the total energy, whatever the simulation held before
    again, none = quokka_to_checkpoint(QCHK, joinpath(dir, "c"); inputs=QINPUTS, internal_energy=false)
    @test none.eint === nothing && none.n == s.n
    @test again == file && length(readdir(dir)) == 3
    load_checkpoint!(a, again)
    @test_logs (:warn, r"gamma = 1.4, the simulation 1.6") load_checkpoint!(make(gamma=1.6), again)
    @test every(I -> iszero(K(a, I)), cells)

    # In Float32 the squares of the momenta of thin gas in CGS units underflow. Below 1e-3 of the total
    # energy the internal energy counts, and above it does not.
    rho, u, eos = 1.0f-27, 1.0f6, IdealGas(gamma=1.4f0, cv=1.0f0)
    for (e, counts) in ((1.0f-18, false), (1.0f-19, true))
        U = reshape(Float32[rho, rho*u, 0, 0, rho*u^2/2+e], 5, 1, 1, 1)
        k = zeros(Float32, 2, 1, 1, 1)
        Honghu._set_entropy_cell!(1, 1, 1, k, U, fill(e, 1, 1, 1), eos, 0.4f0, (1, 1, 1))
        @test (k[1] > 0) == counts
        @test abs(U[5] / (rho * u^2 / 2 + e) - 1) <= 4eps(Float32)     # round-off: four rounded operations
        # round-off of `log(rho)`, about 62, times gamma - 1, in the exponent
        counts && @test abs(k[1] * Float64(rho)^1.4 / (0.4 * e) - 1) < 1e-5
    end
end

end # module
