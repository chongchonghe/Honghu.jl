# Reading Quokka checkpoints and plotfiles. The fixtures in data/quokka are real
# Quokka output (25.03, commit ee7e2ed): `hydroblast3d` is HydroBlast3D on 16 x 8 x 24
# cells in 6 boxes, written by 2 MPI ranks to 2 data files; `passive_scalar` is
# PassiveScalar on 16 x 8 x 8 cells with one scalar. Each holds the checkpoint and
# the plotfile of step 4 and the inputs file of the run. The states are compared
# exactly: the reader copies values and does no arithmetic on them.

const QK = joinpath(@__DIR__, "data", "quokka")
const BLAST = joinpath(QK, "hydroblast3d")
const PSCALAR = joinpath(QK, "passive_scalar")

@testset "Quokka: checkpoint and plotfile of one step agree" begin
    # The two take different paths: a checkpoint by Quokka's fixed component order,
    # a plotfile by field name. A swapped row fails here.
    for (dir, ns) in ((BLAST, 0), (PSCALAR, 1))
        c = read_quokka(joinpath(dir, "chk0000004"); inputs=joinpath(dir, "inputs.toml"))
        p = read_quokka(joinpath(dir, "plt0000004"))
        @test c.kind === :checkpoint && p.kind === :plotfile
        @test c.U == p.U
        @test size(c.U, 1) == Honghu.NHYDRO + ns && c.nscalars == p.nscalars == ns
        @test c.t == p.t && c.step == p.step == 4
        @test c.n == p.n == c.domain_n && c.xlo == p.xlo && c.xhi == p.xhi
        @test c.dt > 0 && p.dt == 0      # a plotfile does not store the time step
        @test all(>(0), c.U[1, :, :, :]) && all(>(0), c.U[5, :, :, :])
    end
    p = read_quokka(joinpath(BLAST, "plt0000004"))
    @test p.n == (16, 8, 24) && p.xlo == (0.0, 0.0, 0.0) && p.xhi == (1.2, 0.6, 1.8)
    # the blast has flow along all three axes, so a transposed momentum would show
    @test all(r -> any(!iszero, p.U[r, :, :, :]), 2:4)
    @test any(!iszero, read_quokka(joinpath(PSCALAR, "plt0000004")).U[6, :, :, :])
end

@testset "Quokka: a cuboid is the slice of the whole" begin
    plt = joinpath(BLAST, "plt0000004")
    W = read_quokka(plt)
    dx = (W.domain_xhi .- W.domain_xlo) ./ W.domain_n
    # it crosses the box boundaries at x = 8 and z = 8, 16 (cells 9, 17 from 1)
    s = read_quokka(plt; corner=[5, 2, 6], box_size=[7, 5, 13])
    @test s.U == W.U[:, 5:11, 2:6, 6:18]
    @test s.cell_lo == (5, 2, 6) && s.n == (7, 5, 13)
    # round-off: the faces are xlo + (cell - 1) dx, here with xlo = 0
    @test all(isapprox.(s.xlo, (4, 1, 5) .* dx; rtol=1e-14)) &&
          all(isapprox.(s.xhi, (11, 6, 18) .* dx; rtol=1e-14))
    # the same cuboid in coordinates, a quarter cell off, rounds to the same faces
    @test read_quokka(plt; corner=collect(s.xlo .+ dx ./ 4),
                      box_size=collect(s.xhi .- s.xlo .- dx ./ 4)).U == s.U
    # a size in coordinates is the same number of cells wherever the cuboid is
    @test all(read_quokka(plt; corner=(f, 0.0, 0.0), box_size=6.4dx[1]).n == (6, 6, 6) for f in (0:0.1:1) .* dx[1])
    @test all(read_quokka(plt; center=((8 + f) * dx[1], 4dx[2], 8dx[3]), box_size=6.4dx[1]).n == (6, 6, 6) for f in 0:0.1:1)
    # center, in cells (odd and even sizes) and in coordinates
    @test read_quokka(plt; center=[8, 4, 12], box_size=[7, 5, 13]).cell_lo == (5, 2, 6)
    @test read_quokka(plt; center=[8, 4, 12], box_size=4).cell_lo == (6, 2, 10)
    @test read_quokka(plt; center=collect((s.xlo .+ s.xhi) ./ 2), box_size=[7, 5, 13]).U == s.U
    # a scalar box_size means all three; box_size alone starts at the domain's corner
    @test read_quokka(plt; box_size=3).U == W.U[:, 1:3, 1:3, 1:3]
    # corner alone reads to the far end, and keeps the domain's faces there
    e = read_quokka(plt; corner=[9, 1, 17])
    @test e.U == W.U[:, 9:16, :, 17:24] && e.xhi == W.domain_xhi
    # a checkpoint's cuboid is the plotfile's
    @test read_quokka(joinpath(BLAST, "chk0000004"); inputs=joinpath(BLAST, "inputs.toml"),
                      corner=[5, 2, 6], box_size=[7, 5, 13]).U == s.U
end

@testset "Quokka: what is refused" begin
    plt = joinpath(BLAST, "plt0000004")
    chk = joinpath(BLAST, "chk0000004")
    @test_throws ArgumentError read_quokka(plt; corner=[1, 1, 1], center=[4, 4, 4], box_size=2)
    @test_throws ArgumentError read_quokka(plt; center=[4, 4, 4])
    @test_throws ArgumentError read_quokka(plt; corner=[10, 1, 1], box_size=[8, 1, 1])
    @test_throws ArgumentError read_quokka(plt; corner=[0, 1, 1])
    @test_throws "leaves the domain" read_quokka(plt; corner=[17, 1, 1])
    @test_throws "leaves the domain" read_quokka(plt; corner=[1.2, 0.0, 0.0])    # the upper face
    @test_throws ArgumentError read_quokka(plt; center=[1, 4, 12], box_size=4)   # no wrapping
    @test_throws ArgumentError read_quokka(plt; corner=(1, 1.0, 1), box_size=2)
    @test_throws ArgumentError read_quokka(plt; corner=[1, 1], box_size=2)
    @test_throws ArgumentError read_quokka(chk)                      # no geometry
    @test_throws ArgumentError read_quokka(chk; nscalars=1, inputs=joinpath(BLAST, "inputs.toml"))
    @test_throws ArgumentError read_quokka(@__DIR__)
end

@testset "Quokka: physics that is not read is refused" begin
    # Copies of the fixtures, edited as Quokka writes such runs (`defineComponentNames` and the
    # metadata in its QuokkaSimulation.hpp).
    inputs = joinpath(BLAST, "inputs.toml")
    edited(f, name) = mktempdir() do dir
        d = cp(joinpath(BLAST, name), joinpath(dir, name))
        f(d)
        read_quokka(d; (startswith(name, "chk") ? (; inputs) : (;))...)
    end
    sub(d, file, p) = (q = joinpath(d, file); s = read(q, String); @assert occursin(p[1], s); write(q, replace(s, p)))
    for name in ("radEnergy-Group0", "x-RadFlux-Group0", "radEnergy", "x-RadFlux", "x-BField", "dustDensity-Group0", "x-DustMomentum-Group0")
        @test_throws "not read" edited(d -> sub(d, "Header", "gasInternalEnergy" => name), "plt0000004")
    end
    @test_throws "no field gasEnergy" edited(d -> sub(d, "Header", "gasEnergy" => "E"), "plt0000004")
    # derived fields whose names begin alike are not those
    s = @test_logs (:warn, r"not read: radial_velocity") edited(d -> sub(d, "Header", "gasInternalEnergy" => "radial_velocity"), "plt0000004")
    @test s.U == read_quokka(joinpath(BLAST, "plt0000004")).U
    # a scalar that the problem has named cannot be told from a derived field
    s = @test_logs (:warn, r"not read: metals") edited(d -> sub(d, "Header", "gasInternalEnergy" => "metals"), "plt0000004")
    @test s.nscalars == 0
    @test_throws "magnetic field" edited(d -> touch(joinpath(d, "Level_0", "Face_x_H")), "chk0000004")
    @test_throws "radiation" edited(d -> sub(d, "metadata.yaml", "constants:" => "constants:\n  a_rad: 7.5e-15"), "chk0000004")
    # four variables after the hydro ones may be a group of dust
    h = (; kind=:checkpoint, names=nothing)
    chk = joinpath(BLAST, "chk0000004")
    @test_throws "pass nscalars = 4" Honghu._quokka_components(h, 10, chk, nothing)
    @test Honghu._quokka_components(h, 10, chk, 4) == ([0, 1, 2, 3, 4, 6, 7, 8, 9], 4)
    @test Honghu._quokka_components(h, 9, chk, nothing)[2] == 3
end

@testset "Quokka: finer levels and particles are left out with a warning" begin
    plt = joinpath(BLAST, "plt0000004")
    mktempdir() do dir
        amr = cp(plt, joinpath(dir, "plt"))
        lines = readlines(joinpath(amr, "Header"))
        lines[2 + parse(Int, lines[2]) + 3] = "1"            # the finest level
        write(joinpath(amr, "Header"), join(lines, "\n"))
        mkdir(joinpath(amr, "Star_particles"))
        s = @test_logs (:warn, r"2 levels") (:warn, r"Star_particles") read_quokka(amr)
        @test s.U == read_quokka(plt).U && s.step == 4
    end
end

@testset "Quokka: the floors of the simulation are applied, and it is a new run" begin
    s = read_quokka(joinpath(BLAST, "plt0000004"))
    make(; kw...) = Simulation(; n=s.n, xlo=s.xlo, xhi=s.xhi, kw...)
    rho = sum(extrema(s.U[1, :, :, :])) / 2                  # above some cells, below others
    sim = make(floors=Floors(rho=rho))
    old = run_id(sim)
    load_quokka!(sim, s)
    @test minimum(field(sim, :density)[1]) >= rho && nrepaired(sim) > 0
    @test run_id(sim) != old
    # a converted file is loaded the same, floors and ghost cells included
    mktempdir() do dir
        b = make(floors=Floors(rho=rho), boundaries=Boundaries(Periodic()))
        load_checkpoint!(b, quokka_to_checkpoint(joinpath(BLAST, "plt0000004"), joinpath(dir, "c"))[1])
        @test b.U == load_quokka!(make(floors=Floors(rho=rho), boundaries=Boundaries(Periodic())), s).U
        @test nrepaired(b) > 0
        # saved again it is a file of Honghu's, which is restored as it is
        c = load_checkpoint!(make(floors=Floors(rho=2rho), boundaries=Boundaries(Periodic())),
                             save_checkpoint(b, joinpath(dir, "d")))
        @test c.U == b.U && nrepaired(c) == 0
    end
    # driving that has begun is at another time's pattern
    turb = make(boundaries=Boundaries(Periodic()), turbulence=TurbulentDriving(velocity_dispersion=1.0))
    load_quokka!(turb, s)
    step!(turb)
    @test turb.turbulence.step >= 0 && all(isfinite, turb.U)
    @test_throws "already begun" load_quokka!(turb, s)
    # a snapshot has no entropy: a simulation with `DualEnergy` takes that of the energy loaded,
    # whatever it held before. Round-off: an entropy that agrees with the energy to that is kept.
    dual() = make(boundaries=Boundaries(Periodic()), dual_energy=DualEnergy())
    fresh, used = load_quokka!(dual(), s), load_quokka!(dual(), s)
    foreach(_ -> step!(used), 1:3)
    load_quokka!(used, s)
    @test used.U[:, used.grid.lo[1]:used.grid.hi[1], used.grid.lo[2]:used.grid.hi[2], used.grid.lo[3]:used.grid.hi[3]] == s.U
    foreach(x -> (step!(x); step!(x)), (fresh, used))
    @test primitives(used) ≈ primitives(fresh) rtol = 1e-12
    mktempdir() do dir
        file, _ = quokka_to_checkpoint(joinpath(BLAST, "plt0000004"), joinpath(dir, "c"))
        @test_throws "holds no entropy" load_checkpoint!(dual(), file)
    end
    # Float32 rounds the box and the state, and the box still matches
    f32 = load_quokka!(make(T=Float32), joinpath(BLAST, "plt0000004"))
    @test field(f32, :density)[1] == Float32.(s.U[1, :, :, :])
end

@testset "Quokka: restart from a converted checkpoint" begin
    chk = joinpath(PSCALAR, "chk0000004")
    inputs = joinpath(PSCALAR, "inputs.toml")
    mktempdir() do dir
        file, s = quokka_to_checkpoint(chk, joinpath(dir, "restart"); inputs,
                                       corner=[3, 2, 1], box_size=[10, 6, 8])
        @test endswith(file, ".honghu")
        sim = Simulation(; n=s.n, xlo=s.xlo, xhi=s.xhi, nscalars=s.nscalars)
        load_checkpoint!(sim, file)
        g = sim.grid
        @test sim.U[:, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]] == s.U
        @test sim.t == s.t && sim.dt == s.dt && sim.step == s.step == 4
        # loading the snapshot directly gives the same state, ghost cells included
        sim2 = Simulation(; n=s.n, xlo=s.xlo, xhi=s.xhi, nscalars=s.nscalars)
        load_quokka!(sim2, chk; inputs, corner=[3, 2, 1], box_size=[10, 6, 8])
        @test sim2.U == sim.U && sim2.t == sim.t && sim2.step == sim.step
        # and the run goes on from Quokka's time and step
        step!(sim2)
        @test sim2.step == 5 && sim2.t > s.t && all(isfinite, sim2.U)
        # neither has a Honghu run before it: snapshots start at 0, whatever Quokka's step
        for x in (sim, sim2)
            out = mktempdir(dir)
            run!(x; tmax=x.t + x.dt, outdir=out, verbose=false)
            @test sort(readdir(out)) == ["data_00000.vti", "data_00001.vti"]
        end
        # converting again keeps the first file, which is of another run
        again, _ = quokka_to_checkpoint(chk, joinpath(dir, "restart"); inputs)
        @test again == file && count(startswith("restart"), readdir(dir)) == 2
        # a simulation of another extent, or without the scalar, is refused
        @test_throws ArgumentError load_quokka!(Simulation(; n=s.n, nscalars=1), s)
        @test_throws ArgumentError load_quokka!(Simulation(; n=s.n, xlo=s.xlo, xhi=s.xhi), s)
        @test_throws ArgumentError load_quokka!(Simulation(; n=(4, 4, 4), nscalars=1), s)
    end
end
