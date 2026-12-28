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
    s = @test_logs (:warn, r"not read: radial_velocity") (:warn, r"no internal energy.*can be wrong in cold") edited(d -> sub(d, "Header", "gasInternalEnergy" => "radial_velocity"), "plt0000004")
    @test s.U == read_quokka(joinpath(BLAST, "plt0000004")).U && s.eint === nothing
    # a scalar that the problem has named cannot be told from a derived field
    s = @test_logs (:warn, r"not read: metals") (:warn, r"no internal energy") edited(d -> sub(d, "Header", "gasInternalEnergy" => "metals"), "plt0000004")
    @test s.nscalars == 0
    @test_throws "magnetic field" edited(d -> touch(joinpath(d, "Level_0", "Face_x_H")), "chk0000004")
    @test_throws "radiation" edited(d -> sub(d, "metadata.yaml", "constants:" => "constants:\n  a_rad: 7.5e-15"), "chk0000004")
    # four variables after the hydro ones may be a group of dust
    h = (; kind=:checkpoint, names=nothing)
    chk = joinpath(BLAST, "chk0000004")
    @test_throws "pass nscalars = 4" Honghu._quokka_components(h, 10, chk, nothing)
    @test Honghu._quokka_components(h, 10, chk, 4) == ([0, 1, 2, 3, 4, 6, 7, 8, 9], 4, 5)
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
    # Float32 rounds the box and the state, and the box still matches
    f32 = load_quokka!(make(T=Float32), joinpath(BLAST, "plt0000004"))
    @test field(f32, :density)[1] == Float32.(s.U[1, :, :, :])
end

@testset "Quokka: the entropy of DualEnergy comes from the internal energy" begin
    s = read_quokka(joinpath(PSCALAR, "plt0000004"))
    c = read_quokka(joinpath(PSCALAR, "chk0000004"); inputs=joinpath(PSCALAR, "inputs.toml"))
    @test s.eint == c.eint && size(s.eint) == s.n
    # the fixture's gas is subsonic: Quokka's two energies agree to round-off of the total
    ekin(U) = (U[2, :, :, :] .^ 2 .+ U[3, :, :, :] .^ 2 .+ U[4, :, :, :] .^ 2) ./ (2 .* U[1, :, :, :])
    @test maximum(abs.(s.U[5, :, :, :] .- ekin(s.U) .- s.eint) ./ s.U[5, :, :, :]) < 1e-14

    # Gas at Mach ~1e7: the total less the kinetic energy has about two digits left
    gamma, v, e0 = 5 / 3, 1e7, 1.0
    s.U[1, :, :, :] .= [1 + 0.5 * isodd(i + j + k) for i in 1:s.n[1], j in 1:s.n[2], k in 1:s.n[3]]
    s.U[2, :, :, :] .= v .* s.U[1, :, :, :]
    s.U[3:4, :, :, :] .= 0
    s.U[5, :, :, :] .= s.U[1, :, :, :] .* v^2 ./ 2 .+ e0
    s.eint .= e0
    make(; T=Float64, kw...) = Simulation(; n=s.n, xlo=s.xlo, xhi=s.xhi, nscalars=s.nscalars, T,
                                          eos=IdealGas(gamma=T(gamma), cv=one(T)), boundaries=Boundaries(Periodic()), kw...)
    inner(A, g) = A[:, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]]
    K(sim) = inner(sim.hw.dual.K, sim.grid)[1, :, :, :]
    want = (gamma - 1) .* e0 ./ s.U[1, :, :, :] .^ gamma
    a = load_quokka!(make(dual_energy=DualEnergy()), s)
    # round-off of `exp` and `log`
    @test K(a) ≈ want rtol = 1e-13
    mktempdir() do dir
        file, _ = quokka_to_checkpoint(s, joinpath(dir, "c"))
        b = load_checkpoint!(make(dual_energy=DualEnergy()), file)
        @test b.U == a.U && b.hw.dual.K == a.hw.dual.K && b.t == a.t && b.step == a.step
        # the same file for a simulation without the formalism
        @test inner(load_checkpoint!(make(), file).U, a.grid) == s.U
        # without the internal energy the entropy is left to the total energy
        none = Honghu.QuokkaSnapshot{Float64}(s.U, nothing, (getfield(s, q) for q in 3:fieldcount(typeof(s)))...)
        file, _ = quokka_to_checkpoint(none, joinpath(dir, "d"))
        @test all(iszero, K(load_checkpoint!(make(dual_energy=DualEnergy()), file)))
        # whatever the simulation held before
        used = load_quokka!(make(dual_energy=DualEnergy()), s)
        @test all(iszero, K(load_quokka!(used, none)))
    end
    # A step keeps it: uniform velocity and pressure stay uniform, where the energy alone would
    # give a pressure that is wrong by percents.
    s.U[1, :, :, :] .= 1; s.U[2, :, :, :] .= v; s.U[5, :, :, :] .= v^2 / 2 + e0
    a = load_quokka!(make(dual_energy=DualEnergy()), s)
    foreach(_ -> step!(a), 1:3)
    @test maximum(abs.(K(a) .- (gamma - 1) * e0)) < 1e-14       # round-off: 2e-16 measured
    # In Float32 the squares of the momenta of thin gas in CGS units underflow
    thin = make(T=Float32, dual_energy=DualEnergy(), floors=Floors(rho=1e-35, pressure=1e-35))
    rho, u, e = 1.0f-27, 1.0f6, 1.0f-18                         # e is 2e-3 of the kinetic energy
    s32 = read_quokka(joinpath(PSCALAR, "plt0000004"); T=Float32)
    for f in (1.0f0, 0.1f0)                                     # above and below the threshold
        s32.U[1, :, :, :] .= rho; s32.U[2, :, :, :] .= rho * u; s32.U[3:end, :, :, :] .= 0
        s32.U[5, :, :, :] .= rho * u^2 / 2 + f * e
        s32.eint .= f * e
        load_quokka!(thin, s32)
        @test inner(thin.U, thin.grid)[5, :, :, :] ≈ s32.U[5, :, :, :] rtol = 4eps(Float32)
        f == 1 && @test all(iszero, K(thin))
        # round-off of `exp` of a logarithm of about -40
        f == 1 || @test K(thin) ≈ fill(Float32((gamma - 1) * Float64(f * e) / Float64(rho)^gamma), s.n) rtol = 1e-4
        k = K(thin)
        step!(thin)
        f == 1 || @test K(thin) ≈ k rtol = 1e-5                  # kept, not reset from the energy
    end
    # where the total energy can tell, it counts: this one's internal energy is out of step
    s.U[2, :, :, :] .= 1
    s.U[5, :, :, :] .= 3
    s.eint .= 100
    a = load_quokka!(make(dual_energy=DualEnergy()), s)
    @test inner(a.U, a.grid) == s.U && all(iszero, K(a))
    # a run without dual energy never matched its internal energy to the total
    mktempdir() do dir
        chk, plt = joinpath.(PSCALAR, ("chk0000004", "plt0000004"))
        base = read(joinpath(PSCALAR, "inputs.toml"), String)
        inputs = joinpath(dir, "inputs.toml")
        off(text) = (write(inputs, text); inputs)
        warned = (:warn, r"switches hydro.use_dual_energy off")
        for text in ("hydro.use_dual_energy = 0  # off", "[hydro]\nuse_dual_energy = 0",
                     "hydro.use_dual_energy = 1\nhydro.use_dual_energy = 0",
                     "hydro.use_dual_energy = false", "hydro.use_dual_energy = 0.0", "hydro.use_dual_energy = 2")
            x = @test_logs warned read_quokka(chk; inputs=off(base * "\n" * text * "\n"))
            @test x.eint === nothing && x.U == c.U
        end
        # a plotfile has its own geometry, and takes only the switch from the inputs
        x = @test_logs warned read_quokka(plt; inputs=off("hydro.use_dual_energy = 0"))
        @test x.eint === nothing && x.xlo == c.xlo
        @test read_quokka(plt; inputs, internal_energy=true).eint == c.eint
        # as in Quokka the last value counts, and another table's name is another name
        for text in ("hydro.use_dual_energy = 0\nhydro.use_dual_energy = 1", "[other]\nhydro.use_dual_energy = 0",
                     "hydro.use_dual_energy = true", "[hydro]\n[zoom-region]\nuse_dual_energy = 0")
            @test (@test_logs read_quokka(plt; inputs=off(text))).eint == c.eint
        end
        @test (@test_logs read_quokka(plt; internal_energy=false)).eint === nothing
        for text in ("FILE = other.toml", "#if (AMREX_SPACEDIM == 3)", "#endif", "[a b]")
            @test_logs (:warn, r"lines that are not followed") read_quokka(plt; inputs=off(text))
        end
        # the geometry may be in a table too
        write(inputs, "[geometry]\nprob_lo = [0, 0, 0]\nprob_hi = [2, 1, 1]\n")
        @test read_quokka(chk; inputs).xhi == (2.0, 1.0, 1.0)
        @test_throws "no geometry.prob_lo" read_quokka(chk; inputs=off("amr.v = 0"))
    end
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
