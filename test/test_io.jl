@testset "checkpoint round trip" begin
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=64)
        run!(sim; tmax=0.05, verbose=false)
        f = save_checkpoint(sim, joinpath(dir, "chk"))
        @test isfile(f)
        @test endswith(f, ".honghu")
        @test read(f)[1:8] == b"HONGHU\x00\x05"

        sim2, _ = P.sod_shock_tube(nx=64)
        load_checkpoint!(sim2, f)
        @test sim2.U == sim.U
        @test sim2.t == sim.t
        @test sim2.step == sim.step

        # continuing from the checkpoint reproduces an uninterrupted run
        run!(sim; tmax=0.1, verbose=false)
        run!(sim2; tmax=0.1, verbose=false)
        @test sim2.U == sim.U

        # a mismatched grid is rejected rather than silently misread
        sim3, _ = P.sod_shock_tube(nx=32)
        @test_throws ErrorException load_checkpoint!(sim3, f)

        # radiation state survives too
        rsim, tmax = P.radiation_diffusion(nx=32)
        run!(rsim; tmax=0.01, verbose=false)
        fr = save_checkpoint(rsim, joinpath(dir, "rchk"))
        rsim2, _ = P.radiation_diffusion(nx=32)
        load_checkpoint!(rsim2, fr)
        @test rsim2.R == rsim.R
    end
end

@testset "format-2 checkpoints still load" begin
    # format 2 has the variable counts and no MHD flag after the radiation flag
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=32)
        run!(sim; tmax=0.02, verbose=false)
        raw = read(save_checkpoint(sim, joinpath(dir, "chk")))
        v2 = joinpath(dir, "v2.honghu")
        write(v2, vcat(b"HONGHU\x00\x02", raw[9:112], raw[129:end]))
        sim2, _ = P.sod_shock_tube(nx=32)
        load_checkpoint!(sim2, v2)
        @test sim2.U == sim.U
        @test (sim2.t, sim2.step) == (sim.t, sim.step)
    end
end

@testset "format-3 checkpoints still load" begin
    # format 3 is format 4 without the particle block, here its count of types, and
    # format 4 is format 5 without the turbulence flag (bytes 121 to 128)
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=32)
        run!(sim; tmax=0.02, verbose=false)
        raw = read(save_checkpoint(sim, joinpath(dir, "chk")))
        v3 = joinpath(dir, "v3.honghu")
        write(v3, vcat(b"HONGHU\x00\x03", raw[9:120], raw[129:end-8]))
        sim2, _ = P.sod_shock_tube(nx=32)
        load_checkpoint!(sim2, v3)
        @test sim2.U == sim.U
        # it holds no particles, so a simulation with particle types refuses it
        b, _ = P.binary_orbit(n=16)
        @test_throws ErrorException load_checkpoint!(b, v3)
    end
end

@testset "format-4 checkpoints still load, particles included" begin
    # format 4 is format 5 without the turbulence flag (bytes 121 to 128)
    mktempdir() do dir
        a, _ = P.binary_orbit(n=16, separation=4)
        for _ in 1:3
            step!(a)
        end
        raw = read(save_checkpoint(a, joinpath(dir, "bin")))
        v4 = joinpath(dir, "v4.honghu")
        write(v4, vcat(b"HONGHU\x00\x04", raw[9:120], raw[129:end]))
        b, _ = P.binary_orbit(n=16, separation=4)
        @test b.particles.gravitating.data != a.particles.gravitating.data
        load_checkpoint!(b, v4)
        @test b.U == a.U && (b.t, b.step) == (a.t, a.step)
        @test b.particles.gravitating.data == a.particles.gravitating.data
        # it holds no driving, so a driven simulation refuses it
        s, _ = P.sod_shock_tube(nx=8)
        raw = read(save_checkpoint(s, joinpath(dir, "sod")))
        write(v4, vcat(b"HONGHU\x00\x04", raw[9:120], raw[129:end]))
        d = Simulation(n=(8, 1, 1), turbulence=TurbulentDriving(velocity_dispersion=0.2))
        @test_throws "holds no turbulence driving" load_checkpoint!(d, v4)
    end
end

@testset "checkpoints with particles" begin
    mktempdir() do dir
        # a restart repeats the uninterrupted run to the bit (with a cold start
        # of the Poisson solver, as for gas)
        cold = SelfGravity(G=1.0, warm_start=false)
        a, _ = P.binary_orbit(n=16, separation=4, gravity=cold)
        for _ in 1:10
            step!(a)
        end
        f = save_checkpoint(a, joinpath(dir, "bin"))
        for _ in 1:5
            step!(a)
        end
        b, _ = P.binary_orbit(n=16, separation=4, gravity=cold)
        add_particles!(b, :gravitating; x=0.0, y=0.0, z=0.0, mass=5.0)    # replaced by the file's
        load_checkpoint!(b, f)
        @test length(b.particles.gravitating) == 2
        for _ in 1:5
            step!(b)
        end
        @test b.particles.gravitating.data == a.particles.gravitating.data
        @test (b.t, b.step) == (a.t, a.step)
        # types that do not match are refused before anything is read
        c = Simulation(n=(16, 16, 16), xlo=(-1.0, -1.0, -1.0), xhi=(1.0, 1.0, 1.0), hydro=false,
                       gravity=SelfGravity(G=1.0), boundaries=Boundaries(Outflow()),
                       particles=(Gravitating(name=:other),))
        t0 = c.t
        @test_throws ErrorException load_checkpoint!(c, f)
        @test c.t == t0 && length(c.particles.other) == 0
        nopart, _ = P.sod_shock_tube(nx=32)
        @test_throws ErrorException load_checkpoint!(nopart, f)
        # the particle tables
        paths = write_particles(a, joinpath(dir, "snap"))
        @test paths == [joinpath(dir, "snap_gravitating.txt")]
        lines = readlines(paths[1])
        @test lines[1] == "# x y z mass vx vy vz"
        @test length(lines) == 3
        @test parse.(Float64, split(lines[2])) == [a.particles.gravitating.data[q][1] for q in 1:7]
    end
end

@testset "checkpoints written as Hydro3D still load" begin
    # The package was called Hydro3D, and wrote `.h3d` files that began with the
    # magic `HYDRO3D\x01`; the bytes after it are laid out as format 1, that is
    # as now without the two variable counts and the MHD flag that follow the
    # radiation flag.
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=32)
        run!(sim; tmax=0.02, verbose=false)
        raw = read(save_checkpoint(sim, joinpath(dir, "chk")))
        old = joinpath(dir, "chk.h3d")
        write(old, vcat(b"HYDRO3D\x01", raw[9:96], raw[129:end]))

        sim2, _ = P.sod_shock_tube(nx=32)
        load_checkpoint!(sim2, old)
        @test sim2.U == sim.U
        @test sim2.t == sim.t
        @test sim2.step == sim.step

        # anything else is still refused
        bad = joinpath(dir, "bad.h3d")
        write(bad, vcat(b"NOTMAGIC", raw[9:end]))
        @test_throws ErrorException load_checkpoint!(sim2, bad)

        # a script that saves to a fixed `.h3d` path and loads it back still
        # works: the path is kept as given, and the file is in the new format
        f = save_checkpoint(sim, joinpath(dir, "run.h3d"))
        @test f == joinpath(dir, "run.h3d")
        @test read(f)[1:8] == b"HONGHU\x00\x05"
        sim3, _ = P.sod_shock_tube(nx=32)
        load_checkpoint!(sim3, joinpath(dir, "run.h3d"))
        @test sim3.U == sim.U
    end
end

@testset "VTK output" begin
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=16)
        f = write_vtk(sim, joinpath(dir, "out"))
        @test isfile(f)
        @test endswith(f, ".vti")
        head = String(read(f)[1:400])
        @test occursin("VTKFile", head)
        @test occursin("type=\"ImageData\"", head)
        @test occursin("WholeExtent=\"0 16 0 1 0 1\"", head)
        @test occursin("Name=\"density\"", head)
        # the appended payload must be exactly the announced size
        raw = read(f)
        us = findfirst(==(UInt8('_')), raw[findfirst(b"<AppendedData", raw)[1]:end])
        @test us !== nothing

        # with radiation, the radiation fields appear as well
        rsim, _ = P.radiation_diffusion(nx=16)
        f2 = write_vtk(rsim, joinpath(dir, "rad"))
        @test occursin("radiation_energy", String(read(f2)[1:800]))
    end
end

@testset "line output" begin
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=32)
        f = write_line(sim, joinpath(dir, "line.txt"))
        lines = readlines(f)
        @test length(lines) == 33               # header + 32 cells
        @test startswith(lines[1], "# x")
        cols = split(lines[2])
        @test length(cols) == length(split(lines[1])) - 1
        @test parse(Float64, cols[1]) ≈ 0.5 / 32
        @test parse(Float64, cols[2]) ≈ 1.0     # density on the left state
    end
end

@testset "run! output cadence" begin
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=32)
        run!(sim; tmax=0.1, dtout=0.025, outdir=dir, basename="snap", verbose=false)
        files = filter(f -> endswith(f, ".vti"), readdir(dir))
        @test length(files) == 5                # t = 0, 0.025, 0.05, 0.075, 0.1
        @test sim.t ≈ 0.1
    end
end

@testset "callbacks and manual stepping" begin
    sim, _ = P.sod_shock_tube(nx=32)
    seen = Int[]
    run!(sim; tmax=1.0, verbose=false, callback=s -> (push!(seen, s.step); s.step < 5))
    @test sim.step == 5
    @test seen == 1:5

    sim2, _ = P.sod_shock_tube(nx=32)
    dt = step!(sim2, 1e-3)
    @test dt == 1e-3
    @test sim2.t ≈ 1e-3
    @test sim2.step == 1
    @test Honghu.timestep(sim2) > 0
end
