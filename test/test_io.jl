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

# A reader of the `.vti` files `write_vtk` writes, independent of the writer: it takes the
# offsets, types and component counts from the XML header, and the size of each block from
# its own UInt64 prefix. Returns the cell arrays by name, laid out (component, x, y, z) as
# VTK defines them, the field data, and the whole extent.
function read_vti(fn)
    raw = read(fn)
    mark = findfirst(b"<AppendedData encoding=\"raw\">", raw)
    base = findnext(==(UInt8('_')), raw, last(mark)) + 1    # the payload starts after `_`
    head = String(raw[1:base-1])
    ext = parse.(Int, split(match(r"WholeExtent=\"([^\"]*)\"", head)[1]))
    n = (ext[2], ext[4], ext[6])
    types = Dict("Float64" => Float64, "Float32" => Float32)
    cells = Dict{String,Array}()
    stop = base                                             # one past the last block read
    for m in eachmatch(r"<DataArray type=\"(\w+)\" Name=\"(\w+)\" NumberOfComponents=\"(\d+)\" format=\"appended\" offset=\"(\d+)\"/>", head)
        T, nc, off = types[m[1]], parse(Int, m[3]), parse(Int, m[4])
        nbytes = Int(reinterpret(UInt64, raw[base+off:base+off+7])[1])
        @test nbytes == nc * prod(n) * sizeof(T)            # the block holds what the header says
        cells[m[2]] = reshape(collect(reinterpret(T, raw[base+off+8:base+off+7+nbytes])), nc, n...)
        stop = max(stop, base + off + 8 + nbytes)
    end
    fielddata = Dict(m[1] => parse(Float64, m[2]) for m in
                     eachmatch(r"Name=\"(\w+)\" NumberOfTuples=\"1\" format=\"ascii\">([^<]*)<", head))
    # the last block ends where the closing tags begin: no bytes unaccounted for
    @test String(raw[stop:end]) == "\n  </AppendedData>\n</VTKFile>\n"
    return cells, fielddata, n
end

@testset "VTK output" begin
    mktempdir() do dir
        # a 3D MHD run on a grid of three different sizes, partway through, so that the
        # layout, the vector fields and the time are all tested
        sim, _ = P.linear_wave(n=4, nx=6, ny=5, mhd=true, amplitude=0.1)
        for _ in 1:3
            step!(sim)
        end
        f = write_vtk(sim, joinpath(dir, "out"))
        @test endswith(f, ".vti")
        @test occursin("type=\"ImageData\"", String(read(f)[1:200]))
        cells, fd, n = read_vti(f)
        @test n == (6, 5, 4)
        # the time and step, for ParaView (TimeValue) and VisIt (TIME, CYCLE), exactly
        @test fd["TimeValue"] == sim.t && fd["TIME"] == sim.t
        @test fd["CYCLE"] == sim.step == 3
        # every field of `output_fields`, to the bit, and no other
        fields = Honghu.output_fields(sim)
        @test Set(keys(cells)) == Set(first.(fields))
        for (name, nc, data) in fields
            @test cells[name] == data
        end
        # the layout is VTK's, x fastest: checked against `field`, which knows nothing of VTK
        @test cells["density"][1, :, :, :] == field(sim, :density)[1]
        @test cells["velocity"][2, :, :, :] == field(sim, :vy)[1]
        @test cells["magnetic_field"][3, :, :, :] == field(sim, :bz)[1]

        # single precision: the same fields rounded once, half the bytes, the time still exact
        f32 = write_vtk(sim, joinpath(dir, "out32"); precision=Float32)
        c32, fd32, _ = read_vti(f32)
        for (name, _, data) in fields
            @test eltype(c32[name]) == Float32
            @test c32[name] == Float32.(data)
        end
        @test fd32["TimeValue"] == sim.t
        @test filesize(f32) < 0.6 * filesize(f)

        # a Float32 simulation is written in Float32 by default, and exactly as Float64 on request
        ssim = Simulation(n=(6, 5, 1), T=Float32, eos=IdealGas(gamma=5.0f0 / 3, cv=1.0f0))
        set_initial_conditions!((x, y, z) -> (rho=1.0f0 + 0.3f0 * x, p=0.1f0 + 0.2f0 * y, vx=0.2f0 * x), ssim)
        sdef, _, _ = read_vti(write_vtk(ssim, joinpath(dir, "single")))
        s64, _, _ = read_vti(write_vtk(ssim, joinpath(dir, "single64"); precision=Float64))
        for (name, _, data) in Honghu.output_fields(ssim)
            @test eltype(sdef[name]) == Float32 && sdef[name] == data
            @test eltype(s64[name]) == Float64 && s64[name] == data
        end

        # with radiation, the radiation fields appear as well
        rsim, _ = P.radiation_diffusion(nx=16)
        rcells, _, _ = read_vti(write_vtk(rsim, joinpath(dir, "rad")))
        @test rcells["radiation_energy"][1, :, 1, 1] == field(rsim, :Erad)[1][:, 1, 1]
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
        run!(sim; tmax=0.1, dtout=0.025, outdir=dir, basename="snap", verbose=false,
             output_precision=Float32)
        files = filter(f -> endswith(f, ".vti"), readdir(dir))
        @test length(files) == 5                # t = 0, 0.025, 0.05, 0.075, 0.1
        @test sim.t ≈ 0.1
        # each snapshot carries its own time, so ParaView's series is in simulation time
        times = [read_vti(joinpath(dir, f))[2]["TimeValue"] for f in sort(files)]
        @test times ≈ 0:0.025:0.1 atol = 8 * eps(0.1)   # run! lands on the output times to 8 eps
        @test eltype(read_vti(joinpath(dir, files[end]))[1]["density"]) == Float32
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
