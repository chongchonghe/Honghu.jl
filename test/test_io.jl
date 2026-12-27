@testset "checkpoint round trip" begin
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=64)
        run!(sim; tmax=0.05, verbose=false)
        f = save_checkpoint(sim, joinpath(dir, "chk"))
        @test isfile(f)
        @test endswith(f, ".honghu")
        @test read(f)[1:8] == b"HONGHU\x00\x06"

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

@testset "a checkpoint of another box is refused" begin
    mktempdir() do dir
        box(lo, hi; T=Float64) = set_initial_conditions!((x, y, z) -> (rho=1.0, p=1.0),
            Simulation(; n=(16, 1, 1), xlo=(lo, 0.0, 0.0), xhi=(hi, 1.0, 1.0), T,
                       eos=IdealGas(gamma=T(1.4), cv=one(T))))
        a = box(0.1, 1.3)
        step!(a, 1e-3)
        f = save_checkpoint(a, joinpath(dir, "chk"))
        # as many cells, but another size, or the same size elsewhere
        for (lo, hi) in ((0.1, 13.0), (1.1, 2.3))
            b = box(lo, hi)
            U0 = copy(b.U)
            @test_throws "domain" load_checkpoint!(b, f)
            @test b.U == U0 && b.t == 0 && b.step == 0
        end
        # edges that differ by round-off, as another way of computing them gives, are the same box
        c = box(nextfloat(0.1), prevfloat(1.3))
        load_checkpoint!(c, f)
        @test c.U == a.U
        # single precision
        s = box(0.1, 1.3; T=Float32)
        step!(s, 1.0f-3)
        s2 = box(0.1, 1.3; T=Float32)
        load_checkpoint!(s2, save_checkpoint(s, joinpath(dir, "single")))
        @test s2.U == s.U
    end
end

@testset "only the current checkpoint format is read" begin
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=32)
        run!(sim; tmax=0.02, verbose=false)
        raw = read(save_checkpoint(sim, joinpath(dir, "chk")))
        sim2, _ = P.sod_shock_tube(nx=32)
        U0 = copy(sim2.U)
        bad = joinpath(dir, "bad.honghu")
        refused(magic, message) = begin
            write(bad, vcat(magic, raw[9:end]))
            @test_throws message load_checkpoint!(sim2, bad)
            @test sim2.U == U0 && sim2.t == 0 && sim2.step == 0
        end
        # the earlier formats, and what the package wrote when it was called Hydro3D
        for v in 0x01:0x05
            refused(vcat(b"HONGHU\x00", v), "version that wrote it")
        end
        refused(b"HYDRO3D\x01", "version that wrote it")
        # anything else
        refused(b"NOTMAGIC", "not a Honghu checkpoint")
        write(bad, "HON")
        @test_throws "not a Honghu checkpoint" load_checkpoint!(sim2, bad)

        # a script that saves to a fixed `.h3d` path and loads it back still works
        f = save_checkpoint(sim, joinpath(dir, "run.h3d"))
        @test f == joinpath(dir, "run.h3d")
        load_checkpoint!(sim2, f)
        @test sim2.U == sim.U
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

@testset "a continued run adds to its snapshots" begin
    mktempdir() do dir
        vtis() = filter(endswith(".vti"), readdir(dir))
        times() = [read_vti(joinpath(dir, f))[2]["TimeValue"] for f in vtis()]
        run(sim, tmax; kw...) = run!(sim; tmax, dtout=0.02, outdir=dir, verbose=false, kw...)
        sim, _ = P.sod_shock_tube(nx=32)
        run(sim, 0.04)
        chk = save_checkpoint(sim, joinpath(dir, "chk"))
        before = [read(joinpath(dir, f)) for f in vtis()]
        @test length(before) == 3

        # from a checkpoint into the same folder: the old files are untouched, the numbers go
        # on, and the state at the restart, which data_00002 holds, is not written twice
        sim2, _ = P.sod_shock_tube(nx=32)
        load_checkpoint!(sim2, chk)
        run(sim2, 0.08)
        @test vtis() == ["data_0000$q.vti" for q in 0:4]
        @test [read(joinpath(dir, f)) for f in vtis()[1:3]] == before
        @test times() ≈ 0:0.02:0.08 atol = 8 * eps(0.1)

        # the same simulation run on, after steps that wrote nothing: its state is a new snapshot
        step!(sim2, 1e-3)
        run(sim2, 0.11)
        @test times()[6] ≈ 0.081
        @test vtis()[end] == "data_00006.vti"

        # other names in the folder do not count
        run(sim2, 0.12; basename="data_00")
        @test isfile(joinpath(dir, "data_00_00000.vti"))

        # a new simulation starts its series again at 0, over the old one
        sim3, _ = P.sod_shock_tube(nx=32)
        run(sim3, 0.02)
        @test read_vti(joinpath(dir, "data_00000.vti"))[2]["CYCLE"] == 0
        @test read_vti(joinpath(dir, "data_00001.vti"))[2]["TimeValue"] == sim3.t
    end
end

@testset "a continued run skips its opening snapshot only for an identical file" begin
    mktempdir() do dir
        vtis() = filter(endswith(".vti"), readdir(dir))
        run(sim, tmax; outdir=dir) = run!(sim; tmax, dtout=0.02, outdir, verbose=false)
        sim, _ = P.sod_shock_tube(nx=32)
        run(sim, 0.02)
        # a state edited at the same time and step is a new snapshot
        sim.U[Honghu.IRHO, :, :, :] .*= 2
        run(sim, 0.04)
        @test length(vtis()) == 4
        @test read_vti(joinpath(dir, "data_00002.vti"))[1]["density"] ==
              2 .* read_vti(joinpath(dir, "data_00001.vti"))[1]["density"]
        # and so is one whose file was cut off while it was written
        last = joinpath(dir, "data_00003.vti")
        whole = read(last)
        write(last, whole[1:end-100])
        run(sim, 0.06)
        @test read(joinpath(dir, "data_00004.vti")) == whole
        @test length(vtis()) == 6

        # the working directory given as an empty path
        cd(dir) do
            before = read("data_00000.vti")
            run(sim, 0.08; outdir="")
            @test read("data_00000.vti") == before && length(vtis()) == 7
        end
    end
    # the particle tables belong to the snapshot
    mktempdir() do dir
        a, _ = P.binary_orbit(n=16)
        step!(a)
        run(; steps) = run!(a; tmax=1e3, maxsteps=a.step + steps, outdir=dir, verbose=false)
        run(steps=1)
        @test length(readdir(dir)) == 4
        run(steps=1)
        @test length(readdir(dir)) == 6                  # the opening state was there already
        rm(joinpath(dir, "data_00002_gravitating.txt"))
        run(steps=1)
        @test isfile(joinpath(dir, "data_00003_gravitating.txt"))
        @test isfile(joinpath(dir, "data_00004.vti"))
    end
end

@testset "a script that calls run! more than once can be executed again" begin
    sod(nx=32) = P.sod_shock_tube(; nx)[1]
    run(sim, tmax, dir; kw...) = run!(sim; tmax, dtout=0.02, outdir=dir, verbose=false, kw...)
    contents(dir) = Dict(f => read(joinpath(dir, f)) for f in readdir(dir))
    names(stem, last) = ["$(stem)_0000$q.vti" for q in 0:last]
    vtis(dir) = filter(endswith(".vti"), readdir(dir))

    # Each script takes the resolution, so that the files it finds can be those of a run whose
    # steps were others: a script is edited between two executions.
    function two_runs(dir, nx)
        sim = sod(nx)
        run(sim, 0.04, dir)
        run(sim, 0.08, dir)
    end
    function two_names(dir, nx)
        sim = sod(nx)
        run(sim, 0.02, dir; basename="a")
        run(sim, 0.04, dir; basename="b")
        run(sim, 0.08, dir; basename="a")
    end
    function late_output(dir, nx)
        sim = sod(nx)
        run!(sim; tmax=0.02, verbose=false)
        run(sim, 0.04, dir)
        run(sim, 0.08, dir)
    end
    function restart(dir, nx)
        sim = sod(nx)
        run(sim, 0.04, dir)
        chk = save_checkpoint(sim, joinpath(dir, "chk"))
        sim2 = sod(nx)
        load_checkpoint!(sim2, chk)
        run(sim2, 0.06, dir)
        run(sim2, 0.08, dir)
    end
    for (script, files) in ((two_runs, names("data", 4)),
                            (two_names, [names("a", 4); names("b", 1)]),
                            (late_output, names("data", 3)),
                            (restart, names("data", 4)))
        @testset "$script, after a run with nx = $nx" for nx in (16, 32, 64)
            mktempdir() do dir
                fresh = mktempdir(d -> (script(d, 32); contents(d)))
                script(dir, nx)
                script(dir, 32)
                @test vtis(dir) == files
                @test contents(dir) == fresh
            end
        end
    end
end

@testset "a restored run goes on after the snapshot of its checkpoint" begin
    run(sim, tmax, dir; kw...) = run!(sim; tmax, dtout=0.02, outdir=dir, verbose=false, kw...)
    vtis(dir) = filter(endswith(".vti"), readdir(dir))
    clock(f) = read_vti(f)[2]
    mktempdir() do dir
        file(q) = joinpath(dir, "data_0000$q.vti")
        sim, _ = P.sod_shock_tube(nx=32)
        run(sim, 0.04, dir)
        chk = save_checkpoint(sim, joinpath(dir, "chk"))
        run(sim, 0.08, dir)
        whole = [read(file(q)) for q in 0:4]
        # into the simulation that wrote the series: its record is of a later state
        load_checkpoint!(sim, chk)
        step!(sim, 1e-3)
        run(sim, 0.05, dir)
        @test [read(file(q)) for q in 0:2] == whole[1:3]
        @test clock(file(3))["CYCLE"] == clock(file(2))["CYCLE"] + 1     # the state it opened on
        @test length(vtis(dir)) == 5

        # a file of another run, with the step of the checkpoint but a later time, is not kept
        sim1, _ = P.sod_shock_tube(nx=32)
        load_checkpoint!(sim1, chk)
        sim1.t += 0.01
        write_vtk(sim1, file(3))
        load_checkpoint!(sim1, chk)
        run(sim1, 0.06, dir)
        @test read(file(3)) == whole[4]
        @test [read(file(q)) for q in 0:2] == whole[1:3]

        # a file whose step cannot be read is kept before the checkpoint's own snapshot, and
        # replaced after it
        sim2, _ = P.sod_shock_tube(nx=32)
        load_checkpoint!(sim2, chk)
        write(file(1), "")
        write(file(3), "")
        run(sim2, 0.06, dir)
        @test filesize(file(1)) == 0
        @test read(file(3)) == whole[4]
        @test length(vtis(dir)) == 5

        # a checkpoint that is refused leaves the record as it was, which the folder, now
        # empty, does not give
        foreach(rm, filter(endswith(".vti"), readdir(dir; join=true)))
        write(joinpath(dir, "bad"), "not a checkpoint")
        @test_throws ErrorException load_checkpoint!(sim2, joinpath(dir, "bad"))
        run(sim2, 0.08, dir)
        @test vtis(dir) == ["data_00004.vti", "data_00005.vti"]
    end
end

@testset "a restored run loses no snapshot it does not replace" begin
    run(sim, tmax, dir; kw...) = run!(sim; tmax, dtout=0.02, outdir=dir, verbose=false, kw...)
    contents(dir) = Dict(f => read(joinpath(dir, f)) for f in readdir(dir))
    function restored(chk)
        sim, _ = P.sod_shock_tube(nx=32)
        return load_checkpoint!(sim, chk)
    end
    # stopped before its first output, it leaves the folder as it was
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=32)
        run(sim, 0.04, dir)
        chk = save_checkpoint(sim, joinpath(dir, "chk"))
        run(sim, 0.08, dir)
        before = contents(dir)
        run(restored(chk), 0.08, dir; maxsteps=0)
        @test contents(dir) == before
        run(restored(chk), 0.08, dir; callback=_ -> false)
        @test contents(dir) == before
        run!(restored(chk); tmax=0.08, maxsteps=5, outdir=dir, verbose=false)    # no `dtout`
        @test contents(dir) == before
    end
    # a clock set back, as after a relaxation, does not end the series: its steps run on
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=32)
        run(sim, 0.04, dir)
        sim.t = 0
        chk0 = save_checkpoint(sim, joinpath(dir, "chk0"))
        before = contents(dir)
        run(restored(chk0), 0.02, dir)
        @test all(f -> read(joinpath(dir, f)) == before[f], keys(before))
        @test isfile(joinpath(dir, "data_00004.vti"))

        run(sim, 0.02, dir)
        chk = save_checkpoint(sim, joinpath(dir, "chk"))
        before = contents(dir)
        run(restored(chk), 0.04, dir)
        @test all(f -> read(joinpath(dir, f)) == before[f], keys(before))
        @test isfile(joinpath(dir, "data_00005.vti"))
    end
end

@testset "run! knows its series by the folder, however it is named" begin
    run(sim, tmax, dir; kw...) = run!(sim; tmax, dtout=0.02, outdir=dir, verbose=false, kw...)
    vtis(dir) = filter(endswith(".vti"), readdir(dir))
    mktempdir() do dir
        mkpath(joinpath(dir, "sub"))
        sim, _ = P.sod_shock_tube(nx=32)
        cd(() -> run(sim, 0.02, "out"), dir)
        before = read(joinpath(dir, "out", "data_00000.vti"))
        # the same folder by another path, and by the empty one
        cd(() -> run(sim, 0.04, joinpath("..", "out")), joinpath(dir, "sub"))
        cd(() -> run(sim, 0.06, ""), joinpath(dir, "out"))
        @test vtis(joinpath(dir, "out")) == ["data_0000$q.vti" for q in 0:3]
        @test read(joinpath(dir, "out", "data_00000.vti")) == before
        # the same path from elsewhere is another folder, with a series of its own
        cd(() -> run(sim, 0.08, "out"), joinpath(dir, "sub"))
        @test vtis(joinpath(dir, "sub", "out")) == ["data_00000.vti", "data_00001.vti"]
        # a copy of the simulation, as for a device, goes on with the series
        copy = Honghu.on_backend(sim, Honghu.CPUThreads())
        run(copy, 0.1, joinpath(dir, "out"))
        @test read(joinpath(dir, "out", "data_00000.vti")) == before
        @test length(vtis(joinpath(dir, "out"))) == 6
    end
end

@testset "the last output falls on tmax" begin
    # Sums of dtout that miss tmax by round-off: 0.5 + 5 x 0.1 is an ulp short of 1, and in
    # single precision the sum drifts by up to 1% of an interval here. And t + (tmax - t), a
    # single step, that rounds to an ulp below tmax (0.93) and above it (0.11).
    for (T, t1, t2, dtout, n) in ((Float64, 0.5, 1.0, 0.1, 5), (Float64, 0.18, 0.93, 0.75, 1),
                                  (Float64, 0.04, 0.11, 0.07, 1), (Float32, 0.0, 1.0, 0.01, 100),
                                  (Float32, 9.0, 10.0, 0.02, 50), (Float32, 0.0, 1.0, 0.001, 1000))
        mktempdir() do dir
            # cells so wide that only the output times limit the step
            sim = Simulation(; n=(8, 1, 1), xhi=(1e3, 1.0, 1.0), boundaries=Boundaries(Periodic()),
                             eos=IdealGas(gamma=T(1.4), cv=T(1)), T)
            set_initial_conditions!((x, y, z) -> (rho=T(1), v=(T(0), T(0), T(0)), p=T(1)), sim)
            t1 > 0 && run!(sim; tmax=t1, verbose=false)
            run!(sim; tmax=t2, dtout, outdir=dir, verbose=false)
            @test sim.t == T(t2)
            files = filter(endswith(".vti"), readdir(dir))
            @test length(files) == n + 1
            @test read_vti(joinpath(dir, files[end]))[2]["TimeValue"] == T(t2)
            # so the next call has no second copy of that state to write
            run!(sim; tmax=t2 + dtout, dtout, outdir=dir, verbose=false)
            @test length(readdir(dir)) == n + 2
        end
    end
    # A sum that drifts high by more than an interval passes tmax before its last output is due:
    # the series is an output or two short, but still ends on tmax.
    mktempdir() do dir
        T = Float32
        sim = Simulation(; n=(4, 1, 1), xhi=(1e3, 1.0, 1.0), boundaries=Boundaries(Periodic()),
                         eos=IdealGas(gamma=T(1.4), cv=T(1)), T)
        set_initial_conditions!((x, y, z) -> (rho=T(1), v=(T(0), T(0), T(0)), p=T(1)), sim)
        sim.t = 1000
        run!(sim; tmax=1100, dtout=0.05, outdir=dir, verbose=false)
        files = readdir(dir)
        @test sim.t == 1100
        @test read_vti(joinpath(dir, files[end]))[2]["TimeValue"] == 1100
        @test 1998 <= length(files) - 1 <= 2000
    end
    # an interval longer than the run still writes the opening state alone
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=32)
        run!(sim; tmax=0.02, dtout=1e10, outdir=dir, verbose=false)
        @test readdir(dir) == ["data_00000.vti"]
        # one that is not positive would never end
        for dtout in (0, -0.01, NaN)
            @test_throws ArgumentError run!(sim; tmax=0.04, dtout, maxsteps=sim.step + 2,
                                            outdir=dir, verbose=false)
        end
    end
end

@testset "particle tables count without their .vti files" begin
    mktempdir() do dir
        a, _ = P.binary_orbit(n=16)
        run(sim) = run!(sim; tmax=1e3, maxsteps=sim.step + 1, outdir=dir, verbose=false)
        run(a)
        chk = save_checkpoint(a, joinpath(dir, "chk"))
        b, _ = P.binary_orbit(n=16)
        load_checkpoint!(b, chk)
        for sim in (a, b)               # run on, and restored
            foreach(rm, filter(endswith(".vti"), readdir(dir; join=true)))
            tables = filter(endswith(".txt"), readdir(dir; join=true))
            before = read.(tables)
            run(sim)
            @test read.(tables) == before
            @test length(filter(endswith(".txt"), readdir(dir))) == length(tables) + 2
        end
    end
    # but not those after the checkpoint's own snapshot, which an execution before left
    mktempdir() do dir
        run(sim) = run!(sim; tmax=1e3, maxsteps=sim.step + 1, outdir=dir, verbose=false)
        for _ in 1:2
            foreach(rm, filter(endswith(".vti"), readdir(dir; join=true)))
            a, _ = P.binary_orbit(n=16)
            run(a)
            chk = save_checkpoint(a, joinpath(dir, "chk"))
            b, _ = P.binary_orbit(n=16)
            load_checkpoint!(b, chk)
            run(b)
            run(b)
            @test filter(endswith(".vti"), readdir(dir)) == ["data_0000$q.vti" for q in 0:3]
        end
    end
end

@testset "the summary counts the steps of its own run" begin
    sim, _ = P.sod_shock_tube(nx=32)
    summary(f) = mktemp() do path, io
        redirect_stdout(f, io)
        flush(io)
        read(path, String)
    end
    first = summary(() -> run!(sim; tmax=1.0, maxsteps=5))
    @test occursin("done: 5 steps, t =", first)
    more = summary(() -> run!(sim; tmax=1.0, maxsteps=7))
    @test occursin("done: 2 steps (7 in total), t =", more)
    # 2 steps of 32 cells in 4 s
    @test occursin("(16 cell-updates/s)", summary(() -> Honghu._print_summary(sim, 2, 4.0)))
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
