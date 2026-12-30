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
        @test length(lines) == 4                # names, run, two particles
        @test parse.(Float64, split(lines[3])) == [a.particles.gravitating.data[q][1] for q in 1:7]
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
# VTK defines them, the field data, and the whole extent. A file that breaks the format is an
# error, not a failed `@test`: some tests read thousands of files, and each `@test` here would
# count once per block of each, more than all the other tests of the suite together.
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
        nbytes == nc * prod(n) * sizeof(T) ||               # the block holds what the header says
            error("$fn: the block of $(m[2]) has $nbytes bytes, not $(nc * prod(n) * sizeof(T))")
        cells[m[2]] = reshape(collect(reinterpret(T, raw[base+off+8:base+off+7+nbytes])), nc, n...)
        stop = max(stop, base + off + 8 + nbytes)
    end
    # a string is the codes of its characters and a zero
    value(name, x) = name == "RunID" ? String(Char.(parse.(Int, split(x))[1:end-1])) : parse(Float64, x)
    fielddata = Dict{String,Any}(m[1] => value(m[1], m[2]) for m in
                     eachmatch(r"Name=\"(\w+)\" NumberOfTuples=\"1\" format=\"ascii\">([^<]*)<", head))
    # the last block ends where the closing tags begin: no bytes unaccounted for
    String(raw[stop:end]) == "\n  </AppendedData>\n</VTKFile>\n" ||
        error("$fn: the last block does not end where the closing tags begin")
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
        # `read_vti` refuses a block of the wrong size and bytes after the last block
        raw = read(f)
        base = findnext(==(UInt8('_')), raw, last(findfirst(b"<AppendedData encoding=\"raw\">", raw))) + 1
        bad = joinpath(dir, "bad.vti")
        write(bad, [raw[1:base-1]; reinterpret(UInt8, [reinterpret(UInt64, raw[base:base+7])[1] - 8]); raw[base+8:end]])
        @test_throws "bytes, not" read_vti(bad)
        write(bad, [raw; 0x00])
        @test_throws "closing tags" read_vti(bad)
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
        # the same but for its number in the run
        unnumbered(raw) = replace(String(copy(raw)), r" *<DataArray [^\n]*Name=\"RunSnapshot\"[^\n]*\n" => "")
        @test unnumbered(read(joinpath(dir, "data_00004.vti"))) == unnumbered(whole)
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

# The files of a series, `<stem>_NNNNN.vti`, without those set aside from earlier runs.
series(dir, stem="data") = filter(f -> occursin(Regex("^\\Q$stem\\E_\\d{5}\\.vti\$"), f), readdir(dir))
# A snapshot without the ID of its run, which differs between two executions of a script.
function snapshot(f)
    cells, clock, _ = read_vti(f)
    return cells, delete!(delete!(clock, "RunID"), "RunSnapshot")
end
# Whether every file of `before`, a list of contents, is still in the folder under some name.
survive(before, dir) = issubset(before, [read(f) for f in readdir(dir; join=true)])

@testset "a script that calls run! more than once can be executed again" begin
    sod(nx=32) = P.sod_shock_tube(; nx)[1]
    run(sim, tmax, dir; kw...) = run!(sim; tmax, dtout=0.02, outdir=dir, verbose=false, kw...)
    names(stem, last) = ["$(stem)_0000$q.vti" for q in 0:last]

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
    function restart(dir, nx; between=false, amp=1, basename="data")
        sim = sod(nx)
        run(sim, 0.04, dir)
        between && step!(sim, 1e-3)             # a checkpoint between two outputs
        chk = save_checkpoint(sim, joinpath(dir, "chk"))
        sim2 = sod(nx)
        load_checkpoint!(sim2, chk)
        sim2.U .*= amp                          # a state edited after loading
        run(sim2, 0.06, dir; basename)
        run(sim2, 0.08, dir; basename)
    end
    between(dir, nx) = restart(dir, nx; between=true)
    edited(dir, nx) = restart(dir, nx; amp=1 + nx / 1000)
    own_name(dir, nx) = restart(dir, nx; basename="b")
    for (script, files) in ((two_runs, names("data", 4)),
                            (two_names, [names("a", 4); names("b", 1)]),
                            (late_output, names("data", 3)),
                            (restart, names("data", 4)),
                            (between, names("data", 5)),
                            (edited, names("data", 5)),
                            (own_name, [names("b", 2); names("data", 2)]))
        @testset "$script, after a run with nx = $nx" for nx in (16, 32, 64)
            mktempdir() do dir
                now(d) = [f => snapshot(joinpath(d, f)) for s in ("a", "b", "data") for f in series(d, s)]
                fresh = mktempdir(d -> (script(d, 32); now(d)))
                script(dir, nx)
                before = [read(f) for f in readdir(dir; join=true)]
                script(dir, 32)
                @test first.(now(dir)) == files
                @test now(dir) == fresh
                @test survive(before, dir)      # snapshots and checkpoint, set aside
            end
        end
    end
end

@testset "the files of an earlier run are set aside under its ID" begin
    run(sim, tmax, dir; kw...) = run!(sim; tmax, dtout=0.02, outdir=dir, verbose=false, kw...)
    sod() = P.sod_shock_tube(nx=32)[1]
    mktempdir() do dir
        file(q) = joinpath(dir, "data_0000$q.vti")
        a = sod()
        # the start time in UTC, and a suffix: runs that start in the same second differ
        @test occursin(r"^\d{8}T\d{6}Z-[0-9A-F]{8}$", run_id(a))
        @test allunique(run_id(sod()) for _ in 1:50)
        run(a, 0.04, dir)
        chk = save_checkpoint(a, joinpath(dir, "chk"))
        run(a, 0.08, dir)
        @test all(q -> read_vti(file(q))[2]["RunID"] == run_id(a), 0:4)
        whole = [read(file(q)) for q in 0:4]
        saved = read(chk)

        # restored: the snapshots up to the checkpoint stay, the later ones are set aside, and
        # together they are still the whole series of the first run
        b = sod()
        load_checkpoint!(b, chk)
        @test run_id(b) != run_id(a)
        run(b, 0.06, dir)
        @test [read(file(q)) for q in 0:2] == whole[1:3]
        @test read_vti(file(3))[2]["RunID"] == run_id(b)
        @test series(dir) == ["data_0000$q.vti" for q in 0:3]
        aside(q) = joinpath(dir, "data_old$(run_id(a))_0000$q.vti")
        @test [read(aside(q)) for q in 3:4] == whole[4:5]
        # a checkpoint of another run is set aside too, one of its own replaced
        save_checkpoint(b, chk)
        @test read(joinpath(dir, "chk_old$(run_id(a)).honghu")) == saved
        n = length(readdir(dir))
        run(b, 0.08, dir)
        save_checkpoint(b, chk)
        @test length(readdir(dir)) == n + 1     # data_00004

        # a run restored from a restored one keeps the snapshots of both
        c = sod()
        load_checkpoint!(c, chk)
        run(c, 0.1, dir)
        @test [read_vti(file(q))[2]["RunID"] for q in 0:5] ==
              run_id.([a, a, a, b, b, c])

        # a new simulation sets all of it aside, and the first run is whole again
        d = sod()
        run(d, 0.02, dir)
        @test series(dir) == ["data_00000.vti", "data_00001.vti"]
        @test [read(aside(q)) for q in 0:4] == whole

        # a name that is taken is not written over
        write(file(4), whole[5])
        run(d, 0.04, dir)
        @test read(aside(4)) == whole[5]
        @test isfile(joinpath(dir, "data_old$(run_id(a))-2_00004.vti"))

        # the checkpoint loaded into a simulation that goes on starts another run
        id = run_id(d)
        load_checkpoint!(d, chk)
        @test run_id(d) != id
        # and one that is refused does not
        id = run_id(d)
        write(joinpath(dir, "bad"), "not a checkpoint")
        @test_throws ErrorException load_checkpoint!(d, joinpath(dir, "bad"))
        @test run_id(d) == id
    end
    # a run restored and stopped before its first output loses nothing
    mktempdir() do dir
        a = sod()
        run(a, 0.04, dir)
        chk = save_checkpoint(a, joinpath(dir, "chk"))
        run(a, 0.08, dir)
        before = [read(f) for f in readdir(dir; join=true)]
        for kw in ((maxsteps=0,), (callback=_ -> false,), (maxsteps=5, dtout=nothing))
            b = load_checkpoint!(sod(), chk)
            run(b, 0.08, dir; kw...)
            @test survive(before, dir)
            @test series(dir)[1:3] == ["data_0000$q.vti" for q in 0:2]
        end
        # a clock set back by the user does not matter: the runs and their steps decide
        a.t = 0
        chk = save_checkpoint(a, joinpath(dir, "chk0"))
        run(load_checkpoint!(sod(), chk), 0.02, dir)
        @test survive(before, dir)
    end
    # files without an ID, of an earlier version or cut off as they were written
    mktempdir() do dir
        write(joinpath(dir, "data_00000.vti"), "old")
        write(joinpath(dir, "data_00001.vti"), "")
        write(joinpath(dir, "data_notes.vti"), "mine")
        write(joinpath(dir, "chk.honghu"), "old checkpoint")
        a = sod()
        run(a, 0.02, dir)
        save_checkpoint(a, joinpath(dir, "chk"))
        # under a hash, one for the whole series
        olds = filter(contains("_old"), readdir(dir))
        @test length(olds) == 3
        hashed(r) = match(r, only(filter(contains(r), olds)))[1]
        h = hashed(r"^data_old([0-9A-F]{8})_00000\.vti$")
        @test hashed(r"^data_old([0-9A-F]{8})_00001\.vti$") == h
        @test read(joinpath(dir, "data_old$(h)_00000.vti"), String) == "old"
        @test filesize(joinpath(dir, "data_old$(h)_00001.vti")) == 0
        c = hashed(r"^chk_old([0-9A-F]{8})\.honghu$")
        @test read(joinpath(dir, "chk_old$c.honghu"), String) == "old checkpoint"
        @test read(joinpath(dir, "data_notes.vti"), String) == "mine"

        # an ID that is not one is never part of a file name
        f = joinpath(dir, "data_00000.vti")
        s = replace(String(read(f)), r"(Name=\"RunID\"[^>]*>)[\d ]*" => s"\g<1>46 46 47 120 0")
        write(f, s)
        run(sod(), 0.02, dir)
        @test count(contains(r"^data_old[0-9A-F]{8}_00000\.vti$"), readdir(dir)) == 2
    end
    # a snapshot written after the checkpoint at the same step, of an edited state, is later
    mktempdir() do dir
        a = sod()
        run(a, 0.04, dir)
        chk = save_checkpoint(a, joinpath(dir, "chk"))
        a.U .*= 2
        run(a, 0.06, dir)
        @test length(series(dir)) == 5
        b = load_checkpoint!(sod(), chk)
        run(b, 0.06, dir)
        @test [read_vti(joinpath(dir, f))[2]["RunID"] for f in series(dir)] == run_id.([a, a, a, b])
    end
    # nor is a file that the user wrote with `write_vtk`, which `run!` has not counted
    mktempdir() do dir
        a = sod()
        for q in 0:4
            write_vtk(a, joinpath(dir, "data_0000$q"))
            q == 2 && save_checkpoint(a, joinpath(dir, "chk"))
            step!(a)
        end
        b = load_checkpoint!(sod(), joinpath(dir, "chk.honghu"))
        run(b, b.t + 0.02, dir)
        @test [read_vti(joinpath(dir, f))[2]["RunID"] for f in series(dir)] == run_id.([a, a, a, b])
    end
    # a step set back by the user, so that `maxsteps` counts afresh, is the same run still
    mktempdir() do dir
        a = sod()
        run(a, 0.04, dir)
        chk = save_checkpoint(a, joinpath(dir, "chk"))
        a.t, a.step = 0, 0
        save_checkpoint(a, chk)
        run(load_checkpoint!(sod(), chk), 0.02, dir)
        @test series(dir) == ["data_0000$q.vti" for q in 0:4]
        run(a, 0.02, mkpath(joinpath(dir, "a")))
        a.t, a.step = 0, 0
        run(a, 0.02, joinpath(dir, "a"))
        @test readdir(joinpath(dir, "a")) == ["data_0000$q.vti" for q in 0:3]
        @test count(endswith(".honghu"), readdir(dir)) == 1
    end
    # a device run saves through copies on the host: they are the same run, and one file stays
    mktempdir() do dir
        a = sod()
        for _ in 1:3
            step!(a)
            save_checkpoint(Honghu.on_backend(a, Honghu.CPUThreads()), joinpath(dir, "chk"))
        end
        @test readdir(dir) == ["chk.honghu"]
        @test load_checkpoint!(sod(), joinpath(dir, "chk.honghu")).step == 3
    end
    # a folder with the name of the checkpoint is not replaced
    mktempdir() do dir
        mkpath(joinpath(dir, "kh.honghu"))
        write(joinpath(dir, "kh.honghu", "mine"), "")
        @test_throws ArgumentError save_checkpoint(sod(), joinpath(dir, "kh"))
        @test readdir(dir) == ["kh.honghu"] && isfile(joinpath(dir, "kh.honghu", "mine"))
    end
    # through a link, everything is in the folder of its target, which need not exist yet
    mktempdir() do dir
        mkpath(joinpath(dir, "scratch"))
        link = joinpath(dir, "chk.honghu")
        symlink(joinpath("scratch", "far.honghu"), link)
        a, b = sod(), sod()
        for sim in (a, a, b)
            save_checkpoint(sim, link)
        end
        @test readdir(dir) == ["chk.honghu", "scratch"] && islink(link)
        @test readdir(joinpath(dir, "scratch")) == ["far.honghu", "far_old$(run_id(a)).honghu"]
    end
    # a copy goes on from its own state: what the original wrote since is another run's
    for copy in (deepcopy, sim -> Honghu.on_backend(sim, Honghu.CPUThreads()))
        mktempdir() do dir
            a = sod()
            b = copy(a)
            run(a, 0.08, dir)
            chk = save_checkpoint(a, joinpath(dir, "chk"))
            before = [read(f) for f in readdir(dir; join=true)]
            run(b, 0.04, dir)
            save_checkpoint(b, chk)
            @test series(dir) == ["data_0000$q.vti" for q in 0:2]
            @test read_vti(joinpath(dir, "data_00002.vti"))[2]["TimeValue"] == b.t
            @test survive(before, dir)
        end
    end
    # a save that fails leaves the checkpoint before it as it was
    mktempdir() do dir
        a, _ = P.binary_orbit(n=16)
        chk = save_checkpoint(a, joinpath(dir, "chk"))
        before = read(chk)
        mkpath(chk * ".part")                   # where the new file is written first
        @test_throws SystemError save_checkpoint(a, chk)
        @test read(chk) == before
        rm(chk * ".part")
        step!(a)
        save_checkpoint(a, chk)
        @test read(chk) != before && readdir(dir) == ["chk.honghu"]
    end
    # a checkpoint written before there were IDs: its footer is missing
    mktempdir() do dir
        a = sod()
        run(a, 0.02, dir)
        raw = read(save_checkpoint(a, joinpath(dir, "chk")))
        n = Int(reinterpret(Int64, raw[end-15:end-8])[1])
        old = joinpath(dir, "old.honghu")
        write(old, raw[1:end-16-n])
        # nor have the snapshots of that time, which are kept by their step
        for q in 0:1
            f = joinpath(dir, "data_0000$q.vti")
            write(f, replace(String(read(f)), r" *<DataArray [^\n]*Name=\"Run[^\n]*\n" => ""))
        end
        kept = [read(joinpath(dir, "data_0000$q.vti")) for q in 0:1]
        b = load_checkpoint!(sod(), old)
        @test b.U == a.U && b.step == a.step
        run(b, 0.04, dir)
        @test [read(joinpath(dir, "data_0000$q.vti")) for q in 0:1] == kept
        @test survive([raw], dir)
    end
    # `*_old*` matches every file of the earlier runs, and none of the last
    mktempdir() do dir
        script(d) = (a = sod(); run(a, 0.04, d); save_checkpoint(a, joinpath(d, "chk")))
        fresh = mktempdir(d -> (script(d); readdir(d)))
        foreach(_ -> script(dir), 1:3)
        @test filter(!contains("_old"), readdir(dir)) == fresh
        @test length(readdir(dir)) == 3 * length(fresh)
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
    # In single precision the output times of a long series are the exact ones rounded, not a sum
    # that has drifted by intervals, low or high.
    for (t1, dtout, n) in ((1000, 0.05, 2000), (0, 0.4, 2500))
        mktempdir() do dir
            T = Float32
            sim = Simulation(; n=(4, 1, 1), xhi=(1e4, 1.0, 1.0), boundaries=Boundaries(Periodic()),
                             eos=IdealGas(gamma=T(1.4), cv=T(1)), T)
            set_initial_conditions!((x, y, z) -> (rho=T(1), v=(T(0), T(0), T(0)), p=T(1)), sim)
            sim.t = t1
            t2 = t1 + n * dtout
            run!(sim; tmax=t2, dtout, outdir=dir, verbose=false)
            files = readdir(dir)
            @test length(files) == n + 1
            times = [read_vti(joinpath(dir, f))[2]["TimeValue"] for f in files]
            @test times[end] == T(t2)
            @test maximum(abs, times .- (t1 .+ dtout .* (0:n))) <= 2 * eps(T(t2))
        end
    end
    # an interval longer than the run still writes the opening state alone
    mktempdir() do dir
        sim, _ = P.sod_shock_tube(nx=32)
        run!(sim; tmax=0.02, dtout=1e10, outdir=dir, verbose=false)
        @test readdir(dir) == ["data_00000.vti"]
        # one that is not positive would never end
        for dtout in (0, -0.01, NaN, 1e-20)     # the last is lost in the round-off of the time
            @test_throws ArgumentError run!(sim; tmax=0.04, dtout, maxsteps=sim.step + 2,
                                            outdir=dir, verbose=false)
        end
    end
end

@testset "particle tables belong to the run that wrote them" begin
    mktempdir() do dir
        a, _ = P.binary_orbit(n=16)
        run(sim) = run!(sim; tmax=1e3, maxsteps=sim.step + 1, outdir=dir, verbose=false)
        run(a)
        lines = readlines(joinpath(dir, "data_00001_gravitating.txt"))
        @test startswith(lines[1], "# x y z mass")
        @test startswith(lines[2], "# run = $(run_id(a)), snapshot = 2, step = 1,")
        chk = save_checkpoint(a, joinpath(dir, "chk"))
        # without their .vti files, the tables of the run still count
        foreach(rm, filter(endswith(".vti"), readdir(dir; join=true)))
        before = [read(f) for f in readdir(dir; join=true)]
        run(a)
        @test isfile(joinpath(dir, "data_00003.vti"))
        later = [before; [read(f) for f in readdir(dir; join=true)]]
        # restored: the tables up to the checkpoint stay, the later files are set aside
        b, _ = P.binary_orbit(n=16)
        load_checkpoint!(b, chk)
        run(b)
        @test survive(later, dir)
        @test isfile(joinpath(dir, "data_00001_gravitating.txt"))
        @test isfile(joinpath(dir, "data_old$(run_id(a))_00003_gravitating.txt"))
        @test read_vti(joinpath(dir, "data_00003.vti"))[2]["RunID"] == run_id(b)
    end
end

@testset "particle tables stay with their snapshots" begin
    run(sim, dir; kw...) = run!(sim; tmax=1e3, maxsteps=sim.step + 1, outdir=dir, verbose=false, kw...)
    orbit() = P.binary_orbit(n=16)[1]
    # a folder and a checkpoint of before there were IDs
    mktempdir() do dir
        a = orbit()
        run(a, dir)
        run(a, dir)
        raw = read(save_checkpoint(a, joinpath(dir, "chk")))
        n = Int(reinterpret(Int64, raw[end-15:end-8])[1])
        write(joinpath(dir, "chk.honghu"), raw[1:end-16-n])
        for f in readdir(dir; join=true)
            endswith(f, ".honghu") && continue
            write(f, replace(String(read(f)), r" *<DataArray [^\n]*Name=\"Run[^\n]*\n|# run = [^\n]*\n" => ""))
        end
        before = Dict(f => read(joinpath(dir, f)) for f in readdir(dir))
        b = load_checkpoint!(orbit(), joinpath(dir, "chk.honghu"))
        run(b, dir)
        # all kept in place, and no second copy of the opening state
        @test all(f -> read(joinpath(dir, f)) == before[f], keys(before))
        @test length(readdir(dir)) == length(before) + 2
    end
    # a type whose name has a number in it, as the tables of another series do
    mktempdir() do dir
        function stars(m)
            sim = Simulation(; n=(8, 8, 8), xlo=(-1.0, -1.0, -1.0), xhi=(1.0, 1.0, 1.0), hydro=false,
                             gravity=SelfGravity(G=1.0), boundaries=Boundaries(Outflow()),
                             particles=(Gravitating(name=:stars_10000_K),))
            set_initial_conditions!((x, y, z) -> (rho=0.0, p=1.0), sim)
            add_particles!(sim, :stars_10000_K; x=[-0.4, 0.4], y=0.0, z=0.0, mass=m, vy=[-1.0, 1.0])
            return sim
        end
        a = stars(1.0)
        run(a, dir)
        before = [read(f) for f in readdir(dir; join=true)]
        run(stars(2.0), dir)
        after = [read(f) for f in readdir(dir; join=true)]
        @test length(after) == 2 * length(before) && issubset(before, after)
        @test isfile(joinpath(dir, "data_old$(run_id(a))_00000_stars_10000_K.txt"))
    end
    # a series whose name is that of another and a number
    mktempdir() do dir
        a = orbit()
        run(a, dir; basename="kh_20261227")
        before = Dict(f => read(joinpath(dir, f)) for f in readdir(dir))
        run(a, dir; basename="kh")
        @test isfile(joinpath(dir, "kh_00000.vti"))
        run(orbit(), dir; basename="kh")
        @test all(f -> read(joinpath(dir, f)) == before[f], keys(before))
        # with the files of that series that were set aside
        run(orbit(), dir; basename="kh_20261227")
        before = Dict(f => read(joinpath(dir, f)) for f in readdir(dir) if startswith(f, "kh_20261227_"))
        run(orbit(), dir; basename="kh")
        @test all(f -> isfile(joinpath(dir, f)) && read(joinpath(dir, f)) == before[f], keys(before))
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
