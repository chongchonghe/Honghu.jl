# Output: VTK image data for visualisation, plain-text line-outs for quick
# plotting and regression checks, and raw checkpoints for restarts.
#
# The VTK writer emits a self-contained `.vti` file with raw appended binary,
# which ParaView and VisIt read directly. yt does not: its VTK frontend reads only
# Athena 4.x legacy `.vtk` files. It is written by hand so that the package keeps
# no dependencies.

const _VTK_ENDIAN = Base.ENDIAN_BOM == 0x04030201 ? "LittleEndian" : "BigEndian"

_vtk_type(::Type{Float64}) = "Float64"
_vtk_type(::Type{Float32}) = "Float32"

"""
    _rad_group_sum(sim, comps) -> Array{T,4}

Sum of the radiation components `comps` -- given as their offsets *within* a
group, so `IERAD:IERAD` or `IFRX:IFRZ` -- over every frequency group, on the
interior, with the component axis kept.

The unsuffixed radiation outputs are group sums so that a grey file and a
multigroup file of the same problem carry the same quantity. With one group the
sum is the group, and the array is the plain slice it always was.
"""
function _rad_group_sum(sim::Simulation{T}, comps::UnitRange{Int}) where {T}
    g = sim.grid
    ir, jr, kr = g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]
    out = _host_array(sim.R[comps, ir, jr, kr])
    for gr in 2:ngroups(sim.radiation)
        b = gbase(gr)
        out .+= _host_array(sim.R[(b+first(comps)):(b+last(comps)), ir, jr, kr])
    end
    return out
end

"""
    output_fields(sim) -> Vector{Tuple{String,Int,Array}}

The named fields written by [`write_vtk`](@ref): `(name, ncomponents, data)`
where `data` is laid out with the component index first and then `x, y, z`.

A run with mass scalars adds `mass_fraction_1`, ... after `gas_temperature`: the
mass fraction `X_s`, not the conserved density `rho X_s`. A run with MHD adds
`magnetic_field`, the cell-centred field, after them.

`radiation_energy` and `radiation_flux` are summed over the frequency groups.
A multigroup run adds `radiation_energy_1`, `radiation_flux_1`, ... per group
after them; a grey run does not, since those would be exact duplicates of the
totals.
"""
function output_fields(sim::Simulation{T}) where {T}
    g = sim.grid
    ir, jr, kr = g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]
    prim = primitives(sim)
    fields = Tuple{String,Int,Array{T}}[]
    push!(fields, ("density", 1, prim[IRHO:IRHO, :, :, :]))
    push!(fields, ("velocity", 3, prim[IVX:IVZ, :, :, :]))
    push!(fields, ("pressure", 1, prim[IPRE:IPRE, :, :, :]))
    push!(fields, ("gas_temperature", 1, reshape(gas_temperature(sim), 1, g.n...)))
    for s in 1:sim.nscalars
        # `prim` holds rho X_s; the file gets the mass fraction, as `field` does.
        push!(fields, ("mass_fraction_$s", 1,
                       prim[scalar_index(s):scalar_index(s), :, :, :] ./ prim[IRHO:IRHO, :, :, :]))
    end
    has_mhd(sim) && push!(fields, ("magnetic_field", 3, _cell_centred_field(sim)))
    if has_radiation(sim)
        push!(fields, ("radiation_energy", 1, _rad_group_sum(sim, IERAD:IERAD)))
        push!(fields, ("radiation_flux", 3, _rad_group_sum(sim, IFRX:IFRZ)))
        ng = ngroups(sim.radiation)
        if ng > 1
            for gr in 1:ng
                b = gbase(gr)
                push!(fields, ("radiation_energy_$gr", 1, _host_array(sim.R[(b+IERAD):(b+IERAD), ir, jr, kr])))
                push!(fields, ("radiation_flux_$gr", 3, _host_array(sim.R[(b+IFRX):(b+IFRZ), ir, jr, kr])))
            end
        end
        push!(fields, ("radiation_temperature", 1, reshape(radiation_temperature(sim), 1, g.n...)))
    end
    return fields
end

"""
    write_vtk(sim, path; precision = eltype(sim)) -> String

Write the interior state as a VTK image-data file (cell data), the fields of
[`output_fields`](@ref), for ParaView and VisIt. `path` may be given with or
without the `.vti` extension; the file name actually written is returned.

`precision = Float32` writes the fields in single precision, half the size of a
`Float64` file; the default writes them in the simulation's own precision, with
no further rounding. Single precision rounds each value once, to a relative error
of 6e-8, within its normal range, 1.2e-38 to 3.4e38 in magnitude; outside it (an
energy density in cgs units can be) a value loses digits down to 1.4e-45 and
becomes 0 below that, or `Inf` above 3.4e38. In either precision these are derived
fields, not the state itself, which [`save_checkpoint`](@ref) writes.

The file carries the simulation time and step as field data: `TimeValue`, which
ParaView reads as the time of the file, and `TIME` and `CYCLE`, which VisIt
reads. It also carries `RunID`, the ID of the run that wrote it ([`run_id`](@ref)), and
`RunSnapshot`, how many snapshots [`run!`](@ref) had written in that run. A
numbered series such as `data_00000.vti`, `data_00001.vti`, ... is
then a time series in simulation time, not in file number. ParaView may show only
one of the files of a series that have the same time, so give files that are not a
time series, such as the end states of a parameter study, names that do not differ
by a number alone.
"""
function write_vtk(sim::Simulation{T}, path::AbstractString;
                   precision::Type{P}=T) where {T,P<:Union{Float32,Float64}}
    g = sim.grid
    fn = endswith(path, ".vti") ? String(path) : path * ".vti"
    nx, ny, nz = g.n
    fields = output_fields(sim)

    scalars = ""
    vectors = ""
    for (name, nc, _) in fields
        if nc == 1 && isempty(scalars)
            scalars = name
        elseif nc == 3 && isempty(vectors)
            vectors = name
        end
    end

    io = IOBuffer()
    println(io, "<?xml version=\"1.0\"?>")
    println(io, "<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"", _VTK_ENDIAN,
            "\" header_type=\"UInt64\">")
    @printf(io, "  <ImageData WholeExtent=\"0 %d 0 %d 0 %d\" Origin=\"%.17g %.17g %.17g\" Spacing=\"%.17g %.17g %.17g\">\n",
            nx, ny, nz, g.xlo[1], g.xlo[2], g.xlo[3], g.dx[1], g.dx[2], g.dx[3])
    # The time is written in full precision whatever `precision` is, so that a series in
    # single precision still has distinct, exact times.
    println(io, "    <FieldData>")
    for name in ("TimeValue", "TIME")
        @printf(io, "      <DataArray type=\"Float64\" Name=\"%s\" NumberOfTuples=\"1\" format=\"ascii\">%.17g</DataArray>\n",
                name, Float64(sim.t))
    end
    @printf(io, "      <DataArray type=\"Int64\" Name=\"CYCLE\" NumberOfTuples=\"1\" format=\"ascii\">%d</DataArray>\n",
            sim.step)
    println(io, "      <DataArray type=\"String\" Name=\"RunID\" NumberOfTuples=\"1\" format=\"ascii\">",
            _vtk_string(_run_point!(sim).id), "</DataArray>")
    @printf(io, "      <DataArray type=\"Int64\" Name=\"RunSnapshot\" NumberOfTuples=\"1\" format=\"ascii\">%d</DataArray>\n",
            sim.run.written)
    println(io, "    </FieldData>")
    @printf(io, "    <Piece Extent=\"0 %d 0 %d 0 %d\">\n", nx, ny, nz)
    println(io, "      <CellData Scalars=\"", scalars, "\" Vectors=\"", vectors, "\">")
    offset = 0
    for (name, nc, data) in fields
        println(io, "        <DataArray type=\"", _vtk_type(P), "\" Name=\"", name,
                "\" NumberOfComponents=\"", nc, "\" format=\"appended\" offset=\"", offset, "\"/>")
        offset += 8 + length(data) * sizeof(P)
    end
    println(io, "      </CellData>")
    println(io, "    </Piece>")
    println(io, "  </ImageData>")
    println(io, "  <AppendedData encoding=\"raw\">")
    print(io, "   _")
    header = take!(io)

    open(fn, "w") do f
        write(f, header)
        for (_, _, data) in fields
            write(f, UInt64(length(data) * sizeof(P)))
            write(f, P === T ? vec(data) : P.(vec(data)))
        end
        write(f, "\n  </AppendedData>\n</VTKFile>\n")
    end
    return fn
end

# --- the run a file belongs to -----------------------------------------------

const _RUN_ID = r"^\d{8}T\d{6}Z-[0-9A-F]{8}$"
const _NO_RUN = (id="", count=nothing, step=nothing)

# A string in an ascii array of VTK is the codes of its characters and a zero.
_vtk_string(s) = join(Int.(codeunits(s)), ' ') * " 0"

# What the first lines of a snapshot or a particle table say of the run that wrote it: its ID,
# the number of the snapshot in that run, and the step. The ID is empty if there is none, and
# if it does not have the form of one: it becomes part of a file name.
function _file_run(path::AbstractString)
    isfile(path) || return _NO_RUN
    head = String(open(io -> read(io, 4096), path))     # all are written before the data
    number(r) = (q = match(r, head); q === nothing ? nothing : tryparse(Int, q[1]))
    if endswith(path, ".vti")
        m = match(r"Name=\"RunID\"[^>]*>([\d ]+) 0<", head)
        codes = m === nothing ? Int[] : something.(tryparse.(Int, split(m[1])), 0)
        id = String(Char.(filter(c -> 0 < c < 128, codes)))
        count, step = number(r"Name=\"RunSnapshot\"[^>]*>(\d+)<"), number(r"Name=\"CYCLE\"[^>]*>(\d+)<")
    else
        m = match(r"^# run = (\S+), snapshot = \d+, step = \d+,"m, head)
        m === nothing && return _NO_RUN
        id, count, step = String(m[1]), number(r"^# run = \S+ snapshot = (\d+)"m), number(r"^# run = .* step = (\d+)"m)
    end
    return (; id=occursin(_RUN_ID, id) ? id : "", count, step)
end

# Whether a file is part of the past of `sim`: written by its own run, or by one it descends
# from before it left that run. A copy has the ID of the original but not what that wrote
# later. A checkpoint of before there were IDs leaves an empty one in the history, with its
# step, which the files of that time also have.
function _is_past(sim::Simulation, run)
    isempty(run.id) && run.step === nothing && return false
    count, step = something(run.count, 0), something(run.step, 0)
    before(p) = p.id == run.id && count <= p.count && step <= p.step
    return before(_run_point!(sim)) || any(before, sim.run.history)
end

# Where the run of `sim` is now. Whatever writes a file calls it, so that the step in the file
# is never above the one recorded, also after `sim.step` is set back.
function _run_point!(sim::Simulation)
    sim.run.step = max(sim.run.step, sim.step)
    return RunPoint((sim.run.id, sim.run.written, sim.run.step))
end

# Rename a file of another run to `<stem>_old<run ID><tail>`, never over an existing one.
function _set_aside(path, stem, id, tail)
    target, q = string(stem, "_old", id, tail), 1
    while ispath(target)
        q += 1
        target = string(stem, "_old", id, "-", q, tail)
    end
    return mv(path, target)
end

# Make way for the snapshots of `run!` in the series `prefix_NNNNN.vti`: the files of other runs
# are set aside, and the number after the last snapshot of this run is returned,
# with how many files were moved. The files say themselves which run they are of, so neither
# their numbers nor the clock is taken for it. A text file is a particle table if it has the
# name of a type of `sim` or the ID of a run: others are the user's. One without an ID goes
# with the `.vti` of its number. Another number further on, `_NNNNN_`, is that of a table in a
# series of another name, which starts with this one and a number, unless a type of `sim` has
# such a name.
function _open_series(sim::Simulation, prefix::AbstractString)
    dir, stem = dirname(prefix), Base.basename(prefix) * "_"
    tables = ["_$(ps.name).txt" for ps in values(sim.particles)]
    next, others = 0, Tuple{String,String,String}[]
    for f in readdir(isempty(dir) ? "." : dir)
        startswith(f, stem) || continue
        m = match(r"^(\d{5,})(\.vti|_.+\.txt)$", chopprefix(f, stem))
        m === nothing && continue
        ours = m[2] == ".vti" || m[2] in tables
        !ours && occursin(r"^_(?:.*_)?\d{5,}_", m[2]) && continue
        path = joinpath(dir, f)
        run = _file_run(path)
        if m[2] != ".vti" && isempty(run.id)
            ours || continue
            run = _file_run(string(prefix, "_", m[1], ".vti"))
        end
        if _is_past(sim, run)
            n = tryparse(Int, m[1])
            n === nothing || (next = max(next, n + 1))
        else
            push!(others, (path, run.id, string("_", m[1], m[2])))
        end
    end
    # After the loop, which reads the `.vti` files that would be gone. The files without an ID
    # share a hash, so that they stay a series.
    noid = _new_hash()
    foreach(((path, id, tail),) -> _set_aside(path, prefix, isempty(id) ? noid : id, tail), others)
    return next, length(others)
end

# The bytes of a snapshot or a particle table that say which run wrote it, as a range; empty,
# at 1, if there are none.
function _run_lines(path::AbstractString)
    head = open(io -> read(io, 4096), path)
    from, upto = endswith(path, ".vti") ?
        (b"      <DataArray type=\"String\" Name=\"RunID\"", b"    </FieldData>") : (b"# run = ", b"\n")
    a = findfirst(from, head)
    a === nothing && return 1:0
    z = findnext(upto, head, last(a))
    z === nothing && return 1:0
    return first(a):(endswith(path, ".vti") ? first(z) - 1 : last(z))
end

# Whether two snapshots, or two particle tables, hold the same but for the lines on their run;
# false if either is missing.
function _same_snapshot(a::AbstractString, b::AbstractString)
    isfile(a) && isfile(b) || return false
    la, lb = _run_lines(a), _run_lines(b)
    filesize(a) - length(la) == filesize(b) - length(lb) || return false
    before = max(first(la), first(lb)) - 1          # in a file without them they take no bytes
    return open(a) do fa
        open(b) do fb
            read(fa, before) == read(fb, before) || return false
            skip(fa, length(la))
            skip(fb, length(lb))
            while !eof(fa)
                read(fa, 1 << 20) == read(fb, 1 << 20) || return false
            end
            return true
        end
    end
end

"""
    write_line(sim, path; dir = 1, at = nothing)

Write a one-dimensional cut through the domain as a whitespace-separated text
table with a header line: coordinate, then every field of
[`output_fields`](@ref) component by component.

`dir` selects the axis of the cut and `at` the transverse cell indices (a
2-tuple of interior indices, default the middle of the domain). Intended for
quick plotting of shock tubes and Marshak waves.
"""
function write_line(sim::Simulation{T}, path::AbstractString; dir::Int=1, at=nothing) where {T}
    g = sim.grid
    1 <= dir <= 3 || throw(ArgumentError("dir must be 1, 2 or 3"))
    others = (dir == 1 ? (2, 3) : dir == 2 ? (1, 3) : (1, 2))
    idx = at === nothing ? ntuple(m -> cld(g.n[others[m]], 2), 2) : at
    fields = output_fields(sim)

    open(path, "w") do f
        print(f, "# x")
        for (name, nc, _) in fields
            if nc == 1
                print(f, " ", name)
            else
                for c in 1:nc
                    print(f, " ", name, "_", ("x", "y", "z")[c])
                end
            end
        end
        println(f)
        for i in 1:g.n[dir]
            sub = ntuple(3) do d
                d == dir ? i : (d == others[1] ? idx[1] : idx[2])
            end
            x = g.xlo[dir] + (i - 0.5) * g.dx[dir]
            @printf(f, "%.10g", x)
            for (_, nc, data) in fields
                for c in 1:nc
                    @printf(f, " %.10g", data[c, sub[1], sub[2], sub[3]])
                end
            end
            println(f)
        end
    end
    return path
end

"""
    write_particles(sim, path) -> Vector{String}

Write each particle type of `sim` as a whitespace-separated text table,
`<path>_<name>.txt`: a header line of component names (`# x y z mass ...`, a
component with one value per radiation group expanded as `name_1 ... name_NG`), a
second comment line with the ID of the run ([`run_id`](@ref)), the number of snapshots
[`run!`](@ref) had written in it, the step and the time, then one row per particle. Returns the paths written. [`run!`](@ref) calls it
next to every VTK snapshot when the simulation has particles.
"""
function write_particles(sim::Simulation, path::AbstractString)
    paths = String[]
    for ps in map(_host_set, values(sim.particles))
        fn = string(path, "_", ps.name, ".txt")
        open(fn, "w") do f
            print(f, "#")
            for c in components(ps)
                w = _values_per_particle(getproperty(ps, c))
                if PARTICLE_COMPONENTS[c][1] === :group
                    for gr in 1:w
                        print(f, " ", c, "_", gr)
                    end
                else
                    print(f, " ", c)
                end
            end
            println(f)
            @printf(f, "# run = %s, snapshot = %d, step = %d, time = %.17g\n", _run_point!(sim).id,
                    sim.run.written, sim.step, sim.t)
            for p in 1:length(ps)
                lead = ""
                for c in components(ps)
                    v = getproperty(ps, c)[p]
                    for x in (v isa SVec ? Tuple(v) : (v,))
                        print(f, lead)
                        x isa Integer ? print(f, x) : @printf(f, "%.17g", x)
                        lead = " "
                    end
                end
                println(f)
            end
        end
        push!(paths, fn)
    end
    return paths
end

# --- checkpoints -------------------------------------------------------------

# The first bytes of a checkpoint: a name, and the number of the layout that `save_checkpoint`
# documents. Only this layout is read; a change to it takes the next number.
const _CHECKPOINT_MAGIC = b"HONGHU\x00\x06"
# The last bytes of a checkpoint that says which run wrote it (`_write_runs`).
const _RUNS_MAGIC = b"HONGHURN"
# The first line of that text in a file that no simulation wrote (`quokka_to_checkpoint`), whose
# state the floors of a simulation have not seen.
const _CONVERTED = "converted\n"
# The next line, where the internal energy of Quokka comes before the text.
const _WITH_EINT = "internal energy\n"
# The parameters of the driving's pattern in a file, in order (`_turb_pattern_params`).
const _TURB_PATTERN_KEYS = ("velocity_dispersion", "driving_wavenumber", "t_turb",
                            "updates_per_turnover", "k_min", "k_max", "solenoidal_weight",
                            "spectrum (1 band, 2 paraboloid, 3 power law)", "power_law_exponent",
                            "angles_exponent", "seed")

"""
    save_checkpoint(sim, path) -> String

Write a raw binary checkpoint (grid metadata plus the full conserved state,
ghost cells included) that [`load_checkpoint!`](@ref) can restore. With MHD
the state is the cell-centred `U` and the face-centred field `sim.B`, ghost
faces included. The file extension `.honghu` is added unless the path already
ends in `.honghu`, or in `.h3d`, the extension from the package's old name: a
script that saves to and loads from a fixed `.h3d` path keeps working. The file
is written in the same format either way, format 6.

A checkpoint that another run left at `path` is kept: it is renamed with the ID of that run
([`run_id`](@ref)), `restart.honghu` to `restart_old<run ID>.honghu`, or with a random hash if it holds no ID. One of the same run is
replaced once the new one is complete (it is written as `restart.honghu.part`), so a run that
saves to one name again and again keeps the last. The exception is one that is later than
`sim`, which a copy of the simulation that went further has saved: it is set aside too, with
the ID that both have. Each execution of a
script that does so leaves one checkpoint: delete those you do not need.

| bytes | content |
|:---|:---|
| 8 | the magic `HONGHU\x00\x06` |
| 8 | `sizeof(T)`, the precision |
| 24, 24 | the interior cell counts and the ghost widths, three `Int64` each |
| 24 | `t`, `dt` (`Float64`) and `step` (`Int64`) |
| 8, 16, 8 | flags and counts (`Int64`): radiation, the rows of `U` and `R`, and 1 for MHD plus 2 for a [`DualEnergy`](@ref) |
| 24, 24 | the edges of the box, `xlo` and `xhi`, three `Float64` each |
| 8, ... | turbulence driving (`Int64` flag), and with it the parameters of the pattern (eleven `Float64`), the number of OU phases, the pattern number and the seed (`Int64`), the amplitude factor and the bias (three `Float64` each) and the phases (`Float64`) |
| ... | `U`, then the entropy `p / rho^gamma` with a `DualEnergy`, then `R` with radiation, then `B[1]`, `B[2]`, `B[3]` with MHD, each in native byte order |
| 8 | the number of particle types (`Int64`) |
| per set | its name and its type's name (each an `Int64` length, then the bytes), particle count and component count (`Int64`), then per component its name, kind (0 real, 1 integer, 2 per group) and values per particle, then each component's values |
| ... | only from [`quokka_to_checkpoint`](@ref): Quokka's internal energy density in the interior cells |
| ... | a line of text per run, `<run ID> <snapshots> <step>`: the run that wrote the file, then those it descends from, each with the number of snapshots that `run!` had written and the step when it was left; before them the line `converted` in a file of [`quokka_to_checkpoint`](@ref), `internal energy` if the entry above is there, and `gamma` with Quokka's |
| 8, 8 | the length of that text (`Int64`) and `HONGHURN`; a file written before there were run IDs ends before the text |
"""
function save_checkpoint(sim::Simulation, path::AbstractString)
    return _save_checkpoint_file(path, _run_point!(sim)) do f
        _write_checkpoint_head(f, sim.grid, _clock(sim), sim.dt, sim.step, size(sim.U, 1), size(sim.R, 1),
                               has_radiation(sim), has_mhd(sim), has_dual_energy(sim))
        _write_turbulence(f, sim.turbulence)
        write(f, _host_array(sim.U))
        has_dual_energy(sim) && write(f, _host_array(sim.hw.dual.K))
        has_radiation(sim) && write(f, _host_array(sim.R))
        if has_mhd(sim)
            for d in 1:3
                write(f, _host_array(sim.B.b[d]))
            end
        end
        write(f, Int64(length(sim.particles)))
        for ps in map(_host_set, values(sim.particles))
            _write_name(f, ps.name)
            _write_name(f, nameof(typeof(ps.type)))
            write(f, Int64(length(ps)), Int64(length(components(ps))))
            for c in components(ps)
                _write_name(f, c)
                write(f, Int64(_kind_code(c)), Int64(_values_per_particle(getproperty(ps, c))))
            end
            for c in components(ps)
                write(f, getproperty(ps, c))
            end
        end
        _write_runs(f, vcat(_run_point!(sim), sim.run.history))
    end
end

# Write a checkpoint with `writer(io)` for the run that is at `now`, and return its path. The
# way of every checkpoint to the disk, `quokka_to_checkpoint`'s included: a file of another run
# is set aside, and one of the same run replaced only by a complete one.
function _save_checkpoint_file(writer::F, path::AbstractString, now) where {F}
    fn = endswith(path, ".honghu") || endswith(path, ".h3d") ? String(path) : path * ".honghu"
    target = _link_target(fn)
    # `mv` would remove the folder
    isdir(target) && throw(ArgumentError("cannot save a checkpoint to $fn: it is a folder"))
    # Written under another name first: a run that is killed as it saves over its last checkpoint
    # must not lose that one too.
    part = target * ".part"
    open(writer, part, "w")
    if isfile(target)
        runs = _checkpoint_runs(target)
        p = isempty(runs) ? RunPoint(("", 0, 0)) : first(runs)
        stem, ext = splitext(target)
        p.id == now.id && p.count <= now.count && p.step <= now.step ||
            _set_aside(target, stem, isempty(p.id) ? _new_hash() : p.id, ext)
    end
    mv(part, target; force=true)
    return fn
end

# A checkpoint from its first byte to the edges of the box, for `nu` rows of `U` and `nr` of `R`.
function _write_checkpoint_head(f, g::CartesianGrid{T}, t, dt, step, nu, nr, hasrad, hasmhd,
                                hasdual) where {T}
    write(f, _CHECKPOINT_MAGIC)
    write(f, Int64(sizeof(T)))
    for d in 1:3
        write(f, Int64(g.n[d]))
    end
    for d in 1:3
        write(f, Int64(g.ng[d]))
    end
    write(f, Float64(t), Float64(dt), Int64(step))
    write(f, Int64(hasrad ? 1 : 0))
    write(f, Int64(nu), Int64(nr))
    # bit 0: a magnetic field; bit 1: the entropy of `DualEnergy`
    write(f, Int64(hasmhd + 2 * hasdual))
    for x in (g.xlo..., g.xhi...)
        write(f, Float64(x))
    end
    return nothing
end

# The file a path stands for, through links, whose target need not exist yet: a new file goes
# where the link points, as does the one written before it takes its place.
function _link_target(path::AbstractString)
    for _ in 1:40                                   # the limit of Linux, against a loop of links
        islink(path) || return path
        path = joinpath(dirname(path), readlink(path))
    end
    throw(ArgumentError("$path: too many levels of symbolic links"))
end

# The runs behind a checkpoint, at its end: a reader of the format before finds what it knows
# where it was, and `_checkpoint_runs` finds them without reading the state.
function _write_runs(f, runs; note::String="")
    text = note * join(string(p.id, " ", p.count, " ", p.step, "\n") for p in runs)
    write(f, text, Int64(sizeof(text)), _RUNS_MAGIC)
end

function _checkpoint_runs(path::AbstractString)
    runs = RunPoint[]
    for line in split(_runs_text(path), '\n'; keepempty=false)
        m = match(r"^(\S*) (\d+) (\d+)$", line)
        m !== nothing && (isempty(m[1]) || occursin(_RUN_ID, m[1])) || continue
        push!(runs, RunPoint((m[1], something(tryparse(Int, m[2]), 0), something(tryparse(Int, m[3]), 0))))
    end
    return runs
end

function _runs_text(path::AbstractString)
    return open(path) do f
        size = filesize(f)
        size >= 16 || return ""
        seek(f, size - 16)
        n = read(f, Int64)
        read(f, 8) == _RUNS_MAGIC && 0 <= n <= size - 16 || return ""
        seek(f, size - 16 - n)
        return String(read(f, n))
    end
end

# What fixes the modes, the pattern's interval and the OU variance. The state in a file
# means nothing with others: `step` counts intervals of the file's length, so with a
# longer one no pattern would be due until the run had caught up. The seed matters to the
# modes of a power law alone; the sequence itself goes on from the file.
function _turb_pattern_params(d::TurbulenceDriver)
    p = d.params
    pl = p.spectrum === :power_law
    return (p.velocity_dispersion, p.driving_wavenumber, d.t_turb, Float64(p.updates_per_turnover),
            p.wavenumbers..., p.solenoidal_weight,
            Float64(findfirst(==(p.spectrum), (:band, :paraboloid, :power_law))),
            pl ? p.power_law_exponent : 0.0, pl ? p.angles_exponent : 0.0, pl ? Float64(p.seed) : 0.0)
end

_write_turbulence(f, ::Nothing) = write(f, Int64(0))
function _write_turbulence(f, d::TurbulenceDriver)
    write(f, Int64(1), collect(_turb_pattern_params(d)))
    write(f, Int64(length(d.ou)), Int64(d.step), Int64(d.seed))
    write(f, collect(d.amplitude), collect(d.bias), d.ou)
    return nothing
end

# The driver's state from a checkpoint, as a function that sets it, so that it is
# set only once every check has passed.
function _read_turbulence(f, sim)
    has = read(f, Int64) == 1
    d = sim.turbulence
    has == (d !== nothing) ||
        error(has ? "checkpoint holds turbulence driving, the simulation has none" :
              "checkpoint holds no turbulence driving, the simulation has it")
    has || return () -> nothing
    old, new = read!(f, zeros(length(_TURB_PATTERN_KEYS))), _turb_pattern_params(d)
    for (key, o, n) in zip(_TURB_PATTERN_KEYS, old, new)
        o == n || error("checkpoint turbulence driving has $key = $o, the simulation's is $n: " *
                        "a restart continues the pattern of the file")
    end
    nou, step, seed = Int(read(f, Int64)), Int(read(f, Int64)), Int(read(f, Int64))
    nou == length(d.ou) ||
        error("checkpoint turbulence driving has $nou OU phases, the simulation's $(length(d.ou))")
    amp, bias, ou = read!(f, zeros(3)), read!(f, zeros(3)), read!(f, zeros(nou))
    return function ()
        copyto!(d.ou, ou)
        d.step, d.seed = step, seed
        d.amplitude, d.bias = Tuple(amp), Tuple(bias)
        _decompose!(d)
        d.valid = false   # the pattern is evaluated again, to the bit, at the next call
        return nothing
    end
end

_write_name(f, s::Symbol) = (b = codeunits(String(s)); write(f, Int64(length(b))); write(f, b))
_read_name(f) = Symbol(String(read(f, Int(read(f, Int64)))))
_kind_code(c::Symbol) = (k = PARTICLE_COMPONENTS[c][1]; k === :real ? 0 : k === :int ? 1 : 2)
_values_per_particle(::AbstractVector{T}) where {T} = 1
_values_per_particle(::AbstractVector{SVec{N,T}}) where {N,T} = N

# `read!(f, A)`, through the host for an array on a device.
_read_array!(f, A::Array) = read!(f, A)
_read_array!(f, A::AbstractArray) = copyto!(A, read!(f, Array{eltype(A)}(undef, size(A))))

# Whether `lo` and `hi`, read from a checkpoint, are the edges of the grid's box, to the
# round-off of the edges themselves: a setup may compute them in another order.
function _same_box(g::CartesianGrid{T}, lo, hi) where {T}
    return all(1:3) do d
        tol = 8 * eps(max(abs(g.xlo[d]), abs(g.xhi[d])))
        abs(T(lo[d]) - g.xlo[d]) <= tol && abs(T(hi[d]) - g.xhi[d]) <= tol
    end
end

# The particle header of a checkpoint, checked against the simulation's types,
# skipping the values: returns the particle count of each type, or throws.
function _read_particle_header(f, sim)
    nt = Int(read(f, Int64))
    nt == length(sim.particles) ||
        error("checkpoint has $nt particle types, the simulation has $(length(sim.particles))")
    counts = Int[]
    for ps in values(sim.particles)
        name = _read_name(f)
        name == ps.name ||
            error("checkpoint particle set :$name where the simulation has :$(ps.name)")
        tn = _read_name(f)
        tn == nameof(typeof(ps.type)) ||
            error("checkpoint particle set :$name holds $tn particles, the simulation's " *
                  "$(nameof(typeof(ps.type)))")
        np, nc = Int(read(f, Int64)), Int(read(f, Int64))
        comps = components(ps)
        nc == length(comps) ||
            error("checkpoint particle type :$name has $nc components, the simulation's $(length(comps))")
        for c in comps
            cn, kind, w = _read_name(f), Int(read(f, Int64)), Int(read(f, Int64))
            (cn == c && kind == _kind_code(c) && w == _values_per_particle(getproperty(ps, c))) ||
                error("checkpoint particle type :$name has component :$cn (kind $kind, width $w) " *
                      "where the simulation has :$c")
        end
        push!(counts, np)
        skip(f, np * sum(c -> sizeof(eltype(getproperty(ps, c))), comps; init=0))
    end
    return counts
end

# Read the particles of a checkpoint, whose header `_read_particle_header` has
# already checked: each component resized to its count and read.
function _read_particles!(f, sim, counts)
    read(f, Int64)
    for (ps, np) in zip(values(sim.particles), counts)
        _read_name(f)
        _read_name(f)
        read(f, Int64)
        for _ in 1:Int(read(f, Int64))
            _read_name(f)
            read(f, Int64)
            read(f, Int64)
        end
        _edit_on_host!(ps) do hps
            for c in components(hps)
                v = getproperty(hps, c)
                resize!(v, np)
                read!(f, v)
            end
        end
    end
end

"""
    load_checkpoint!(sim, path) -> sim

Restore a simulation from a checkpoint written by [`save_checkpoint`](@ref).
The grid (its cell counts, ghost widths and, to round-off, the edges of its box),
floating-point precision, presence of radiation, of a magnetic field and of a
[`DualEnergy`](@ref), and the number of gas and radiation variables (hence of mass scalars) must
match those of `sim`, or it throws before touching `sim.t`, `sim.dt`, `sim.step` or the
state. The threshold of the `DualEnergy` is not in the file.

The simulation becomes a new run, with an ID of its own ([`run_id`](@ref)), that descends from
the one that wrote the file: [`run!`](@ref) goes on after the snapshots of that run up to the
checkpoint, and sets later ones aside.

Only the current format, 6, is read: a file written by an earlier Honghu is refused, and
can be continued only with the version that wrote it.

The state is restored to the bit, but for a file of [`quokka_to_checkpoint`](@ref), to which the
floors of `sim` are applied, and which sets the entropy of a `DualEnergy` from Quokka's
internal energy.

With a Boris correction the extra inertia is not stored, so `field(sim, :gamma_A)` is NaN
until the next step. With particles the types must match by name and by components, in
order. With turbulence driving the driver's state is restored (its random sequence,
pattern number, amplitude and bias), so the restarted run repeats an uninterrupted one
to the bit. The parameters that fix the pattern (the target dispersion, the wavenumbers, the
spectrum, the solenoidal weight, `updates_per_turnover`, the box length) must be the
file's; `auto_amplitude`, `dispersion_weighting`, `remove_mean_flow` and `stop_time` may
change. A file with driving does not load into a simulation without it, or the reverse.
"""
function load_checkpoint!(sim::Simulation{T}, path::AbstractString) where {T}
    g = sim.grid
    note = _runs_text(path)
    converted = startswith(note, _CONVERTED)
    open(path, "r") do f
        magic = read(f, length(_CHECKPOINT_MAGIC))
        if magic != _CHECKPOINT_MAGIC
            # an earlier format, or one from when the package was called Hydro3D
            length(magic) == 8 && magic[1:7] in (b"HONGHU\x00", b"HYDRO3D") &&
                error("$path is a checkpoint of another format than the one this version of " *
                      "Honghu reads, format $(Int(_CHECKPOINT_MAGIC[end])): load it with the " *
                      "version that wrote it")
            error("$path is not a Honghu checkpoint")
        end
        read(f, Int64) == sizeof(T) || error("checkpoint precision does not match the simulation")
        for d in 1:3
            read(f, Int64) == g.n[d] || error("checkpoint grid size does not match the simulation")
        end
        for d in 1:3
            read(f, Int64) == g.ng[d] || error("checkpoint ghost width does not match the simulation")
        end
        # Locals until every check has passed, so that a refused file leaves the clock as it
        # was along with the state.
        t = read(f, Float64)
        dt = T(read(f, Float64))
        step = Int(read(f, Int64))
        hasrad = read(f, Int64) == 1
        hasrad == has_radiation(sim) ||
            error("checkpoint radiation setting does not match the simulation")
        nu, nr = read(f, Int64), read(f, Int64)
        flags = read(f, Int64)
        hasmhd, hasdual = isodd(flags), flags & 2 != 0
        hasdual == has_dual_energy(sim) || converted ||       # it gets its entropy below
            error(hasdual ? "checkpoint holds the entropy of a DualEnergy, the simulation has none" :
                  "checkpoint holds no entropy, the simulation has a DualEnergy")
        nu == size(sim.U, 1) ||
            error("checkpoint has $nu hydro variables, the simulation has $(size(sim.U, 1))")
        nr == size(sim.R, 1) ||
            error("checkpoint has $nr radiation variables, the simulation has $(size(sim.R, 1))")
        hasmhd == has_mhd(sim) ||
            error(hasmhd ? "checkpoint holds a magnetic field, the simulation has mhd = false" :
                  "checkpoint holds no magnetic field, the simulation has mhd = true")
        lo = ntuple(_ -> read(f, Float64), 3)
        hi = ntuple(_ -> read(f, Float64), 3)
        _same_box(g, lo, hi) ||
            error("checkpoint domain, $lo to $hi, does not match the simulation's, " *
                  "$(g.xlo) to $(g.xhi)")
        set_turbulence! = _read_turbulence(f, sim)
        # The particle header follows the grid data: check it before reading anything.
        start = position(f)
        skip(f, sizeof(sim.U) + (hasdual ? sizeof(sim.hw.dual.K) : 0) + (hasrad ? sizeof(sim.R) : 0) +
                (hasmhd ? sum(d -> sizeof(sim.B.b[d]), 1:3) : 0))
        counts = _read_particle_header(f, sim)
        seek(f, start)
        _read_array!(f, sim.U)
        hasdual && _read_array!(f, sim.hw.dual.K)
        hasrad && _read_array!(f, sim.R)
        if hasmhd
            for d in 1:3
                _read_array!(f, sim.B.b[d])
            end
        end
        _read_particles!(f, sim, counts)
        m = converted ? match(r"^gamma (\S+)$"m, note) : nothing
        m === nothing || _check_gamma(sim, parse(Float64, m[1]))
        converted && has_dual_energy(sim) &&
            set_entropy!(sim, startswith(note, _CONVERTED * _WITH_EINT) ? read!(f, Array{T,3}(undef, g.n)) : nothing)
        set_turbulence!()
        sim.dt, sim.step = dt, step
        _set_clock!(sim, t)
    end
    # Another run, even if `sim` has run before: what it wrote since is not the past of this state.
    runs = _checkpoint_runs(path)
    sim.run.id, sim.run.written, sim.run.step = _new_run_id(), 0, 0
    sim.run.history = isempty(runs) ? [RunPoint(("", typemax(Int), sim.step))] : runs
    if converted
        _fill_gas_ghosts!(sim, sim.U, sim.t)
        enforce_state!(sim)
    else
        _admit_state!(sim)
    end
    # a checkpoint holds no Boris inertia: it is set from the state at the start of each step, so
    # until the next step `gamma_A` and the Boris energy are unknown, and NaN says so
    has_boris(sim) && fill!(sim.mw.rhoA, T(NaN))
    return sim
end
