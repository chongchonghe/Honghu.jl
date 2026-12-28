# Reading Quokka's output: a checkpoint or a plotfile, the whole domain or a
# cuboid of it, into a Honghu state, and writing that as a Honghu checkpoint to
# restart from.
#
# Both are AMReX MultiFab directories: a text `Header`, and per level a VisMF
# header `Level_0/Cell_H` that lists the boxes and where each box's FAB sits in
# the binary `Cell_D_*` files. A FAB is a one-line text header, then the values,
# component by component, each in Fortran order (x fastest). The reader seeks to
# the boxes that meet the cuboid and reads only the z-planes and components it
# needs, so a small cuboid of an 8 GB checkpoint costs a few reads. It is written
# by hand, as the VTK writer is, so that the package keeps no dependencies.
#
# A checkpoint holds the conserved state in Quokka's fixed order (density, the
# three momenta, total energy, the auxiliary internal energy, the scalars) and
# no names and no geometry; a plotfile names its fields and gives the geometry.

"""
    QuokkaSnapshot{T}

The gas state of a cuboid of a Quokka checkpoint or plotfile, in Honghu's layout:
what [`read_quokka`](@ref) returns and [`load_quokka!`](@ref) and
[`quokka_to_checkpoint`](@ref) write into a simulation or a file.

Fields:

  - `U` : the conserved state of the interior cells, `(NHYDRO + nscalars, nx, ny, nz)`:
    density, momentum, total energy, then the conserved scalar densities `rho X_s`
  - `eint` : Quokka's internal energy density, `(nx, ny, nz)`, for the entropy of a
    [`DualEnergy`](@ref); `nothing` from a plotfile without `gasInternalEnergy`, and
    when [`read_quokka`](@ref) leaves it out
  - `n`, `xlo`, `xhi` : the cuboid's cell counts and physical extent, the
    `n`, `xlo` and `xhi` of the `Simulation` to load it into
  - `cell_lo` : the cuboid's first cell in the Quokka domain, counted from 1
    (AMReX's index plus 1)
  - `domain_n`, `domain_xlo`, `domain_xhi` : the whole Quokka domain
  - `t`, `dt`, `step` : Quokka's time, last time step (0 from a plotfile, which
    does not store it) and step number
  - `nscalars` : the number of passive scalars, Quokka's `scalar_0`, `scalar_1`, ...
  - `gamma` : the adiabatic index of the Quokka run, or `nothing` if its `metadata.yaml`
    does not say
  - `kind` : `:checkpoint` or `:plotfile`; `path` : the directory read
"""
struct QuokkaSnapshot{T}
    U::Array{T,4}
    eint::Union{Nothing,Array{T,3}}
    n::NTuple{3,Int}
    xlo::NTuple{3,Float64}
    xhi::NTuple{3,Float64}
    cell_lo::NTuple{3,Int}
    domain_n::NTuple{3,Int}
    domain_xlo::NTuple{3,Float64}
    domain_xhi::NTuple{3,Float64}
    t::Float64
    dt::Float64
    step::Int
    nscalars::Int
    gamma::Union{Nothing,Float64}
    kind::Symbol
    path::String
end

function Base.show(io::IO, s::QuokkaSnapshot)
    print(io, "QuokkaSnapshot(", s.kind, " ", basename(rstrip(s.path, '/')), ", cells ",
          join(s.cell_lo, ":"), " + ", join(s.n, "×"), " of ", join(s.domain_n, "×"),
          ", t = ", s.t, ", step ", s.step, ", ", s.nscalars, " scalars",
          s.gamma === nothing ? "" : ", gamma = $(s.gamma)", ")")
end

# --- the headers --------------------------------------------------------------

# `(lo) (hi) (type)` of an AMReX box, 0-based and inclusive.
function _parse_box(s::AbstractString)
    m = match(r"\(\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", s)
    m === nothing && error("cannot read an AMReX box from \"$s\"")
    v = parse.(Int, m.captures)
    return (v[1], v[2], v[3]), (v[4], v[5], v[6])
end

_floats(line) = parse.(Float64, split(strip(line)))

# The top-level `Header` of a plotfile or a checkpoint.
function _quokka_header(dir)
    hf = joinpath(dir, "Header")
    isfile(hf) || throw(ArgumentError("$dir is not an AMReX plotfile or checkpoint: no Header"))
    lines = readlines(hf)
    if startswith(lines[1], "Checkpoint file for QuokkaCode")
        finest = parse(Int, strip(lines[2]))
        step = parse(Int, split(lines[3])[1])
        dt = _floats(lines[4])[1]
        t = _floats(lines[5])[1]
        return (; kind=:checkpoint, names=String[], prob_lo=nothing, prob_hi=nothing,
                t, dt, step, finest)
    elseif startswith(lines[1], "HyperCLaw")
        ncomp = parse(Int, strip(lines[2]))
        names = String[strip(l) for l in lines[3:2+ncomp]]
        i = 3 + ncomp
        dim = parse(Int, strip(lines[i]))
        dim == 3 || throw(ArgumentError("$dir is a $(dim)D plotfile; only 3D is read"))
        t = parse(Float64, strip(lines[i+1]))
        finest = parse(Int, strip(lines[i+2]))
        prob_lo = NTuple{3,Float64}(_floats(lines[i+3]))
        prob_hi = NTuple{3,Float64}(_floats(lines[i+4]))
        # then the refinement ratios (an empty line with one level), the domain
        # boxes, and the steps of each level
        step = parse(Int, split(lines[i+7])[1])
        return (; kind=:plotfile, names, prob_lo, prob_hi, t, dt=0.0, step, finest)
    end
    throw(ArgumentError("$dir: unrecognised Header \"$(lines[1])\"; expected a Quokka checkpoint or an AMReX plotfile"))
end

# The VisMF header of level 0: the component count, the valid boxes, and the file
# and byte offset of each box's FAB.
function _vismf_header(dir)
    hf = joinpath(dir, "Level_0", "Cell_H")
    isfile(hf) || throw(ArgumentError("$dir has no Level_0/Cell_H"))
    lines = readlines(hf)
    ncomp = parse(Int, strip(lines[3]))
    nbox = parse(Int, split(strip(lines[5])[2:end])[1])     # "(32 0"
    boxes = [_parse_box(lines[5+b]) for b in 1:nbox]
    i = findfirst(l -> startswith(l, "FabOnDisk:"), lines)
    i === nothing && error("$hf lists no FabOnDisk")
    fabs = map(1:nbox) do b
        _, file, off = split(lines[i+b-1])
        (joinpath(dir, "Level_0", file), parse(Int, off))
    end
    return (; ncomp, boxes, fabs)
end

# What Quokka writes beside the data on the run's physics, as text; empty if there is none.
_quokka_metadata(dir) = (f = joinpath(dir, "metadata.yaml"); isfile(f) ? read(f, String) : "")

# The adiabatic index there. An isothermal run is refused: Quokka does not evolve its energies.
function _quokka_gamma(dir, meta)
    m = match(r"^\s+gamma:\s*(\S+)"m, meta)
    gamma = m === nothing ? nothing : tryparse(Float64, m[1])
    gamma == 1 && throw(ArgumentError(
        "$dir is of an isothermal run (gamma = 1), whose energies Quokka does not evolve: it is not read"))
    gamma === nothing && @warn "$dir does not say its gamma, which Quokka writes since December 2026: give " *
                               "the simulation that of the run, and do not use this if it was isothermal (gamma = 1)"
    return gamma
end

# The parts of an inputs file: a comment, a continued line, the end of a line, a sign, a word,
# which may have quoted parts.
const _INPUTS_TOKEN = r"#[^\n]*|\\\r?\n|\n|[=\[\],]|(?:\"[^\"\n]*\"|[^\s=\[\],\"\\#])+"
# The comments that AMReX takes for a condition.
const _INPUTS_CONDITION = r"^#\s*((el)?if\s+\(?\s*AMREX_SPACEDIM|ifn?def\s+\w+\s*$|else\s*$|endif\s*$)"

# The parameters of a Quokka inputs file by their full names, as AMReX's ParmParse takes them:
# `name = a b c` or `name = [a, b, c]`, several on a line or one over several lines, a TOML
# `[table]` before the names in it, and the last of several values. What it does not follow, it
# names in a warning: a file included, an `#if` and its branches, `ParmParse.unset`, and a
# bracketed line that is no table.
function _inputs_table(path::String)
    table, prefix, name, skipped = Dict{String,Vector{String}}(), "", "", String[]
    # a regex stops at a byte that is not UTF-8, as in an old comment
    text = replace(read(path, String), !isvalid => '?')
    tokens = String[m.match for m in eachmatch(_INPUTS_TOKEN, text)]
    newline, depth, last = true, 0, ""      # at the start of a line; brackets open; the token before
    q = 1
    while q <= length(tokens)
        token = tokens[q]
        if token == "\n"
            newline = true
        elseif token[1] == '#'
            newline && occursin(_INPUTS_CONDITION, token) && push!(skipped, token)
        elseif token[1] == '\\'
            # the line goes on
        elseif token == "[" && newline && depth == 0 && last != "="      # a table, not a value
            line = String[]
            while q < length(tokens) && tokens[q+1] != "\n"
                q += 1
                tokens[q][1] == '#' || push!(line, tokens[q])
            end
            if length(line) == 2 && line[2] == "]" && line[1] != "]"
                prefix = replace(line[1], '"' => "") * "."
            else
                prefix = "[?]."         # the names below are not those of the table before
                push!(skipped, "[" * join(line, " "))
            end
            name, last = "", "]"
        else
            newline = false
            if token == "[" || token == "]"
                depth = max(0, depth + (token == "[" ? 1 : -1))
            elseif token != "=" && token != ","
                if q < length(tokens) && tokens[q+1] == "="
                    name, depth = prefix * replace(token, '"' => ""), 0
                    table[name] = String[]
                    token in ("FILE", "ParmParse.unset") && push!(skipped, "$token = $(get(tokens, q + 2, ""))")
                elseif !isempty(name)
                    push!(table[name], replace(token, '"' => ""))
                end
            end
            last = token
        end
        q += 1
    end
    isempty(skipped) || @warn "$path has lines that are not followed, so check the box and " *
                              "hydro.use_dual_energy: $(join(skipped, "; "))"
    return table
end

function _inputs_geometry(table::Dict{String,Vector{String}}, path::String)
    lo, hi = map(("geometry.prob_lo", "geometry.prob_hi")) do key
        haskey(table, key) || error("$path has no $key: pass xlo and xhi")
        v = tryparse.(Float64, table[key])
        length(v) == 3 && all(!isnothing, v) ||
            error("$path: $key = $(join(table[key], " ")) is not three numbers: pass xlo and xhi")
        (v[1], v[2], v[3])
    end
    return lo, hi
end

# Whether the inputs switch Quokka's dual energy off (on by default). The internal energy in the
# output of such a run was never matched to the total energy, and lacks the heat of shocks.
# Quokka takes 1 as on, and ParmParse reads `true` as 1.
function _inputs_no_dual_energy(table)
    v = lowercase(join(get(table, "hydro.use_dual_energy", ["1"]), " "))
    return !(v in ("true", "t") || tryparse(Float64, v) == 1)
end

# --- the cuboid ---------------------------------------------------------------

# Three numbers from one, a vector or a tuple. Of any type: the arguments of `read_quokka` come in
# many, and compiling the reader for each would take longer than reading.
function _three(@nospecialize(v))
    v isa Number && return Any[v, v, v]
    length(v) == 3 || throw(ArgumentError("expected three values, got $(length(v))"))
    return Any[v[1], v[2], v[3]]
end
_triple(::Type{S}, v::Vector{Any}) where {S} = (S(v[1])::S, S(v[2])::S, S(v[3])::S)

# Three values of an argument, and whether they are cells or coordinates, by type: integers are
# cell indices, floats coordinates.
function _spec(@nospecialize(v), name)
    x = _three(v)
    all(a -> a isa Integer, x) && return true, _triple(Float64, x)
    all(a -> a isa AbstractFloat, x) && return false, _triple(Float64, x)
    throw(ArgumentError("$name = $v mixes integers (cell indices) and floats " *
                        "(coordinates); give all three the same way"))
end

# The cuboid as its first cell (from 1) and cell counts, in a domain of `N` cells
# from `xlo` with spacing `dx`.
function _quokka_region(N::NTuple{3,Int}, xlo::NTuple{3,Float64}, dx::NTuple{3,Float64},
                        @nospecialize(corner), @nospecialize(center), @nospecialize(box_size))
    corner !== nothing && center !== nothing &&
        throw(ArgumentError("give corner or center, not both"))
    center !== nothing && box_size === nothing &&
        throw(ArgumentError("center needs a box_size"))
    n = N
    if box_size !== nothing
        cells, b = _spec(box_size, "box_size")
        n = round.(Int, cells ? b : b ./ dx)
        all(>=(1), n) || throw(ArgumentError("box_size = $box_size is less than one cell"))
    end
    lo = (1, 1, 1)
    if corner !== nothing
        cells, c = _spec(corner, "corner")
        lo = cells ? round.(Int, c) : round.(Int, (c .- xlo) ./ dx) .+ 1
    elseif center !== nothing
        cells, c = _spec(center, "center")
        lo = cells ? round.(Int, c) .- n .÷ 2 : round.(Int, (c .- xlo) ./ dx .- n ./ 2) .+ 1
    end
    box_size === nothing && (n = N .- lo .+ 1)
    for d in 1:3
        (1 <= lo[d] <= N[d] && lo[d] + n[d] - 1 <= N[d]) || throw(ArgumentError(
            "the cuboid of cells $(lo) + $(n) leaves the domain of $(N) cells along " *
            "direction $d (cells counted from 1)"))
    end
    return lo, n
end

# --- the data -----------------------------------------------------------------

# One FAB's text header: the bytes per value, whether they are big-endian, and the
# box the data cover (ghost cells included, if the file has them).
function _fab_header(io)
    line = readline(io)
    m = match(r"^FAB \(\((\d+), \(([\d ]+)\)\),\((\d+), \(([\d ]+)\)\)\)(.*)$", line)
    m === nothing && error("cannot read the FAB header \"$line\"")
    nbytes = parse(Int, m.captures[3])
    order = parse.(Int, split(m.captures[4]))
    lo, hi = _parse_box(m.captures[5])
    return nbytes, order[1] == 1 && nbytes > 1, lo, hi
end

# The boxes read at once, which bounds the open files: Quokka may write one per MPI process.
const _READ_BATCH = 256

# Read the cuboid `[rlo, rhi]` (0-based, inclusive): component `comps[r]` into row `r` of `U`, and
# `ceint`, unless `nothing`, into `e`. Each thread takes a run of boxes and has a handle of its
# own on every file of them. This thread opens them all: on one of Setonix's file systems an
# `open` in several threads, even one after the other, stalls for 5 s, where the reads do not.
function _read_boxes!(U, e, v, rlo, rhi, comps::Vector{Int}, ceint::Union{Nothing,Int},
                      batch_size::Int=_READ_BATCH)
    met = [b for b in eachindex(v.boxes) if all(max.(v.boxes[b][1], rlo) .<= min.(v.boxes[b][2], rhi))]
    sort!(met; by=b -> v.fabs[b])
    for first in 1:batch_size:length(met)
        batch = met[first:min(first + batch_size - 1, length(met))]
        nt = min(Threads.nthreads(), length(batch))
        runs = [batch[1+(c-1)*length(batch)÷nt:c*length(batch)÷nt] for c in 1:nt]
        handles = [Dict{String,IOStream}() for _ in runs]
        try
            for (run, files) in zip(runs, handles), b in run
                get!(() -> open(v.fabs[b][1]), files, v.fabs[b][1])
            end
            Threads.@threads for c in eachindex(runs)
                _read_run!(U, e, runs[c], handles[c], v.fabs, v.boxes, rlo, rhi, comps, ceint)
            end
        finally
            foreach(files -> foreach(close, values(files)), handles)
        end
    end
    return nothing
end

function _read_run!(U, e, run, files, fabs, boxes, rlo, rhi, comps, ceint)
    for b in run
        file, offset = fabs[b]
        _read_fab!(U, files[file], file, offset, boxes[b], rlo, rhi, comps)
        ceint === nothing || _read_fab!(e, files[file], file, offset, boxes[b], rlo, rhi, [ceint])
    end
    return nothing
end

# The part of one FAB, at `offset` of `io`, inside the cuboid.
function _read_fab!(U::Array{T,4}, io, file, offset, box, rlo, rhi, comps) where {T}
    ilo, ihi = max.(box[1], rlo), min.(box[2], rhi)
    seek(io, offset)
    nbytes, bigend, flo, fhi = _fab_header(io)
    nbytes in (4, 8) || error("$file: values of $nbytes bytes")
    _read_values!(U, io, nbytes == 8 ? Float64 : Float32, bigend == (ENDIAN_BOM == 0x04030201),
                  position(io), flo, fhi, ilo, ihi, rlo, comps)
    return nothing
end

function _read_values!(U::Array{T,4}, io, ::Type{F}, swap, start, flo, fhi, ilo, ihi, rlo, comps) where {T,F}
    fn = fhi .- flo .+ 1
    plane = fn[1] * fn[2]
    nk = ihi[3] - ilo[3] + 1
    buf = Array{F,3}(undef, fn[1], fn[2], nk)
    for (r, c) in enumerate(comps)
        seek(io, start + (c * plane * fn[3] + (ilo[3] - flo[3]) * plane) * sizeof(F))
        read!(io, buf)
        for kk in 1:nk, j in ilo[2]:ihi[2], i in ilo[1]:ihi[1]
            x = buf[i-flo[1]+1, j-flo[2]+1, kk]
            swap && (x = bswap(x))
            U[r, i-rlo[1]+1, j-rlo[2]+1, ilo[3]-rlo[3]+kk] = T(x)
        end
    end
    return nothing
end

# The file's component (0-based) behind each row of Honghu's state, the number
# of scalars, and the component of the internal energy or `nothing`. A variable that would be lost or mistaken for another is an error, or, where the
# file cannot tell, a warning.
function _quokka_components(kind::Symbol, names::Vector{String}, ncomp::Int, dir::String,
                            @nospecialize(nscalars))
    if kind === :checkpoint
        isfile(joinpath(dir, "Level_0", "Face_x_H")) && throw(ArgumentError(
            "$dir holds a face-centred magnetic field, which is not read"))
        # Quokka writes the radiation constants for a run with radiation only
        occursin(r"^\s+a_rad:"m, _quokka_metadata(dir)) && throw(ArgumentError(
            "$dir holds radiation, which is not read"))
        # density, three momenta, total energy, the auxiliary internal energy, scalars
        extra = ncomp - 6
        extra >= 0 || error("$dir has $ncomp components, fewer than Quokka's 6 hydro variables")
        # a group of dust or radiation has four variables or more
        nscalars === nothing && extra >= 4 && throw(ArgumentError(
            "$dir has $extra components after the 6 hydro variables, and a checkpoint does " *
            "not say whether they are scalars or dust: pass nscalars = $extra if all are scalars"))
        ns = nscalars === nothing ? extra : Int(nscalars)
        ns == extra || throw(ArgumentError(
            "$dir has $extra components after the 6 hydro variables, not $ns scalars: a " *
            "checkpoint with other variables is not read"))
        return [0:4; 6:5+ns], ns, 5
    end
    # Quokka's own names (`defineComponentNames`; without the group in files of before October
    # 2023), in full: a derived field may be a `radial_velocity`
    bad = filter(contains(r"^(radEnergy|dustDensity|dustNumberDensity|[xyz]-(RadFlux|DustMomentum|BField))(-Group\d+)?$"), names)
    isempty(bad) || throw(ArgumentError(
        "$dir has radiation, dust or a magnetic field ($(join(bad, ", "))), which are not read"))
    ns = count(contains(r"^scalar_\d+$"), names)
    nscalars === nothing || nscalars == ns || throw(ArgumentError(
        "$dir has $ns scalars, not nscalars = $nscalars"))
    want = ["gasDensity"; "x-GasMomentum"; "y-GasMomentum"; "z-GasMomentum"; "gasEnergy";
            ["scalar_$q" for q in 0:ns-1]]
    absent = setdiff(want, names)
    isempty(absent) || throw(ArgumentError("$dir has no field $(join(absent, ", "))"))
    # a problem may give its scalars names of its own
    left = setdiff(names, want, ("gasInternalEnergy", "temperature", "gpot"))
    isempty(left) || @warn "$dir has fields that are not read: $(join(left, ", "))"
    e = findfirst(==("gasInternalEnergy"), names)
    e === nothing && @warn "$dir has no internal energy (gasInternalEnergy): it is taken as the " *
                           "total less the kinetic energy, so the temperature can be wrong in " *
                           "cold, fast-moving gas. A checkpoint of the run has it."
    return Int[findfirst(==(w), names) - 1 for w in want], ns, e === nothing ? nothing : e - 1
end

"""
    read_quokka(path; corner = nothing, center = nothing, box_size = nothing,
                xlo = nothing, xhi = nothing, inputs = nothing,
                nscalars = nothing, internal_energy = nothing, T = Float64) -> QuokkaSnapshot

Read the gas state of a Quokka checkpoint (`chk*`) or plotfile (`plt*`), the
whole domain by default or a cuboid of it, as a [`QuokkaSnapshot`](@ref) in
Honghu's variables: density, momentum, total energy, and the conserved scalar
densities of Quokka's `scalar_0`, `scalar_1`, ... as scalars 1, 2, ....

The cuboid is `corner` (its lowest cell) or `center`, and `box_size`. Each takes
three values, or one for all three directions, and integers and floats mean
different things:

  - **integers are cells**, counted from 1 as in Julia: AMReX's cell index `i` is
    Honghu's `i + 1`. `box_size = 64` is 64 cells a side.
  - **floats are coordinates** in the units of the Quokka run (cgs for most
    astrophysical runs, so `pc = Honghu.CGS.parsec` converts), absolute rather
    than from the domain's corner: `corner = [0.0, 0.0, -100pc]`. A size is
    rounded to whole cells, and refused if that is none, and so is the same number of cells wherever
    the cuboid is; its corner then goes to the nearest cell face. An edge can
    therefore be up to a cell from the one asked for. The snapshot's `xlo` and
    `xhi` give the cuboid read.

`corner` defaults to the domain's lowest cell and `box_size` to the rest of the
domain. `center` needs a `box_size`; the cuboid is centred on it, an even number
of cells placing the centre cell just above the middle. A cuboid outside the
domain is an error: it does not wrap around periodic boundaries.

```julia
using Honghu
pc = Honghu.CGS.parsec
read_quokka("run1/chk0766219"; inputs = "TallBoxSf.in")          # the whole box
read_quokka("run1/plt0766219"; corner = [1, 1, 961], box_size = [256, 256, 128])
read_quokka("run1/plt0766219"; center = [500pc, 500pc, 0.0], box_size = 200pc)
read_quokka("run1/plt0766219"; center = star_position, box_size = 32)  # 32³ cells around a star
```

A checkpoint stores no geometry: give `xlo` and `xhi` (Quokka's
`geometry.prob_lo` and `prob_hi`), or `inputs`, the path of the run's inputs
file, which holds them. A plotfile carries its own, which `xlo` and `xhi` override.

Quokka's dual-energy scheme evolves the internal energy, Honghu's
[`DualEnergy`](@ref) an entropy. The snapshot keeps the internal energy, and loading
it into a simulation with `DualEnergy` computes the entropy from it. A checkpoint
always holds it. A plotfile may not (`gasInternalEnergy`): the total less the kinetic
energy then stands in, with a warning. That difference carries the round-off of the
total energy, a relative error of about `1e-16 M^2` at Mach `M` in double precision, and
`1e-7 M^2` if the file or `T` is in single.

A run with `hydro.use_dual_energy = 0` never matches its internal energy to the total,
so it lacks the heat of shocks and viscosity. The output does not say so: pass
the run's `inputs`, for a plotfile too, and the internal energy is left out, with a warning.
A switch on Quokka's command line, or in a file that the inputs include, is not seen: pass
`internal_energy = false`. `true` keeps the internal energy whatever the inputs say.

What is not read:

  - derived plotfile fields (`temperature`, `gpot`, ...); one that is none of Quokka's
    own is named in a warning, since a problem may rename its scalars;
  - levels above 0 of an AMR run, with a warning: AMReX averages the fine levels
    down onto level 0, so level 0 is the whole state at its resolution;
  - particles, with a warning.

Radiation, dust, magnetic fields and isothermal runs (gamma = 1, whose energies Quokka does
not evolve) are refused. Quokka writes `gamma` since December 2026; without it a warning
says that an isothermal run cannot be told. A checkpoint does not name its
components; it is read as Quokka's hydro layout, density, three momenta, total
and internal energy, then scalars. Four or more variables after the first six may
also be dust, so `nscalars`, their number, is then required.
"""
read_quokka(path::AbstractString; corner=nothing, center=nothing, box_size=nothing,
            xlo=nothing, xhi=nothing, inputs=nothing, nscalars=nothing,
            internal_energy::Union{Nothing,Bool}=nothing, T::Type{<:AbstractFloat}=Float64) =
    _read_quokka(T, String(path), corner, center, box_size, xlo, xhi,
                 inputs, nscalars, internal_energy)

@noinline function _read_quokka(::Type{T}, dir::String, @nospecialize(corner), @nospecialize(center),
                               @nospecialize(box_size), @nospecialize(xlo), @nospecialize(xhi),
                               @nospecialize(inputs), @nospecialize(nscalars),
                               @nospecialize(internal_energy)) where {T}
    h = _quokka_header(dir)
    v = _vismf_header(dir)
    h.finest > 0 && @warn "$dir has $(h.finest + 1) levels; reading level 0 only"
    parts = filter(p -> endswith(p, "_particles") && isdir(joinpath(dir, p)), readdir(dir))
    isempty(parts) || @warn "$dir holds particles ($(join(parts, ", "))), which are not read"
    comps, ns, cfile = _quokka_components(h.kind, h.names, v.ncomp, dir, nscalars)
    gamma = _quokka_gamma(dir, _quokka_metadata(dir))
    internal_energy === true && cfile === nothing &&
        throw(ArgumentError("$dir has no internal energy (gasInternalEnergy)"))
    table = inputs === nothing ? Dict{String,Vector{String}}() : _inputs_table(String(inputs)::String)
    unmatched = cfile !== nothing && internal_energy === nothing && _inputs_no_dual_energy(table)
    ceint = unmatched || internal_energy === false ? nothing : cfile
    if unmatched
        @warn "$inputs switches hydro.use_dual_energy off: the internal energy in $dir lacks the heat of " *
              "shocks and is not used, so the temperature can be wrong in cold, fast-moving gas"
    end

    dlo = reduce((a, b) -> min.(a, b), first.(v.boxes))
    dhi = reduce((a, b) -> max.(a, b), last.(v.boxes))
    N = dhi .- dlo .+ 1
    sum(b -> prod(b[2] .- b[1] .+ 1), v.boxes) == prod(N) ||
        error("$dir: the level-0 boxes do not tile a cuboid domain")

    if xlo !== nothing || xhi !== nothing
        (xlo === nothing || xhi === nothing) && throw(ArgumentError("give both xlo and xhi"))
        plo, phi = _triple(Float64, _three(xlo)), _triple(Float64, _three(xhi))
    elseif h.prob_lo !== nothing
        plo, phi = h.prob_lo, h.prob_hi
    elseif inputs !== nothing
        plo, phi = _inputs_geometry(table, String(inputs)::String)
    else
        throw(ArgumentError("$dir is a checkpoint, which holds no geometry: pass xlo and " *
                            "xhi (Quokka's geometry.prob_lo and prob_hi) or inputs = " *
                            "\"<the run's inputs file>\""))
    end
    all(phi .> plo) || throw(ArgumentError("need xhi > xlo, got $plo and $phi"))
    dx = (phi .- plo) ./ N
    lo, n = _quokka_region(N, plo, dx, corner, center, box_size)

    U = Array{T,4}(undef, NHYDRO + ns, n...)
    e = Array{T,4}(undef, 1, (ceint === nothing ? (0, 0, 0) : n)...)
    rlo = dlo .+ lo .- 1
    rhi = rlo .+ n .- 1
    _read_boxes!(U, e, v, rlo, rhi, comps, ceint)
    eint = ceint === nothing ? nothing : reshape(e, n)

    # the domain's own faces where the cuboid reaches them, so the whole box keeps its extent to the bit
    rxlo = ifelse.(lo .== 1, plo, plo .+ (lo .- 1) .* dx)
    rxhi = ifelse.(lo .+ n .- 1 .== N, phi, plo .+ (lo .+ n .- 1) .* dx)
    return QuokkaSnapshot{T}(U, eint, n, rxlo, rxhi, lo, N, plo, phi, h.t, h.dt, h.step, ns, gamma, h.kind, dir)
end

"""
    load_quokka!(sim, path; kwargs...) -> sim
    load_quokka!(sim, snapshot::QuokkaSnapshot) -> sim

Set the gas state, the time, the time step and the step number of `sim` from a
Quokka checkpoint or plotfile, read by [`read_quokka`](@ref) with `kwargs`
(`corner`, `center`, `box_size`, `xlo`, `xhi`, `inputs`), so that `run!(sim; ...)`
continues the Quokka run in Honghu. Build `sim` with the snapshot's grid and scalars,
`Simulation(n = s.n, xlo = s.xlo, xhi = s.xhi, nscalars = s.nscalars, ...)`, and
the physics of the Quokka run; `sim` may be on a GPU. Its particles are left as they
are. Turbulence driving starts a random sequence of its own, and a simulation whose
driving has already begun is refused. A `gamma` other than Quokka's gives a warning.

With a [`DualEnergy`](@ref), which a run of cold, fast-moving gas should have, the entropy is
set from Quokka's internal energy, by Quokka's own rule (`SyncDualEnergy`): where the
total less the kinetic energy is under 1e-3 of the total, the internal energy counts and the total
energy is rewritten to match, and elsewhere, or if the snapshot has no internal energy, the
total energy counts.

Like [`set_initial_conditions!`](@ref) it fills the ghost cells from the boundary
conditions of `sim` and applies its floors. Like [`load_checkpoint!`](@ref) it makes
`sim` a new run ([`run_id`](@ref)), whose snapshots [`run!`](@ref) numbers from 0.

To restart from a file instead, see [`quokka_to_checkpoint`](@ref).
"""
load_quokka!(sim::Simulation{T}, path::AbstractString; kwargs...) where {T} =
    load_quokka!(sim, read_quokka(path; T, kwargs...))

function load_quokka!(sim::Simulation{T}, s::QuokkaSnapshot) where {T}
    # The pattern number of a driver that has begun would be that of another time.
    sim.turbulence === nothing || sim.turbulence.step < 0 || throw(ArgumentError(
        "the turbulence driving of the simulation has already begun: load into a new Simulation"))
    g = sim.grid
    g.n == s.n || throw(ArgumentError("the snapshot has $(s.n) cells, the simulation $(g.n)"))
    _same_box(g, s.xlo, s.xhi) || throw(ArgumentError(
        "the snapshot spans $(s.xlo) to $(s.xhi), the simulation $(g.xlo) to $(g.xhi)"))
    sim.nscalars == s.nscalars || throw(ArgumentError(
        "the snapshot has $(s.nscalars) scalars, the simulation $(sim.nscalars)"))
    has_radiation(sim) && throw(ArgumentError("a Quokka snapshot holds no radiation, the simulation has it"))
    has_mhd(sim) && throw(ArgumentError("a Quokka snapshot holds no magnetic field, the simulation has mhd = true"))
    _check_gamma(sim, s.gamma)
    U = _host_array(sim.U)
    _set_interior!(U, g, s.U)
    U === sim.U || copyto!(sim.U, U)
    set_entropy!(sim, s.eint)
    sim.t, sim.dt, sim.step = T(s.t), T(s.dt), s.step
    # another run, as in `load_checkpoint!`; no Honghu run comes before it
    sim.run.id, sim.run.written, sim.run.step = _new_run_id(), 0, 0
    empty!(sim.run.history)
    # ghosts first: `enforce_state!` sweeps the whole array
    _fill_gas_ghosts!(sim, sim.U, sim.t)
    enforce_state!(sim)
    return sim
end

# The energy is Quokka's, so another gamma makes another pressure of it. To Float32's round-off.
_check_gamma(sim, gamma) =
    gamma === nothing || isapprox(adiabatic_index(sim.eos), gamma; rtol=1e-6) ||
    @warn "the Quokka run has gamma = $gamma, the simulation $(adiabatic_index(sim.eos)): the pressure differs"

_set_interior!(U, g::CartesianGrid, src) =
    (U[:, g.lo[1]:g.hi[1], g.lo[2]:g.hi[2], g.lo[3]:g.hi[3]] .= src; U)

"""
    quokka_to_checkpoint(path, out; nghost = 3, T = Float64, kwargs...) -> (file, snapshot)
    quokka_to_checkpoint(snapshot::QuokkaSnapshot, out; nghost = 3) -> (file, snapshot)

Convert a Quokka checkpoint or plotfile, or a cuboid of it, into a Honghu
checkpoint `out` (`.honghu` is added) that [`load_checkpoint!`](@ref) restores,
with Quokka's time and step. `kwargs` are those of [`read_quokka`](@ref):
`corner`, `center`, `box_size`, and for a checkpoint `xlo` and `xhi` or `inputs`.

It writes the file without building a `Simulation`, so converting a whole box
takes the memory of two copies of the state, not a run's. The simulation that loads
it must match the file's box, cells, scalars, precision and ghost width: build it
from the snapshot returned,

```julia
using Honghu
pc = Honghu.CGS.parsec
file, s = quokka_to_checkpoint("run1/chk0766219", "restart"; inputs = "TallBoxSf.in",
                               center = [500pc, 500pc, 0.0], box_size = 64)
sim = Simulation(; n = s.n, xlo = s.xlo, xhi = s.xhi, nscalars = s.nscalars,
                 eos = IdealGas(gamma = 5 / 3))  # the gamma and the other physics of the run
load_checkpoint!(sim, file)
```

`nghost` must be the simulation's `sim.grid.ng[1]`: 3 for the default PPM, 2 for
PLM, 4 with `flattening = true`. The file holds neither particles nor turbulence
driving, and `load_checkpoint!` refuses it for a simulation with either: use
[`load_quokka!`](@ref) for those. If the snapshot has Quokka's internal energy, so has the file, and from it
`load_checkpoint!` sets the entropy of a [`DualEnergy`](@ref) as `load_quokka!` does;
a simulation without one loads the same file.

The file has a run ID of its own ([`run_id`](@ref)). As with [`save_checkpoint`](@ref),
a file that is already at `out` is renamed, not replaced, so converting again and again
to one name leaves a file each time.
"""
quokka_to_checkpoint(path::AbstractString, out::AbstractString; nghost::Integer=3,
                     T::Type{<:AbstractFloat}=Float64, kwargs...) =
    quokka_to_checkpoint(read_quokka(path; T, kwargs...), out; nghost)

quokka_to_checkpoint(s::QuokkaSnapshot, out::AbstractString; nghost::Integer=3) =
    _write_quokka(s, String(out), Int(nghost))

function _write_quokka(s::QuokkaSnapshot{T}, out::String, nghost::Int) where {T}
    g = CartesianGrid(; n=s.n, xlo=s.xlo, xhi=s.xhi, nghost, T)
    U = _set_interior!(allocate(g, size(s.U, 1)), g, s.U)
    # any valid state will do: the simulation fills the ghost cells from its boundary conditions
    fill_ghosts!(U, Boundaries(Outflow()), g, T(s.t); momentum_blocks=1)
    now = RunPoint((_new_run_id(), 0, s.step))      # no snapshot written: `run!` starts at 0
    fn = _save_checkpoint_file(out, now) do f
        _write_checkpoint_head(f, g, s.t, s.dt, s.step, size(U, 1), 0, false, false, false)
        _write_turbulence(f, nothing)
        write(f, U)
        write(f, Int64(0))      # no particle sets
        s.eint === nothing || write(f, s.eint)
        _write_runs(f, [now]; note=_CONVERTED * (s.eint === nothing ? "" : _WITH_EINT) *
                                  (s.gamma === nothing ? "" : "gamma $(s.gamma)\n"))
    end
    return fn, s
end

# Compiled with the package, for the first read to take the time of a read.
for T in (Float64, Float32)
    precompile(_read_quokka, (Type{T}, String, Vararg{Any,8}))
    precompile(_write_quokka, (QuokkaSnapshot{T}, String, Int))
    # the body of the threaded loop, which the call above does not show the compiler
    I3 = NTuple{3,Int}
    for C in (Int, Nothing)
        precompile(_read_run!, (Array{T,4}, Array{T,4}, Vector{Int}, Dict{String,IOStream},
                                Vector{Tuple{String,Int}}, Vector{Tuple{I3,I3}}, I3, I3, Vector{Int}, C))
    end
end
