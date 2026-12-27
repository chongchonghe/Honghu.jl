# Two-dimensional tables on axes uniform in a "fast logarithm".
#
# Quokka's resampled cooling tables (`extern/cooling/*_resampled*.h5`) are tabulated on a
# grid uniform in `FastMath::lg`, a piecewise-linear base-2 logarithm built on `frexp`. The
# grid *is* that coordinate: the data were sampled at its nodes, so a table is read and
# interpolated in it, whatever code reads it. This file holds the coordinate, the grid and
# the reader; what the outputs mean is for their users (`TabulatedEOS` in `eos.jl`,
# `ResampledCooling` in `cooling.jl`).

# --- the fast logarithm (Quokka's math/FastMath.hpp) ----------------------------------
#
# For x = y 2^n with y in [1/2, 1): lg(x) = 2(y - 1) + n, so lg is linear on each octave
# [2^(n-1), 2^n), exact at powers of two, and x = 2^(m) (lg(x) - m + 1) for m = floor(lg x).
# The exact integrator of `cooling_solvers.jl` relies on this linearity.

"""
    fast_lg(x)

The fast base-2 logarithm of Quokka's `FastMath::lg`: for `x = y 2^n` with `y` in
`[1/2, 1)`, `fast_lg(x) = 2(y - 1) + n`. It is linear in `x` on each octave and exact at
powers of two; [`FastLogTable`](@ref) axes are uniform in it. [`fast_pow2`](@ref) is its
inverse.
"""
@inline function fast_lg(x::Float64)
    y, n = frexp(x)
    return 2 * (y - 1) + n
end

"""
    fast_pow2(c)

The inverse of [`fast_lg`](@ref): the `x` with `fast_lg(x) == c`, Quokka's
`FastMath::pow2`.
"""
@inline function fast_pow2(c::Float64)
    flr = floor(c)
    return ldexp((c - flr + 1) / 2, unsafe_trunc(Int, flr) + 1)
end

# The y with fast_pow2(y) == x, to round-off: a value stored for interpolation in the
# fast-log coordinate. `fast_lg` is already that inverse; Newton removes its rounding.
function _inverse_fast_pow2(x::Float64)
    y = fast_lg(x)
    for _ in 1:20
        p = fast_pow2(y)
        f = p - x
        abs(f) < 1e-15 * abs(x) && break
        y -= f / (p * log(2.0))
    end
    return y
end

# --- the grid ------------------------------------------------------------------------

"""
    FastLogGrid{T}

The geometry of a [`FastLogTable`](@ref): `n` nodes along each of two axes, from `cmin`
to `cmax` in the [`fast_lg`](@ref) coordinate, spaced by `dc`. An isbits value, so that a
cell kernel takes it by value.
"""
struct FastLogGrid{T<:AbstractFloat}
    n::NTuple{2,Int}
    cmin::NTuple{2,T}
    cmax::NTuple{2,T}
    dc::NTuple{2,T}
end

# The fast-log coordinate of node `j` (0-based) of axis `a`; the last node is `cmax`
# exactly, so that a walk along the axis lands on the table's edge without round-off.
@inline _node(g::FastLogGrid, a, j) = j == g.n[a] - 1 ? g.cmax[a] : g.cmin[a] + j * g.dc[a]

# The lower node (0-based) and the weight of the upper node of coordinate `c` along axis
# `a`, clamped onto the table: Quokka's `DataTableGpuConst::find_interpolation_data`,
# whose top cell is `n - 2`.
@inline function _locate(g::FastLogGrid, a, c)
    cc = max(g.cmin[a], min(c, g.cmax[a]))
    i = max(0, min(unsafe_trunc(Int, floor((cc - g.cmin[a]) / g.dc[a])), g.n[a] - 2))
    return i, (cc - (g.cmin[a] + i * g.dc[a])) / g.dc[a]
end

# The coordinate of a physical value. The epsilon keeps a zero out of `frexp`, as Quokka's
# `interpolate_single` does.
@inline _fastlog_coord(x) = fast_lg(max(Float64(x), floatmin(Float64) * 1e10))

"""
    interpolate(g::FastLogGrid, M, x1, x2)

Bilinear interpolation of the table values `M` (`n[1] x n[2]`) at the physical point
`(x1, x2)`, with weights in the [`fast_lg`](@ref) coordinate. A point outside the table
takes the value at its edge.
"""
@inline function interpolate(g::FastLogGrid, M::AbstractMatrix, x1, x2)
    i1, w1 = _locate(g, 1, _fastlog_coord(x1))
    i2, w2 = _locate(g, 2, _fastlog_coord(x2))
    @inbounds return (1 - w2) * ((1 - w1) * M[i1+1, i2+1] + w1 * M[i1+2, i2+1]) +
                     w2 * ((1 - w1) * M[i1+1, i2+2] + w1 * M[i1+2, i2+2])
end

# The value of `M` at node `j2` (0-based) of axis 2, interpolated along axis 1 with the
# location `(i1, w1)` of `_locate`: one point of the row at fixed `x1`.
@inline _row(M, i1, w1, j2) =
    @inbounds (1 - w1) * M[i1+1, j2+1] + w1 * M[i1+2, j2+1]

# --- the table and its reader ---------------------------------------------------------

"""
    FastLogTable{T}

A two-dimensional table on a [`FastLogGrid`](@ref): one matrix per named output, the
physical ends `lo`, `hi` of the two axes, and the attributes of its file. `table["name"]`
returns an output. [`read_table`](@ref) builds one; [`read_cooling_table`](@ref) reads the
cooling table that comes with Honghu.
"""
struct FastLogTable{T<:AbstractFloat}
    grid::FastLogGrid{T}
    lo::NTuple{2,T}
    hi::NTuple{2,T}
    inputs::Vector{String}
    outputs::Dict{String,Matrix{T}}
    attributes::Dict{String,String}
    source::String
end

function Base.getindex(t::FastLogTable, name::AbstractString)
    haskey(t.outputs, name) ||
        throw(ArgumentError("$(t.source): no output named $name (has $(join(sort!(collect(keys(t.outputs))), ", ")))"))
    return t.outputs[name]
end

function Base.show(io::IO, t::FastLogTable)
    print(io, "FastLogTable(", t.source, ", ", t.grid.n[1], " x ", t.grid.n[2], ", ",
          join(sort!(collect(keys(t.outputs))), ", "), ")")
end

# --- tables on a device ----------------------------------------------------------------
#
# A struct that reads a table in a cell kernel (`TabulatedEOS`, a cooling law) holds the
# isbits `FastLogGrid` and the table's matrices, parametrised by their array type, never
# the `FastLogTable` itself, whose names and attributes are for the host. Every other field
# must be isbits in a kernel too: a struct with a host-only field (a `String` naming the
# table's `source`) defines `_kernel_form(x)`, a copy without it (the field set to
# `nothing`, say), which kernels receive. `_map_tables(f, x)` rebuilds `x` with `f` applied
# to each of its arrays. `on_backend` moves the struct with `_tables_to` (`f = to_backend`,
# and `Array` on the way back), keeping its host fields. The KernelAbstractions extension
# gives every `AbstractEOS`, `AbstractCoolingFunction`, `Cooling` and `FunctionBC` an
# `Adapt.adapt_structure` that is `_map_tables(adapt, _kernel_form(x))`, which turns a
# device array (a `ROCArray`, a `CuArray`) into the isbits form a kernel takes.
# `_device_ready` checks that result, so a struct that would reach a kernel with a host
# field is refused before any kernel sees it.

# `x` with `f` applied to every array it holds; `x` itself for a struct with none.
_map_tables(f, x) = x

# `x` as a kernel receives it: without the fields that serve only the host.
_kernel_form(x) = x

# An isbits array of `A`'s element type and dimension, holding nothing: what a device
# array becomes in a kernel, as far as `isbitstype` can tell.
struct _IsbitsArray{T,N} <: AbstractArray{T,N} end
Base.size(::_IsbitsArray{T,N}) where {T,N} = ntuple(_ -> 0, Val(N))
_isbits_array(A::AbstractArray{T,N}) where {T,N} = _IsbitsArray{T,N}()

# Whether `x` can be the argument of a device kernel: its kernel form isbits once every
# array it moves with `_map_tables` is a device array's isbits form.
_device_ready(x) = isbitstype(typeof(_map_tables(_isbits_array, _kernel_form(x))))

# `x` with its arrays where `backend` runs.
_tables_to(backend, x) = _map_tables(A -> to_backend(backend, A), x)

"""
    read_table(path; group = "tab1") -> FastLogTable

Read a two-dimensional table in either of Quokka's two layouts, chosen by the extension
of `path`:

- **HDF5** (`.h5`, `.hdf5`), the layout of Quokka's `DataTable::H5Reader`, in which Quokka
  ships its resampled cooling tables (`extern/cooling/*_resampled*.h5`): in the group
  `group`, the attributes `Ndim`, `Nout`, `Nx`, `xlo`, `xhi`, `spacing` and the optional
  `input_names`, `output_names`, `input_units`, `output_units`, and the dataset `data` of
  shape `[Nout, Nx[1], Nx[2]]` (row-major). Every other scalar attribute of the group,
  such as `cloudy_H_mass_fraction` or `include_pe`, becomes one of the table's
  `attributes`. **Requires `using HDF5`**: the reader lives in a package extension, so a
  run that reads no HDF5 file never loads the HDF5 library.
- **CSV** (any other extension), the layout of Quokka's `DataTable::CSVReader`: ten
  header lines (`Ndim`, `Nx`, `Nout`, the input names, the output names, the input units,
  the output units, `xlo`, `xhi`, the spacing), then for each output `Nx[2]` rows of
  `Nx[1]` values. Comment lines `# key = value` before the header become the table's
  `attributes`, since the layout has no line for them. A name ending in `.gz`
  (`table.csv.gz`) is read through gzip, as the default cooling table is. `group` is
  ignored.

Both readers build the table the same way and check the same things: two dimensions,
`fast_log` spacing on both axes, at least two nodes on each, and data of the announced
size. Values are read as stored, without the transform Quokka applies to an output before
interpolating it.

```julia
using HDF5, Honghu
t = read_table("CloudyData_UVB=HM2012_resampled.h5")   # a table Quokka ships
t["temperature"]
```
"""
function read_table(path::AbstractString; group::AbstractString="tab1")
    _is_hdf5(path) && return _read_table_hdf5(path, group)
    return _read_table_csv(path)
end

_is_hdf5(path) = lowercase(splitext(path)[2]) in (".h5", ".hdf5")

const _HDF5_HINT = "run `using HDF5` first; Honghu reads HDF5 tables in a package extension"

# The HDF5 reader, given its method by `ext/HonghuHDF5Ext.jl` (on `AbstractString`s,
# more specific than this fallback, so loading HDF5 overwrites no method).
_read_table_hdf5(path, group) = error("read_table($(repr(path))): ", _HDF5_HINT)

_is_gzip(path) = lowercase(splitext(path)[2]) == ".gz"

# Call `f` on the text of `path`, decompressed on the fly when the name ends in `.gz`.
function _open_text(f, path::AbstractString)
    _is_gzip(path) || return open(f, path)
    stream = GzipDecompressorStream(open(path))
    try
        return f(stream)
    finally
        close(stream)   # closes the file under it too
    end
end

function _read_table_csv(path::AbstractString)
    attrs = Dict{String,String}()
    lines = String[]
    _open_text(path) do io
        for l in eachline(io)
            s = strip(l)
            isempty(s) && continue
            if startswith(s, '#')
                kv = split(s[2:end], '='; limit=2)
                length(kv) == 2 && (attrs[strip(kv[1])] = strip(kv[2]))
            else
                push!(lines, s)
            end
        end
    end
    bad(msg) = throw(ArgumentError("$path: $msg"))
    length(lines) >= 10 || bad("a table needs ten header lines")
    field(i) = String.(strip.(split(lines[i], ',')))
    ndim = tryparse(Int, lines[1])
    ndim == 2 || bad("only two-dimensional tables are read, got Ndim = $(lines[1])")
    nx = parse.(Int, field(2))
    length(nx) == 2 || bad("Nx needs two values, got $(lines[2])")
    nout = parse(Int, lines[3])
    outs = field(5)
    length(outs) == nout || bad("$nout outputs announced, $(length(outs)) named")
    length(lines) == 10 + nout * nx[2] ||
        bad("expected $(nout * nx[2]) data rows, found $(length(lines) - 10)")
    data = Matrix{Float64}[]
    for o in 1:nout
        M = Matrix{Float64}(undef, nx...)
        for i2 in 1:nx[2]
            row = parse.(Float64, split(lines[10+(o-1)*nx[2]+i2], ','))
            length(row) == nx[1] || bad("a row of $(length(row)) values, expected $(nx[1])")
            M[:, i2] = row
        end
        push!(data, M)
    end
    return _fastlog_table(path, nx, parse.(Float64, field(8)), parse.(Float64, field(9)),
                          field(10), field(4), outs, data, attrs,
                          get(attrs, "source", basename(path)))
end

# What both readers check, and the table they build: `data[o]` is output `outs[o]` as an
# `Nx[1] x Nx[2]` matrix, first index along the first input.
function _fastlog_table(path, nx, xlo, xhi, spacing, inputs, outs, data, attrs, source)
    bad(msg) = throw(ArgumentError("$path: $msg"))
    length(nx) == 2 && all(>=(2), nx) || bad("each axis needs at least two nodes, got $(Tuple(nx))")
    length(xlo) == 2 && length(xhi) == 2 || bad("xlo and xhi need two values each")
    all(==("fast_log"), spacing) || bad("both axes must have fast_log spacing, got $(join(spacing, ","))")
    length(outs) == length(data) || bad("$(length(data)) outputs stored, $(length(outs)) named")
    all(M -> size(M) == Tuple(nx), data) || bad("an output is not of size $(Tuple(nx))")
    cmin = (fast_lg(Float64(xlo[1])), fast_lg(Float64(xlo[2])))
    cmax = (fast_lg(Float64(xhi[1])), fast_lg(Float64(xhi[2])))
    dc = ((cmax[1] - cmin[1]) / (nx[1] - 1), (cmax[2] - cmin[2]) / (nx[2] - 1))
    return FastLogTable{Float64}(FastLogGrid{Float64}((nx[1], nx[2]), cmin, cmax, dc),
                                 (Float64(xlo[1]), Float64(xlo[2])),
                                 (Float64(xhi[1]), Float64(xhi[2])), collect(String, inputs),
                                 Dict{String,Matrix{Float64}}(zip(outs, data)), attrs, source)
end

"""
    DEFAULT_COOLING_TABLE

The path of the cooling table that comes with Honghu: Quokka's
`extern/cooling/CloudyData_UVB=HM2012_resampled.h5` (Grackle's Cloudy tables for gas of
Solar metallicity in the Haardt & Madau 2012 UV background, with photoelectric heating,
resampled on 30 densities from `2.3e-34` to `2.3e-20` g cm^-3 and 200 specific energies
from `2.4e9` to `2.0e17` erg g^-1), converted to CSV by
`data/cooling/convert_quokka_table.py` so that reading it needs no HDF5 library, and
stored gzip-compressed (92 kB, from 255 kB) by the same script.
[`COOLING_TABLE_HDF5`](@ref) is Quokka's file itself.
"""
const DEFAULT_COOLING_TABLE = normpath(joinpath(@__DIR__, "..", "data", "cooling",
                                                "CloudyData_UVB=HM2012_resampled.csv.gz"))

"""
    COOLING_TABLE_HDF5

The path of Quokka's `extern/cooling/CloudyData_UVB=HM2012_resampled.h5`, byte for byte as
Quokka ships it (Quokka commit `016201f3a`): the table of [`DEFAULT_COOLING_TABLE`](@ref)
in its original HDF5 file, with all five of its outputs. Reading it needs `using HDF5`
([`read_table`](@ref)); it gives the same table as the CSV, bit for bit.
"""
const COOLING_TABLE_HDF5 = normpath(joinpath(@__DIR__, "..", "data", "cooling",
                                             "CloudyData_UVB=HM2012_resampled.h5"))

"""
    read_cooling_table(path = DEFAULT_COOLING_TABLE; group = "tab1") -> FastLogTable

Read a resampled cooling table, CSV or Quokka's HDF5 ([`read_table`](@ref); an HDF5 file
needs `using HDF5`), and check that it is one: inputs
density (g cm^-3) and specific internal energy (erg g^-1), outputs `cooling_rate` (the net
heating rate per `rho^2`) and `temperature` (K, positive and increasing with the energy at
every density), and the attribute `cloudy_H_mass_fraction`. The same table serves
[`ResampledCooling`](@ref) and [`TabulatedEOS`](@ref).

```julia
using HDF5, Honghu
table = read_cooling_table(Honghu.COOLING_TABLE_HDF5)   # Quokka's own file
cooling = Cooling(ResampledCooling(table))
```
"""
function read_cooling_table(path::AbstractString=DEFAULT_COOLING_TABLE;
                            group::AbstractString="tab1")
    t = read_table(path; group)
    rate, T = t["cooling_rate"], t["temperature"]
    all(isfinite, rate) || throw(ArgumentError("$path: a cooling rate is not finite"))
    all(>(0), T) || throw(ArgumentError("$path: a temperature is not positive"))
    # Increasing along the energy at every density node, hence at every density between
    # them: the inverse T -> e of `TabulatedEOS` exists and is found exactly.
    all(i1 -> all(>(0), diff(view(T, i1, :))), 1:t.grid.n[1]) ||
        throw(ArgumentError("$path: the temperature does not increase with the energy at every density"))
    X_H = tryparse(Float64, get(t.attributes, "cloudy_H_mass_fraction", ""))
    X_H !== nothing && 0 < X_H <= 1 ||
        throw(ArgumentError("$path: no attribute cloudy_H_mass_fraction in (0, 1]"))
    return t
end
