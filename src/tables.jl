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

"""
    read_table(path) -> FastLogTable

Read a two-dimensional table in the CSV layout of Quokka's `DataTable::CSVReader`: ten
header lines (`Ndim`, `Nx`, `Nout`, the input names, the output names, the input units,
the output units, `xlo`, `xhi`, the spacing), then for each output `Nx[2]` rows of `Nx[1]`
values. Comment lines `# key = value` before the header become the table's `attributes`.
Both axes must have `fast_log` spacing and at least two nodes.
"""
function read_table(path::AbstractString)
    attrs = Dict{String,String}()
    lines = String[]
    for l in eachline(path)
        s = strip(l)
        isempty(s) && continue
        if startswith(s, '#')
            kv = split(s[2:end], '='; limit=2)
            length(kv) == 2 && (attrs[strip(kv[1])] = strip(kv[2]))
        else
            push!(lines, s)
        end
    end
    bad(msg) = throw(ArgumentError("$path: $msg"))
    length(lines) >= 10 || bad("a table needs ten header lines")
    field(i) = String.(strip.(split(lines[i], ',')))
    ndim = tryparse(Int, lines[1])
    ndim == 2 || bad("only two-dimensional tables are read, got Ndim = $(lines[1])")
    nx = Tuple(parse.(Int, field(2)))
    length(nx) == 2 && all(>=(2), nx) || bad("each axis needs at least two nodes, got $nx")
    nout = parse(Int, lines[3])
    outs = field(5)
    length(outs) == nout || bad("$nout outputs announced, $(length(outs)) named")
    xlo = parse.(Float64, field(8))
    xhi = parse.(Float64, field(9))
    all(==("fast_log"), field(10)) || bad("both axes must have fast_log spacing, got $(lines[10])")
    length(lines) == 10 + nout * nx[2] ||
        bad("expected $(nout * nx[2]) data rows, found $(length(lines) - 10)")
    data = Dict{String,Matrix{Float64}}()
    for (o, name) in enumerate(outs)
        M = Matrix{Float64}(undef, nx...)
        for i2 in 1:nx[2]
            row = parse.(Float64, split(lines[10+(o-1)*nx[2]+i2], ','))
            length(row) == nx[1] || bad("a row of $(length(row)) values, expected $(nx[1])")
            M[:, i2] = row
        end
        data[name] = M
    end
    cmin = (fast_lg(xlo[1]), fast_lg(xlo[2]))
    cmax = (fast_lg(xhi[1]), fast_lg(xhi[2]))
    dc = ((cmax[1] - cmin[1]) / (nx[1] - 1), (cmax[2] - cmin[2]) / (nx[2] - 1))
    return FastLogTable{Float64}(FastLogGrid{Float64}(nx, cmin, cmax, dc), (xlo[1], xlo[2]),
                                 (xhi[1], xhi[2]), field(4), data, attrs,
                                 get(attrs, "source", basename(path)))
end

"""
    DEFAULT_COOLING_TABLE

The path of the cooling table that comes with Honghu: Quokka's
`extern/cooling/CloudyData_UVB=HM2012_resampled.h5` (Grackle's Cloudy tables for gas of
Solar metallicity in the Haardt & Madau 2012 UV background, with photoelectric heating,
resampled on 30 densities from `2.3e-34` to `2.3e-20` g cm^-3 and 200 specific energies
from `2.4e9` to `2.0e17` erg g^-1), converted by `data/cooling/convert_quokka_table.py`.
"""
const DEFAULT_COOLING_TABLE = normpath(joinpath(@__DIR__, "..", "data", "cooling",
                                                "CloudyData_UVB=HM2012_resampled.csv"))

"""
    read_cooling_table(path = DEFAULT_COOLING_TABLE) -> FastLogTable

Read a resampled cooling table ([`read_table`](@ref)) and check that it is one: inputs
density (g cm^-3) and specific internal energy (erg g^-1), outputs `cooling_rate` (the net
heating rate per `rho^2`) and `temperature` (K, positive and increasing with the energy at
every density), and the attribute `cloudy_H_mass_fraction`. The same table serves
[`ResampledCooling`](@ref) and [`TabulatedEOS`](@ref).
"""
function read_cooling_table(path::AbstractString=DEFAULT_COOLING_TABLE)
    t = read_table(path)
    rate, T = t["cooling_rate"], t["temperature"]
    all(isfinite, rate) || throw(ArgumentError("$path: a cooling rate is not finite"))
    all(>(0), T) || throw(ArgumentError("$path: a temperature is not positive"))
    # Increasing along the energy at every density node, hence at every density between
    # them: the inverse T -> e of `TabulatedEOS` exists and is found exactly.
    all(i1 -> all(>(0), diff(view(T, i1, :))), 1:t.grid.n[1]) ||
        throw(ArgumentError("$path: the temperature does not increase with the energy at every density"))
    X_H = tryparse(Float64, get(t.attributes, "cloudy_H_mass_fraction", ""))
    X_H !== nothing && 0 < X_H <= 1 ||
        throw(ArgumentError("$path: no valid `# cloudy_H_mass_fraction = ...` line"))
    return t
end
