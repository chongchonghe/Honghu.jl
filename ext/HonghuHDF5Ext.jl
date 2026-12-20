"""
    HonghuHDF5Ext

The HDF5 reader of [`Honghu.read_table`](@ref), loaded automatically when HDF5 is
available: it reads a table in the layout of Quokka's `DataTable::H5Reader`, the one
Quokka ships its resampled cooling tables in.
"""
module HonghuHDF5Ext

using Honghu: Honghu
using HDF5: h5open, attrs

# Quokka writes `data` row-major as [Nout, Nx[1], Nx[2]]; HDF5.jl reads it column-major,
# so the array arrives as (Nx[2], Nx[1], Nout) and each output is transposed back.
function Honghu._read_table_hdf5(path::AbstractString, group::AbstractString)
    h5open(path, "r") do f
        haskey(f, group) || throw(ArgumentError("$path: no group $group (has $(join(keys(f), ", ")))"))
        g = f[group]
        a = attrs(g)
        need(k) = haskey(a, k) ? a[k] : throw(ArgumentError("$path: group $group has no attribute $k"))
        ndim = Int(need("Ndim"))
        ndim == 2 || throw(ArgumentError("$path: only two-dimensional tables are read, got Ndim = $ndim"))
        nout = Int(need("Nout"))
        nx = Int.(need("Nx"))
        namelist(k, n, default) = haskey(a, k) ? String.(a[k]) : [default(i) for i in 1:n]
        outs = namelist("output_names", nout, i -> "output_$i")
        inputs = namelist("input_names", ndim, i -> "input_$i")
        haskey(g, "data") || throw(ArgumentError("$path: group $group has no dataset data"))
        A = read(g, "data")
        size(A) == (nx[2], nx[1], nout) ||
            throw(ArgumentError("$path: data of size $(reverse(size(A))), expected [Nout, Nx] = $([nout; nx])"))
        data = [permutedims(Float64.(A[:, :, o])) for o in 1:nout]
        # the attributes of the format are fields of the table; the rest (cloudy_H_mass_fraction,
        # include_pe, ...) are kept as text, as the CSV reader keeps its `# key = value` lines
        fixed = ("Ndim", "Nout", "Nx", "xlo", "xhi", "spacing", "input_names",
                 "output_names", "input_units", "output_units")
        extra = Dict{String,String}()
        for k in keys(a)
            k in fixed && continue
            v = a[k]
            v isa Union{Number,AbstractString} && (extra[k] = string(v))
        end
        return Honghu._fastlog_table(path, nx, Float64.(need("xlo")), Float64.(need("xhi")),
                                     String.(need("spacing")), inputs, outs, data, extra,
                                     basename(path))
    end
end

end # module HonghuHDF5Ext
