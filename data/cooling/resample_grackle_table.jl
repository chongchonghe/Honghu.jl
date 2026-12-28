# Make a cooling table for Honghu from Grackle's Cloudy data: download it, evaluate the
# net heating rate and the temperature on a grid in density and specific internal energy,
# and write the table that `read_cooling_table` reads.
#
# This is Quokka's `extern/cooling/resample_grackle_cooling_tables.py` (with its
# `grackle_tables.py`) in Julia, with the same options, constants and formulas, so that it
# makes the tables Quokka ships, the default one of Honghu among them. It departs in two
# places: the temperature is solved to round-off, not to 1e-5, and a downloaded file is
# checked against its SHA-256 and kept under its own name.
#
# HDF5 is not a dependency of Honghu. Add it once to your default environment, then run
# the script from the root of the repository:
#
#     julia -e 'using Pkg; Pkg.add("HDF5")'
#     julia --project=. data/cooling/resample_grackle_table.jl --shield --zmet 0.5 --exclude_pe --output my_table.h5
#
# `--help` lists the options. In a simulation:
#
#     using HDF5, Honghu
#     table = read_cooling_table("my_table.h5")

module GrackleTable

using Downloads: Downloads
using HDF5: attrs, create_group, h5open
using Honghu: FastLogGrid, _node, fast_lg, fast_pow2, read_cooling_table
using SHA: sha256

const USAGE = """
usage: julia --project=. data/cooling/resample_grackle_table.jl [GRACKLE_FILE] [options]

Resample a Cloudy table of Grackle (HDF5, redshift 0) onto a grid in density and specific
internal energy. Without GRACKLE_FILE, Grackle's table for the Haardt & Madau (2012) UV
background is downloaded.

  --shield        download the table with self-shielding of the UV background
  --zmet Z        metallicity in Solar units (default: 1)
  --exclude_pe    leave out the photoelectric heating by dust
  --output FILE   the table to write: .h5 or .hdf5, or .csv, which Honghu reads without
                  HDF5 (default: resampled_cooling_tables.h5)
  --n_rho N       number of densities (default: 30)
  --n_eint N      number of specific energies (default: 200)
  --local         keep the downloaded file in the current directory, and use it if it is
                  already there
  --help          print this text
"""

# --- Grackle's data -------------------------------------------------------------------

const GRACKLE_URL = "https://github.com/grackle-project/grackle_data_files/raw/" *
                    "928696482fbe15d9bac4382de6134d95568f099c/input/"
# (name, SHA-256) at that commit
const UNSHIELDED = ("CloudyData_UVB=HM2012.h5",
                    "8715f1b39e90a7296ec2adcd442fa13a3d45d2ad021c6fa2fae9e4ab7a4700b2")
const SHIELDED = ("CloudyData_UVB=HM2012_shielded.h5",
                  "d327e9e25669e7132e24a720b96c8cb71eb51481fa56cac3a081adf9f5a3fdcd")

"""
    download_grackle(dir; shield = false) -> path

Grackle's Cloudy table for the Haardt & Madau (2012) UV background in the directory `dir`,
downloaded unless it is already there. A file whose contents are not those expected is an
error, so a broken download is not resampled.
"""
function download_grackle(dir; shield::Bool=false)
    name, sum = shield ? SHIELDED : UNSHIELDED
    path = joinpath(dir, name)
    if !isfile(path)
        println("downloading ", GRACKLE_URL, name)
        # to another name first, so that an interrupted download is not taken for the file
        part = Downloads.download(GRACKLE_URL * name, path * ".part")
        mv(part, path)
    end
    bytes2hex(open(sha256, path)) == sum ||
        error("$path is not Grackle's $name (its SHA-256 differs): delete it and try again")
    return path
end

# The redshift-0 slice of a Cloudy table, each matrix (n_T, n_nH). The rates are the log10
# of erg cm^3 / s, per n_H^2.
struct CloudyTable
    log_nH::Vector{Float64}
    log_T::Vector{Float64}
    metal_cooling::Matrix{Float64}
    metal_heating::Matrix{Float64}
    prim_cooling::Matrix{Float64}
    prim_heating::Matrix{Float64}
    mmw::Matrix{Float64}
end

# HDF5.jl reads the row-major [n_nH, n_z, n_T] as (n_T, n_z, n_nH).
function read_cloudy(path)
    h5open(path, "r") do f
        g = f["CoolingRates"]
        a = attrs(g["Metals/Cooling"])
        slice(name) = Float64.(read(g, name)[:, 1, :])
        # a rate of zero has no logarithm: Grackle's "none" is 1e-99
        lograte(name) = map(x -> x > 0 ? log10(x) : -99.0, slice(name))
        return CloudyTable(Float64.(a["Parameter1"]), log10.(Float64.(a["Temperature"])),
                           lograte("Metals/Cooling"), lograte("Metals/Heating"),
                           lograte("Primordial/Cooling"), lograte("Primordial/Heating"),
                           slice("Primordial/MMW"))
    end
end

# The lower node and the weight of the upper one, clamped onto the axis.
function locate(axis, x)
    i = clamp(searchsortedlast(axis, x), 1, length(axis) - 1)
    return i, clamp((x - axis[i]) / (axis[i+1] - axis[i]), 0.0, 1.0)
end

# Bilinear in log T and log n_H, as Grackle interpolates its tables.
function bilinear(t::CloudyTable, M, log_nH, log_T)
    i, u = locate(t.log_T, log_T)
    j, v = locate(t.log_nH, log_nH)
    return (1 - v) * ((1 - u) * M[i, j] + u * M[i+1, j]) +
           v * ((1 - u) * M[i, j+1] + u * M[i+1, j+1])
end

# --- the physics ----------------------------------------------------------------------
#
# The constants are those of `grackle_tables.py`, not `Honghu.CGS`: with them the tables
# are Quokka's.

const C_LIGHT = 2.99792458e10       # cm/s
const A_RAD = 7.5646e-15            # erg cm^-3 K^-4
const K_B = 1.380658e-16            # erg/K
const M_H = 1.672623e-24            # g
const M_E = 9.1093897e-28           # g
const SIGMA_T = 6.6524e-25          # cm^2
const T_CMB = 2.725                 # K, at redshift 0
const GAMMA = 5 / 3

# Cloudy's abundances, n_He / n_H = 0.1 (Grackle, initialize_chemistry_data.c).
const X_H = 1 / (1 + 0.1 * 3.971)
const Z_METAL = 0.02
const Y_HE = 1 - X_H - Z_METAL
const A_METAL = 16.0                # mean atomic weight of the metals

const T_MIN = 25.0                  # K, the lower end of the energy axis

"""
    net_heating(t, nH, T; zmet = 1, include_pe = true)

The net heating rate per volume (erg cm^-3 s^-1) of gas of `nH` hydrogen nuclei per cm^3
at `T` K: Cloudy's primordial and metal rates, the photoelectric heating by dust and the
Compton exchange with the cosmic microwave background. The metal rates and the dust scale
with the metallicity `zmet` (Solar units); the mean molecular weight and the electron
density do not.
"""
function net_heating(t::CloudyTable, nH, T; zmet=1.0, include_pe::Bool=true)
    lognH, logT = log10(nH), log10(T)
    rate(M) = exp10(bilinear(t, M, lognH, logT))
    Edot = nH^2 * (zmet * (rate(t.metal_heating) - rate(t.metal_cooling)) +
                   (rate(t.prim_heating) - rate(t.prim_cooling)))

    # The electrons, from the mean molecular weight. The metals' share is only
    # approximate and can make the difference negative in dense gas, hence the minimum.
    mu = bilinear(t, t.mmw, lognH, logT)
    ne = nH / X_H * (1 - mu * (X_H + Y_HE / 4 + Z_METAL / A_METAL)) / (mu - M_E / M_H)
    ne = max(ne, 1e-4 * nH)

    if include_pe      # Wolfire et al. (2003) eqs. 19-20
        G0, phi_PAH = 1.7, 0.5
        x = G0 * sqrt(T) / (ne * phi_PAH)
        eps = 4.9e-2 / (1 + 4.0e-3 * x^0.73) + 3.7e-2 * (T / 1e4)^0.7 / (1 + 2.0e-4 * x)
        Edot += zmet * 1.3e-24 * nH * eps * G0
    end

    # Compton exchange with the CMB (Hirata 2018, doi:10.1093/mnras/stx2854)
    E_cmb = A_RAD * T_CMB^4
    Edot -= 8 * SIGMA_T * E_cmb / (3 * M_E * C_LIGHT) * K_B / (GAMMA - 1) * (T - T_CMB) * ne
    return Edot
end

# erg/g
specific_energy(T, mu) = K_B * T / ((GAMMA - 1) * mu * M_H)

"""
    temperature(t, nH, e)

The temperature (K) of gas with the specific internal energy `e` (erg/g): the root of
`e = k T / ((gamma - 1) mu(nH, T) m_H)`, in the range of the Cloudy table. `T / mu`
increases with `T`, so bisection finds it, to round-off.
"""
function temperature(t::CloudyTable, nH, e)
    lognH = log10(nH)
    excess(logT) = specific_energy(exp10(logT), bilinear(t, t.mmw, lognH, logT)) - e
    lo, hi = t.log_T[1], t.log_T[end]
    excess(lo) >= 0 && return exp10(lo)
    excess(hi) <= 0 && return exp10(hi)
    while true
        mid = (lo + hi) / 2
        lo < mid < hi || return exp10(mid)
        excess(mid) < 0 ? (lo = mid) : (hi = mid)
    end
end

# --- the resampled table --------------------------------------------------------------

const OUTPUTS = ["cooling_rate", "temperature", "sound_speed", "pressure", "entropy"]
const UNITS = ["erg/cm^3/s/(g/cm^3)^2", "K", "cm/s", "dyne/cm^2", "erg*cm^2"]

"""
    resample(t; n_rho = 30, n_eint = 200, zmet = 1, include_pe = true)

The five outputs of Quokka's cooling tables on `n_rho` densities and `n_eint` specific
energies, uniform in `fast_lg`: a named tuple of the ends `lo`, `hi` of the two axes and
`data`, an `(n_eint, n_rho, 5)` array. The densities are those of the Cloudy table; the
energies run from 25 K at the largest mean molecular weight to the highest temperature of
the table at the smallest.
"""
function resample(t::CloudyTable; n_rho::Int=30, n_eint::Int=200, zmet=1.0,
                  include_pe::Bool=true)
    n_rho >= 2 && n_eint >= 2 || throw(ArgumentError("each axis needs at least two nodes"))
    isfinite(zmet) && zmet >= 0 || throw(ArgumentError("the metallicity must not be negative, got $zmet"))
    mu_min, mu_max = extrema(t.mmw)
    lo = (exp10(t.log_nH[1]) * M_H / X_H,
          specific_energy(max(exp10(t.log_T[1]), T_MIN), mu_max))
    hi = (exp10(t.log_nH[end]) * M_H / X_H, specific_energy(exp10(t.log_T[end]), mu_min))
    # the nodes where the reader of the table puts them
    cmin, cmax, n = fast_lg.(lo), fast_lg.(hi), (n_rho, n_eint)
    grid = FastLogGrid{Float64}(n, cmin, cmax, (cmax .- cmin) ./ (n .- 1))

    data = Array{Float64}(undef, n_eint, n_rho, length(OUTPUTS))
    for i in 1:n_rho, j in 1:n_eint
        rho, e = fast_pow2(_node(grid, 1, i - 1)), fast_pow2(_node(grid, 2, j - 1))
        nH = rho * X_H / M_H
        T = temperature(t, nH, e)
        mu = bilinear(t, t.mmw, log10(nH), log10(T))
        kT_m = K_B * T / (mu * M_H)
        data[j, i, 1] = net_heating(t, nH, T; zmet, include_pe) / rho^2
        data[j, i, 2] = T
        data[j, i, 3] = sqrt(GAMMA * kT_m)
        data[j, i, 4] = rho * kT_m
        data[j, i, 5] = K_B * T * (rho / (mu * M_H))^(-2 / 3)
    end
    return (; lo, hi, data)
end

"""
    write_table(path, r; attributes)

Write the resampled table `r` in the layout of Quokka's `DataTable`, HDF5 or, for a `path`
that ends in `.csv`, CSV. `attributes` are pairs of a name and a value.
"""
function write_table(path, r; attributes)
    n_eint, n_rho, nout = size(r.data)
    if is_csv(path)
        open(path, "w") do io
            for (k, v) in attributes
                println(io, "# ", k, " = ", v)
            end
            for line in ([2], [n_rho, n_eint], [nout], ["rho", "eint"], OUTPUTS,
                         ["g/cm^3", "erg/g"], UNITS, r.lo, r.hi, ["fast_log", "fast_log"])
                println(io, join(line, ','))
            end
            for o in 1:nout, j in 1:n_eint
                println(io, join(view(r.data, j, :, o), ','))
            end
        end
    else
        h5open(path, "w") do f
            g = create_group(f, "tab1")
            a = attrs(g)
            a["Ndim"] = Int32(2)
            a["Nx"] = Int32[n_rho, n_eint]
            a["Nout"] = Int32(nout)
            a["input_names"] = ["rho", "eint"]
            a["output_names"] = OUTPUTS
            a["input_units"] = ["g/cm^3", "erg/g"]
            a["output_units"] = UNITS
            a["xlo"] = collect(r.lo)
            a["xhi"] = collect(r.hi)
            a["spacing"] = ["fast_log", "fast_log"]
            for (k, v) in attributes
                a[k] = v
            end
            g["data"] = r.data       # [nout, n_rho, n_eint] in the file's row-major order
        end
    end
    return path
end

extension(path) = lowercase(splitext(path)[2])
is_csv(path) = extension(path) == ".csv"

"""
    make_table(output; grackle_file = nothing, shield = false, zmet = 1,
               include_pe = true, n_rho = 30, n_eint = 200, dir = nothing) -> FastLogTable

Resample `grackle_file`, or without one Grackle's table with or without self-shielding,
downloaded into `dir` (a temporary directory if `nothing`), and write the result to
`output`. Returns the table as `read_cooling_table` reads it back, which checks it.
"""
function make_table(output; grackle_file=nothing, shield::Bool=false, zmet=1.0,
                    include_pe::Bool=true, n_rho::Int=30, n_eint::Int=200, dir=nothing)
    extension(output) in (".h5", ".hdf5", ".csv") ||
        throw(ArgumentError("the output must end in .h5, .hdf5 or .csv, got $output"))
    grackle_file !== nothing && shield &&
        throw(ArgumentError("--shield chooses the file to download; with a GRACKLE_FILE it has no effect, so leave it out"))
    if grackle_file === nothing && dir === nothing
        return mktempdir(d -> make_table(output; shield, zmet, include_pe, n_rho, n_eint, dir=d))
    end
    src = grackle_file === nothing ? download_grackle(dir; shield) : grackle_file
    ispath(output) && samefile(src, output) &&
        throw(ArgumentError("the output $output is the Grackle file itself, which it would overwrite"))
    r = resample(read_cloudy(src); n_rho, n_eint, zmet, include_pe)
    write_table(output, r; attributes=["cloudy_H_mass_fraction" => X_H,
                                       "include_pe" => Int32(include_pe),
                                       "metallicity" => Float64(zmet),
                                       "grackle_table" => basename(src)])
    return read_cooling_table(output)
end

# --- the command line -----------------------------------------------------------------

# The keyword arguments of `make_table` from the command line; `nothing` for `--help`.
function parse_args(args)
    opts = Dict{Symbol,Any}()
    output = "resampled_cooling_tables.h5"
    args = collect(String, args)
    while !isempty(args)
        arg = popfirst!(args)
        if !startswith(arg, "--")
            haskey(opts, :grackle_file) && throw(ArgumentError("more than one GRACKLE_FILE: $arg"))
            opts[:grackle_file] = arg
            continue
        end
        name, eq, val = match(r"^([^=]+)(=?)(.*)$"s, arg).captures
        if name in ("--help", "--shield", "--exclude_pe", "--local")
            isempty(eq) || throw(ArgumentError("$name takes no value"))
            name == "--help" && return nothing
            name == "--shield" && (opts[:shield] = true)
            name == "--exclude_pe" && (opts[:include_pe] = false)
            name == "--local" && (opts[:dir] = pwd())
        elseif name in ("--zmet", "--output", "--n_rho", "--n_eint")
            if isempty(eq)
                isempty(args) && throw(ArgumentError("$name needs a value"))
                val = popfirst!(args)
            end
            if name == "--output"
                output = String(val)
            else
                x = tryparse(name == "--zmet" ? Float64 : Int, val)
                x === nothing && throw(ArgumentError("$name needs a number, got $val"))
                opts[Symbol(name[3:end])] = x
            end
        else
            throw(ArgumentError("no option $name (--help lists them)"))
        end
    end
    return output, opts
end

function main(args)
    parsed = parse_args(args)
    parsed === nothing && return print(USAGE)
    output, opts = parsed
    table = make_table(output; opts...)
    println("wrote ", output, ": ", table)
    for k in sort!(collect(keys(table.attributes)))
        println("  ", k, " = ", table.attributes[k])
    end
end

end # module GrackleTable

if abspath(PROGRAM_FILE) == @__FILE__
    try
        GrackleTable.main(ARGS)
    catch err
        # a mistake on the command line is answered with its message, not a stack trace
        err isa ArgumentError || rethrow()
        println(stderr, "error: ", err.msg)
        exit(1)
    end
end
