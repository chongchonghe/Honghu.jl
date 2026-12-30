# The tiled hydrodynamic sweep.
#
# The untiled sweep along `D` makes three passes over the whole grid:
# reconstruction writes the interface states `qL` and `qR`, the Riemann solver
# reads them and writes `flux`, and the divergence reads `flux`. At 128^3 each of
# those arrays is 84 MB. Past about eight threads the passes stop scaling,
# because the memory bus, not the arithmetic, is what they wait for.
#
# The tiled sweep runs the same three steps on one box of cells at a time. The
# interface states and fluxes of a box live in a per-task scratch array small
# enough to stay in cache, and only `dU` is written to the whole grid. This is
# AMReX's `MFIter` tiling, which is how Quokka itself does it: box-local
# temporaries, the same pointwise kernels. Here the kernels are literally the
# same, the cell kernels `_reconstruct_cell!`, `_hydro_flux_cell!` and
# `_divergence_cell!` launched with a `TileArray` in place of the whole-grid
# array, so the result is bit-identical to the untiled sweep. Untiled is the same
# driver with one box, the whole grid, which is also how a GPU runs it.
#
# A box spans the whole interior along the sweep direction and a block of
# `tile[d]` cells along each transverse direction `d`. A box along the sweep
# would recompute the faces on its two ends, and they are the expensive part.

"""
    DEFAULT_TILE

The transverse block sizes `(b1, b2, b3)` of the tiled hydrodynamic sweep. A
sweep along `D` ignores `b_D` and takes the whole interior along `D`, so with
`(32, 1, 1)` the `x` sweep runs one row of cells at a time and the `y` and `z`
sweeps one 32-cell-wide strip of a plane. The scratch of a box, interface states
and fluxes, is `3 nvar (n_D + 3) b_d1 b_d2` numbers: 0.5 MB at 128^3 and 1 MB at
256^3, about a core's L2. Chosen by measurement on a 32-core node.
"""
const DEFAULT_TILE = (32, 1, 1)

"""
    TILE_MIN_THREADS

Below this many threads, `Simulation(tile = :auto)` (the default) does not tile,
nor on a grid where a sweep would have fewer boxes than threads (a 2D run below
about 1024^2 at 32 threads).
Tiling pays by relieving the memory bus that many cores share, and costs 4-7% on
one core, so on this node it loses at 2 and 4 threads and wins from 8 on (5% at
8, 8% at 16, 30% at 32). The answer is the same either way. On Apple Silicon
`:auto` never tiles: on an M5 Max tiling was slower at every thread count, all
18 cores included.
"""
const TILE_MIN_THREADS = 8

# Apple Silicon: `:auto` never tiles. On an M5 Max (18 cores) the tiled sweep was
# slower than the untiled one at every thread count from 1 to 18, by 8-23% at
# 128^3 and by 8% at 256^3 on 18 threads.
const _NO_AUTO_TILE = Sys.isapple() && Sys.ARCH === :aarch64

# The tile the `tile` keyword of `Simulation` resolves to.
_resolve_tile(tile::Union{Nothing,NTuple{3,Int}}, g::CartesianGrid) = tile
function _resolve_tile(tile::Symbol, g::CartesianGrid)
    tile === :auto || throw(ArgumentError("tile must be :auto, nothing or a tuple of three Ints, got :$tile"))
    _NO_AUTO_TILE && return nothing
    return _auto_tile(g, Threads.nthreads())
end

# `:auto`: `DEFAULT_TILE` with `TILE_MIN_THREADS` threads or more, and only if the
# sweep along every active direction has at least one box per thread. A sweep's
# tasks are its boxes, and a 2D run's transverse sweep has few: at 512^2 the `y`
# sweep has 16 boxes of (32, 1, 1), half of 32 threads idle, and the step was 4%
# slower than untiled; at 1024^2, 32 boxes, it was 18% faster.
function _auto_tile(g::CartesianGrid, nthreads::Integer)
    nthreads >= TILE_MIN_THREADS || return nothing
    for D in 1:3
        g.active[D] || continue
        nbox = prod(d -> d == D ? 1 : cld(g.n[d], DEFAULT_TILE[d]), 1:3)
        nbox >= nthreads || return nothing
    end
    return DEFAULT_TILE
end

"""
    TileArray(buf, dims, offset)

A box-local array indexed with *global* cell indices: `A[n, i, j, k]` is element
`(n, i - offset[1], j - offset[2], k - offset[3])` of the column-major array of
size `dims` stored at the start of `buf`. It is the counterpart of AMReX's
`Array4`, and lets the cell kernels write the interface states
and fluxes of one tile without a change. One buffer serves the sweeps in every
direction, each with its own `dims`.

Deliberately not an `AbstractArray`, like [`SVec`](@ref), because its axes
would not be `1:size`. Only scalar `getindex` and `setindex!` are defined, so
nothing else can be done with it by accident.
"""
struct TileArray{T}
    buf::Vector{T}
    dims::NTuple{4,Int}
    offset::NTuple{3,Int}
end

@inline function _tile_index(A::TileArray, n::Int, i::Int, j::Int, k::Int)
    d = A.dims
    return n + d[1] * ((i - A.offset[1] - 1) + d[2] * ((j - A.offset[2] - 1) +
                                                      d[3] * (k - A.offset[3] - 1)))
end
Base.@propagate_inbounds Base.getindex(A::TileArray, n::Int, i::Int, j::Int, k::Int) =
    A.buf[_tile_index(A, n, i, j, k)]
Base.@propagate_inbounds Base.setindex!(A::TileArray, v, n::Int, i::Int, j::Int, k::Int) =
    (A.buf[_tile_index(A, n, i, j, k)] = v)

# A tile's scratch as the tiled sweep hands it to its kernels (see `StaticRows`): the
# row count is the caller's `Val`, so that building it is type-stable.
# Without `STATIC_ROWS` (ARM), the plain `TileArray`.
_static_tile(buf::Vector{T}, dims, off, ::Val{R}) where {T,R} =
    STATIC_ROWS ? StaticRows{R,T,Vector{T}}(buf, dims, off) : TileArray{T}(buf, dims, off)

"""
    has_tiled_method(reconstruction) -> Bool

Whether the tiled sweep can run `reconstruction`. True for `PCM`, `PLM` and
`PPM`, which have cell kernels. A reconstruction defined outside the package
owns its whole sweep through `reconstruct!`, so it runs untiled.
"""
has_tiled_method(::AbstractReconstruction) = false
has_tiled_method(::Union{PCM,PLM,PPM}) = true

"""
    tile_boxes(grid, D, tile) -> Vector{NTuple{3,UnitRange{Int}}}

The boxes of interior cells that the tiled sweep along `D` visits: the whole
interior along `D`, blocks of `tile[d]` cells along each other direction (the
last block may be shorter), together exactly the interior. They are ordered with
the first index fastest, so consecutive boxes, which run on the same task, are
neighbours in memory.
"""
function tile_boxes(g::CartesianGrid, D::Integer, tile::NTuple{3,Int})
    blocks = ntuple(Val(3)) do d
        lo, hi = g.lo[d], g.hi[d]
        d == D ? [lo:hi] : [b:min(b + tile[d] - 1, hi) for b in lo:tile[d]:hi]
    end
    return vec([(ir, jr, kr) for ir in blocks[1], jr in blocks[2], kr in blocks[3]])
end

# The scratch dimensions of a sweep along `D`: along `D` the interface states are
# written from cell `lo - 1` to face `hi + 2`, `n_D + 3` entries; across, one box.
function _tile_dims(g::CartesianGrid, D::Integer, tile::NTuple{3,Int}, nvar::Integer)
    (Int(nvar), ntuple(d -> d == D ? g.n[d] + 3 : min(tile[d], g.n[d]), Val(3))...)
end

"""
    HydroTiles{T}

What the tiled sweep needs, built once with the simulation: the boxes and the
scratch shape of each direction, and one `(qL, qR, flux)` set of buffers per
task. A task's scratch is indexed by its chunk number, never by `threadid()`, so
no two tasks share one.
"""
struct HydroTiles{T<:AbstractFloat}
    tile::NTuple{3,Int}
    boxes::NTuple{3,Vector{NTuple{3,UnitRange{Int}}}}
    dims::NTuple{3,NTuple{4,Int}}
    scratch::Vector{NTuple{3,Vector{T}}}          # [task] = (qL, qR, flux)
end

function HydroTiles(g::CartesianGrid, nvar::Integer, tile::NTuple{3,Int}, ::Type{T}=eltype(g)) where {T}
    all(>(0), tile) || throw(ArgumentError("tile sizes must be positive, got $tile"))
    boxes = ntuple(D -> g.active[D] ? tile_boxes(g, D, tile) : NTuple{3,UnitRange{Int}}[], Val(3))
    dims = ntuple(D -> _tile_dims(g, D, tile, nvar), Val(3))
    len = maximum(prod, dims)
    scratch = [ntuple(_ -> Vector{T}(undef, len), Val(3)) for _ in 1:Threads.nthreads()]
    return HydroTiles{T}(tile, boxes, dims, scratch)
end

"""
    hydro_sweep!(dU, prim, scratch, reconstruction, eos, solver, Val(D), grid, nvar,
                 nscalars, overwrite, update, backend, tiles)

The hydrodynamic sweep along `D`: reconstruct the interface states, solve the
Riemann problems and take the flux divergence into `dU` (overwriting it if
`overwrite`, or forming the Runge-Kutta stage `update`, as
[`flux_divergence!`](@ref) does). It is the same three launches whatever runs
them, box by box ([`_sweep_box!`](@ref)):

  - **tiled**, when `tiles` is a [`HydroTiles`](@ref), the reconstruction has
    cell kernels and the backend is [`CPUThreads`](@ref): each task takes a run
    of [`tile_boxes`](@ref) and launches them serially into its own
    cache-sized scratch, a [`TileArray`](@ref);
  - otherwise as **one box**, the whole interior, with `scratch = (qL, qR, flux)`
    three whole-grid arrays and the launches spread over `backend`. This is
    how a GPU runs it, a CPU below `TILE_MIN_THREADS` threads, and Apple
    Silicon.

A reconstruction defined outside the package has no cell kernel, so it runs as
one box with its own `reconstruct!`.
"""
function hydro_sweep!(dU::AbstractArray{T,4}, prim::AbstractArray{<:AbstractFloat,4}, scratch::Tuple,
                      recon::AbstractReconstruction, eos::AbstractEOS,
                      solver::AbstractRiemannSolver, ::Val{D}, g::CartesianGrid{T},
                      nvar::Int, nscalars::Int, overwrite::Bool, update,
                      backend::AbstractBackend, tiles::Union{Nothing,HydroTiles}, chi=nothing,
                      ent=nothing) where {T,D}
    # `overwrite` becomes a type here, so that no kernel tests it per cell
    if overwrite
        _hydro_sweep!(dU, prim, scratch, recon, eos, solver, Val(D), g, nvar, nscalars,
                      Val(true), update, backend, tiles, chi, ent)
    else
        _hydro_sweep!(dU, prim, scratch, recon, eos, solver, Val(D), g, nvar, nscalars,
                      Val(false), update, backend, tiles, chi, ent)
    end
    return nothing
end

# Whether the sweep runs tiled: only a CPU tiles, as in AMReX, where tiling is a
# cache policy and a GPU's box is the whole grid.
_uses_tiles(tiles, recon::AbstractReconstruction, backend::AbstractBackend) =
    tiles !== nothing && has_tiled_method(recon) && backend isa CPUThreads

function _hydro_sweep!(dU, prim, scratch, recon, eos, solver, ::Val{D}, g::CartesianGrid{T},
                       nvar, nscalars, ow::Val, update, backend, tiles, chi=nothing, ent=nothing) where {T,D}
    gam = eltype(prim)(adiabatic_index(eos))       # in the precision of the sweep
    act1 = g.active[_tdir1(Val(D))]
    act2 = g.active[_tdir2(Val(D))]
    invdx = one(T) / g.dx[D]
    if _uses_tiles(tiles, recon, backend)
        nch = min(length(tiles.scratch), length(tiles.boxes[D]))
        if nch <= 1
            _sweep_chunk!(dU, prim, tiles, 1, 1, recon, eos, solver, Val(D), g, gam, act1,
                          act2, invdx, Val(nvar), nscalars, ow, update, chi, ent)
        else
            # Each task picks its scratch and its boxes from its chunk number `c`, the
            # loop variable, which is a fresh binding per iteration. Destructuring the
            # scratch out here instead would assign the same locals on every iteration
            # and box them, and the tasks would share one scratch.
            ftz = get_zero_subnormals()
            @sync for c in 1:nch
                Threads.@spawn _with_ftz(_sweep_chunk!, ftz, dU, prim, tiles, c, nch, recon,
                                         eos, solver, Val(D), g, gam, act1, act2, invdx,
                                         Val(nvar), nscalars, ow, update, chi, ent)
            end
        end
    else
        qL, qR, fl = scratch
        _sweep_box!(backend, interior_box(g), qL, qR, fl, dU, prim, recon, eos, solver,
                    Val(D), g, gam, act1, act2, invdx, nvar, nscalars, ow, update, chi, ent)
    end
    return nothing
end

function _sweep_chunk!(dU, prim, tiles::HydroTiles, c::Int, nch::Int, recon, eos, solver,
                       ::Val{D}, g, gam, act1, act2, invdx, nv::Val{NV}, nscalars, ow::Val,
                       update, chi=nothing, ent=nothing) where {D,NV}
    qL, qR, fl = tiles.scratch[c]
    boxes = tiles.boxes[D]
    dims = tiles.dims[D]
    # Every array the kernels see carries its row count in its type (`StaticRows`),
    # built here from `Val(nvar)` so that it costs no dispatch per box.
    dUs, prims, updates = _static_row(dU, nv), _static_row(prim, nv), _static_row(update, nv)
    for b in _chunk(length(boxes), nch, c)
        box = boxes[b]
        off = ntuple(d -> d == D ? g.lo[d] - 2 : first(box[d]) - 1, Val(3))
        _sweep_box!(CPUSerial(), box, _static_tile(qL, dims, off, nv),
                    _static_tile(qR, dims, off, nv), _static_tile(fl, dims, off, nv), dUs,
                    prims, recon, eos, solver, Val(D), g, gam, act1, act2, invdx, nv,
                    nscalars, ow, updates, chi, ent)
    end
    return nothing
end

"""
    _sweep_box!(backend, box, qL, qR, flux, dU, prim, reconstruction, eos, solver,
                Val(D), grid, gam, act1, act2, invdx, nvar, nscalars, Val(overwrite),
                update)

The sweep along `D` over the interior cells `box`, as three launches on
`backend`: reconstruction over the cells of `box` extended by one along `D` (as
[`cell_ranges`](@ref) does for the whole grid), the Riemann solves over its
faces `lo:hi+1` along `D` (as [`face_ranges`](@ref)), and the divergence over
`box`. `qL`, `qR` and `flux` need only cover those cells and faces: a tile's
[`TileArray`](@ref), or three whole-grid arrays.
"""
function _sweep_box!(backend::AbstractBackend, box::NTuple{3,UnitRange{Int}}, qL, qR, fl, dU,
                     prim, recon, eos, solver, ::Val{D}, g, gam, act1, act2, invdx, nvar,
                     nscalars, ow::Val, update, chi=nothing, ent=nothing) where {D}
    if _fuses_faces(backend) && has_tiled_method(recon)
        # a device: the Riemann kernel reconstructs, and flattens, as it reads (`FaceStates`)
        _fused_sweep_box!(backend, box, fl, dU, prim, recon, eos, solver, Val(D), gam, act1,
                          act2, invdx, nvar, nscalars, ow, update, chi, ent)
        return nothing
    end
    cr = ntuple(d -> d == D ? ((first(box[d]) - 1):(last(box[d]) + 1)) : box[d], Val(3))
    if has_tiled_method(recon)
        launch!(backend, cr, _reconstruct_cell!, qL, qR, prim, recon, Val(D), _val(nvar))
    else
        # no cell kernel: the reconstruction's own whole-grid sweep (never tiled)
        reconstruct!(qL, qR, prim, recon, Val(D), g, _count(nvar))
    end
    _flatten!(backend, cr, qL, qR, prim, chi, Val(D), nvar)
    fr = ntuple(d -> d == D ? (first(box[d]):(last(box[d]) + 1)) : box[d], Val(3))
    launch!(backend, fr, _hydro_flux_cell!, fl, qL, qR, prim, eos, solver, Val(D), gam, act1,
            act2)
    nscalars > 0 && launch!(backend, fr, _scalar_flux_cell!, fl, qL, qR, prim, Val(D), nscalars)
    _entropy_sweep!(backend, box, fl, ent, Val(D), invdx, ow)
    launch!(backend, box, _divergence_cell!, dU, fl, Val(D), invdx, _val(nvar), ow, update)
    return nothing
end

# Whether the sweep on `backend` reconstructs inside its Riemann kernel
# ([`FaceStates`](@ref)) rather than in a pass of its own: off the CPU's own backends. It
# does not decide for MHD, which does so on every backend (`_fused_mhd_fluxes!`).
_fuses_faces(::Union{CPUThreads,CPUSerial}) = false
_fuses_faces(::AbstractBackend) = true

# The sweep of `_sweep_box!` in two launches: the Riemann solves, reading the
# interface states as `FaceStates`, and the divergence. The fluxes are those of the
# three-launch sweep, to the bit; `qL` and `qR` are neither written nor read.
function _fused_sweep_box!(backend::AbstractBackend, box::NTuple{3,UnitRange{Int}}, fl, dU,
                           prim, recon, eos, solver, ::Val{D}, gam, act1, act2, invdx, nvar,
                           nscalars, ow::Val, update, chi=nothing, ent=nothing) where {D}
    qL = FaceStates{:L}(prim, recon, Val(D), chi)
    qR = FaceStates{:R}(prim, recon, Val(D), chi)
    fr = ntuple(d -> d == D ? (first(box[d]):(last(box[d]) + 1)) : box[d], Val(3))
    _launch_face_fluxes!(backend, fr, fl, qL, qR, prim, eos, solver, Val(D), gam, act1, act2,
                         nscalars)
    _entropy_sweep!(backend, box, fl, ent, Val(D), invdx, ow)
    launch!(backend, box, _divergence_cell!, dU, fl, Val(D), invdx, _val(nvar), ow, update)
    return nothing
end

# The Riemann kernel of a fused sweep: with mass scalars, their fluxes in the same kernel
# (`_hydro_scalar_flux_cell!`), which reconstructs only the upwind side's.
function _launch_face_fluxes!(backend, fr, fl, qL, qR, prim, eos, solver, ::Val{D}, gam, act1,
                              act2, nscalars::Int) where {D}
    if nscalars == 0
        launch!(backend, fr, _hydro_flux_cell!, fl, qL, qR, prim, eos, solver, Val(D), gam,
                act1, act2)
    else
        launch!(backend, fr, _hydro_scalar_flux_cell!, fl, qL, qR, prim, eos, solver, Val(D),
                gam, act1, act2, Val(nscalars))
    end
    return nothing
end

# The right-hand side of a device step (`hydro_rhs!`): the fluxes of every active
# direction first, each into its own array, then one update that takes the divergence
# along all three and the Runge-Kutta stage, as Quokka's `PredictStep` takes the fluxes
# of every direction at once. The fluxes and the arithmetic of every cell, in its
# order, are those of three sweeps; what goes is `dU`, which three sweeps write and
# read back once per direction, fifty numbers per cell per stage for thirty.
# `fluxes` is three whole-grid arrays (the workspace's `flux`, `qL` and `qR`, which
# the sweep on a device does not otherwise use).
function _fused_hydro_rhs!(dU, prim, fluxes::NTuple{3,Any}, recon, eos, solver,
                           g::CartesianGrid{T}, nvar::Int, nscalars::Int, update,
                           backend::AbstractBackend, chi=nothing) where {T}
    invdx = ntuple(d -> one(T) / g.dx[d], Val(3))
    if _recomputes_fluxes(backend, prim, T)
        launch!(backend, interior_box(g), _flux_stage_cell!, dU, prim, recon, eos, solver,
                eltype(prim)(adiabatic_index(eos)), invdx, Val(g.active[1]), Val(g.active[2]),
                Val(g.active[3]), Val(nscalars), update, chi)
        return nothing
    end
    if eltype(prim) === T || update === nothing
        _fused_hydro_fluxes!(fluxes, prim, recon, eos, solver, g, nscalars, backend, chi)
    else
        # fluxes narrower than the state: the update in few operations of the state's precision
        a, U0, b, U, c, target = update
        launch!(backend, ntuple(d -> g.lo[d]:(g.hi[d] + g.active[d]), Val(3)), _hydro_flux3_cell!,
                fluxes[1], fluxes[2], fluxes[3], prim, recon, eos, solver,
                eltype(prim)(adiabatic_index(eos)), g.hi, Val(g.active[1]), Val(g.active[2]),
                Val(g.active[3]), Val(nscalars), chi)
        launch!(backend, interior_box(g), _narrow_divergence3_cell!, target, a, U0, b, U,
                fluxes[1], fluxes[2], fluxes[3], map(x -> eltype(prim)(c * x), invdx),
                Val(g.active[1]), Val(g.active[2]), Val(g.active[3]), _val(nvar))
        return nothing
    end
    launch!(backend, interior_box(g), _divergence3_cell!, dU, fluxes[1], fluxes[2],
            fluxes[3], invdx, Val(g.active[1]), Val(g.active[2]), Val(g.active[3]),
            _val(nvar), update)
    return nothing
end

# Whether a stage computes the fluxes of a cell's faces inside its update, each face twice,
# rather than store them: on a device in single precision. There the arithmetic costs little and
# the thirty numbers per cell that the face arrays write and read back are most of the memory
# traffic of a stage. The two evaluations of a face can differ in the last bit, because a
# compiler that fuses multiply-adds (CUDA.jl's) need not fuse both alike: that is the round-off
# of a single-precision state, but not of a state in double precision, which keeps its exact
# conservation by storing the fluxes.
_recomputes_fluxes(::AbstractBackend, prim, ::Type) = false
_recomputes_fluxes(::KABackend, prim::AbstractArray{Float32}, ::Type{Float32}) = true

# A stage in one kernel: the fluxes of the cell's faces, their divergence and the update, with
# the arithmetic of `_hydro_flux_cell!` (or `_hydro_scalar_flux_cell!`) and `_divergence3_cell!`.
@inline function _flux_stage_cell!(i, j, k, dU, prim, recon, eos, solver, gam, invdx, a1::Val,
                                   a2::Val, a3::Val, ns::Val{NS}, update, chi) where {NS}
    d = _face_div(a1, nothing, Val(1), a2, a3, i, j, k, prim, recon, eos, solver, gam, invdx, ns, chi)
    d = _face_div(a2, d, Val(2), a3, a1, i, j, k, prim, recon, eos, solver, gam, invdx, ns, chi)
    d = _face_div(a3, d, Val(3), a1, a2, i, j, k, prim, recon, eos, solver, gam, invdx, ns, chi)
    _stage_store!(dU, d, update, Val(NHYDRO + NS), i, j, k)
    return nothing
end

# The fluxes of the low faces of a cell along the three directions in one kernel, which reads the
# primitive state once for the three: in single precision a pass is bound by memory traffic. The
# box is the interior and one more cell along each active direction, `hi` the last interior cell.
@inline function _hydro_flux3_cell!(i, j, k, f1, f2, f3, prim, recon, eos, solver, gam, hi, a1::Val,
                                    a2::Val, a3::Val, ns::Val, chi)
    x, y, z = i <= hi[1], j <= hi[2], k <= hi[3]
    (y & z) && _store_face!(a1, f1, Val(1), a2, a3, i, j, k, prim, recon, eos, solver, gam, ns, chi)
    (x & z) && _store_face!(a2, f2, Val(2), a3, a1, i, j, k, prim, recon, eos, solver, gam, ns, chi)
    (x & y) && _store_face!(a3, f3, Val(3), a1, a2, i, j, k, prim, recon, eos, solver, gam, ns, chi)
    return nothing
end

@inline _store_face!(::Val{false}, f, ::Val, t1, t2, i, j, k, args::Vararg{Any,N}) where {N} = nothing
@inline function _store_face!(::Val{true}, f, ::Val{D}, ::Val{A1}, ::Val{A2}, i, j, k, prim, recon,
                              eos, solver, gam, ns::Val, chi) where {D,A1,A2}
    qL = FaceStates{:L}(prim, recon, Val(D), chi)
    qR = FaceStates{:R}(prim, recon, Val(D), chi)
    _store_rows!(f, _face_flux_rows(i, j, k, qL, qR, prim, eos, solver, Val(D), gam, A1, A2, ns), i, j, k)
    return nothing
end

# `_divergence3_cell!` with a state in a wider precision than the fluxes (`flux_precision`). A
# state in double precision keeps the round-off of the steps from accumulating, but a GPU with
# few double-precision units would spend most of the update on widening six fluxes per row. So
# the increment is formed in the narrow precision as an unevaluated sum of two numbers: `w F` of
# each face, `w = c dt / dx` (rounded once, so that the two cells of a face add and subtract the
# same number), summed without error but for the rounding of the second number, `eps^2` of the
# fluxes. Only that pair is widened, and the grid conserves to the round-off of the state.
@inline function _narrow_divergence3_cell!(i, j, k, target, a, U0, b, U, f1, f2, f3, w, a1::Val,
                                           a2::Val, a3::Val, nv::Val)
    z = zero(w[1])
    s = _map_rows(_ -> (z, z), _load_rows(U, nv, i, j, k))
    s = _add_faces(a1, s, f1, Val(1), w, nv, i, j, k)
    s = _add_faces(a2, s, f2, Val(2), w, nv, i, j, k)
    s = _add_faces(a3, s, f3, Val(3), w, nv, i, j, k)
    v = _map_rows((x0, x1, d) -> a * x0 + b * x1 + (oftype(x1, d[1]) + oftype(x1, d[2])),
                  _load_rows(U0, nv, i, j, k), _load_rows(U, nv, i, j, k), s)
    _store_rows!(target, v, i, j, k)
    return nothing
end

@inline _add_faces(::Val{false}, s, f, ::Val, w, nv, i, j, k) = s
@inline function _add_faces(::Val{true}, s, f, ::Val{D}, w, nv, i, j, k) where {D}
    e1, e2, e3 = _shift(Val(D))
    return _map_rows((x, p, m) -> _add_pair(_add_pair(x, w[D], m), -w[D], p), s,
                     _load_rows(f, nv, i + e1, j + e2, k + e3), _load_rows(f, nv, i, j, k))
end

# `(h, l) + w f`, the product rounded and the sum not. The product is an explicit `fma`: a compiler
# that may fuse a multiply into the add that follows it (CUDA.jl's) would round it with the
# sum in one use and by itself in another, and the error term would be that of neither.
@inline function _add_pair((h, l)::Tuple{K,K}, w::K, f::K) where {K}
    s, e = _two_sum(h, fma(w, f, zero(K)))
    return s, l + e
end

"""
    PrimitiveView(U, eos, floors, eint_min)

The primitive state of the conserved state `U`, computed when read: entry `[n, i, j, k]` is
what [`cons2prim!`](@ref) would hold after the floors of [`enforce_floors!`](@ref), `U` being
left as it is. A stage in single precision on a device reads it in place of an array
(`_state_stage_cell!`), which saves the pass that writes the array and every read of it. The
five rows of a cell are loaded once per work-item, whatever is read of them, since the
compiler merges equal loads.
"""
struct PrimitiveView{T,A<:AbstractArray{T,4},E<:AbstractEOS} <: AbstractArray{T,4}
    U::A
    eos::E
    floors::Floors{T}
    eint_min::T
end
Base.size(P::PrimitiveView) = size(P.U)
Base.@propagate_inbounds function Base.getindex(P::PrimitiveView, n::Int, i::Int, j::Int, k::Int)
    rho, mx, my, mz, E, _, _ = _floored_state(P.U, i, j, k, P.eos, P.floors, P.eint_min, nothing)
    vx, vy, vz, p = _velocity_pressure(rho, mx, my, mz, E, P.eos, nothing, i, j, k)
    return (rho, vx, vy, vz, p)[n]
end

# A stage from the conserved state alone: the floors, the conversion, the fluxes and the update
# of `_floor_cons2prim!` and `_flux_stage_cell!` in one kernel. Neither `U` nor `U0` is
# repaired in memory; the update takes the floored state of both, as if they had been.
# Returns the repairs of the cell of `U`.
@inline function _state_stage_cell!(i, j, k, P::PrimitiveView, recon, eos, solver, gam, invdx,
                                    a1::Val, a2::Val, a3::Val, update)
    ns = Val(0)
    d = _face_div(a1, nothing, Val(1), a2, a3, i, j, k, P, recon, eos, solver, gam, invdx, ns, nothing)
    d = _face_div(a2, d, Val(2), a3, a1, i, j, k, P, recon, eos, solver, gam, invdx, ns, nothing)
    d = _face_div(a3, d, Val(3), a1, a2, i, j, k, P, recon, eos, solver, gam, invdx, ns, nothing)
    a, U0, b, U, c, target = update
    r0, x0, y0, z0, E0, _, _ = _floored_state(U0, i, j, k, eos, P.floors, P.eint_min, nothing)
    r1, x1, y1, z1, E1, reset, fixed = _floored_state(U, i, j, k, eos, P.floors, P.eint_min, nothing)
    v = _map_rows((u0, u1, dx) -> a * u0 + b * u1 + c * dx, (r0, x0, y0, z0, E0), (r1, x1, y1, z1, E1), d)
    _store_rows!(target, v, i, j, k)
    return UInt8(reset) + UInt8(fixed)
end

function _state_hydro_stage!(U::AbstractArray{T,4}, recon, eos, solver, g::CartesianGrid{T},
                             floors, update, backend) where {T}
    P = PrimitiveView(U, eos, floors, internal_energy(eos, floors.rho, floors.pressure))
    return launch_mapreduce(Int, +, 0, UInt8, backend, interior_box(g), _state_stage_cell!, P,
                            recon, eos, solver, T(adiabatic_index(eos)),
                            ntuple(d -> one(T) / g.dx[d], Val(3)), Val(g.active[1]),
                            Val(g.active[2]), Val(g.active[3]), update)
end

@inline _face_div(::Val{false}, d, ::Val, t1, t2, i, j, k, args::Vararg{Any,N}) where {N} = d
@inline function _face_div(::Val{true}, d, ::Val{D}, ::Val{A1}, ::Val{A2}, i, j, k, prim, recon,
                           eos, solver, gam, invdx, ns::Val, chi) where {D,A1,A2}
    e1, e2, e3 = _shift(Val(D))
    qL = FaceStates{:L}(prim, recon, Val(D), chi)
    qR = FaceStates{:R}(prim, recon, Val(D), chi)
    fp = _face_flux_rows(i + e1, j + e2, k + e3, qL, qR, prim, eos, solver, Val(D), gam, A1, A2, ns)
    fm = _face_flux_rows(i, j, k, qL, qR, prim, eos, solver, Val(D), gam, A1, A2, ns)
    return _add_div(d, fp, fm, invdx[D])
end

function _fused_hydro_fluxes!(fluxes, prim, recon, eos, solver, g::CartesianGrid, nscalars,
                              backend, chi)
    gam = eltype(prim)(adiabatic_index(eos))
    g.active[1] && _fused_fluxes!(backend, fluxes[1], prim, recon, eos, solver, Val(1), g,
                                  gam, nscalars, chi)
    g.active[2] && _fused_fluxes!(backend, fluxes[2], prim, recon, eos, solver, Val(2), g,
                                  gam, nscalars, chi)
    g.active[3] && _fused_fluxes!(backend, fluxes[3], prim, recon, eos, solver, Val(3), g,
                                  gam, nscalars, chi)
    return nothing
end

# The fluxes of every direction of a device step, with or without a magnetic field.
_fused_fluxes!(fluxes::NTuple{3,Any}, sim) =
    has_mhd(sim) ? _fused_mhd_fluxes!(fluxes, sim) :
    _fused_hydro_fluxes!(fluxes, sim.hw.prim, sim.reconstruction, _sweep_eos(sim), sim.riemann, sim.grid,
                         sim.nscalars, sim.hw.backend, sim.hw.chi)

function _fused_fluxes!(backend, fl, prim, recon, eos, solver, ::Val{D}, g, gam,
                        nscalars, chi) where {D}
    qL = FaceStates{:L}(prim, recon, Val(D), chi)
    qR = FaceStates{:R}(prim, recon, Val(D), chi)
    fr = face_ranges(g, Val(D))
    _launch_face_fluxes!(_sweep_backend(backend, Val(D)), fr, fl, qL, qR, prim, eos, solver,
                         Val(D), gam, g.active[_tdir1(Val(D))], g.active[_tdir2(Val(D))], nscalars)
    return nothing
end

# The divergence along every active direction and the stage, for one cell: the first
# active direction gives `d = -(invdx (F+ - F-))` and each later one `d - invdx (F+ - F-)`,
# as `_divergence_cell!` overwrites and then subtracts, and the result is stored to `dU`
# or, with an `update = (a, U0, b, U, c)`, taken into `U = a U0 + b U + c d`.
@inline function _divergence3_cell!(i, j, k, dU, f1, f2, f3, invdx, a1::Val, a2::Val,
                                    a3::Val, nv::Val, update, rhoA=nothing)
    d = _div_along(a1, nothing, f1, (1, 0, 0), invdx[1], nv, i, j, k)
    d = _div_along(a2, d, f2, (0, 1, 0), invdx[2], nv, i, j, k)
    d = _div_along(a3, d, f3, (0, 0, 1), invdx[3], nv, i, j, k)
    _stage_store!(dU, d, update, nv, i, j, k, rhoA)
    return nothing
end

@inline _div_along(::Val{false}, d, f, e, invdx, nv, i, j, k) = d
@inline function _div_along(::Val{true}, d, f, e, invdx, nv, i, j, k)
    fp = _load_rows(f, nv, i + e[1], j + e[2], k + e[3])
    fm = _load_rows(f, nv, i, j, k)
    return _add_div(d, fp, fm, invdx)
end
@inline _add_div(::Nothing, fp, fm, invdx) = _map_rows((p, m) -> -(invdx * _fdiff(invdx, p, m)), fp, fm)
@inline _add_div(d, fp, fm, invdx) = _map_rows((x, p, m) -> x - invdx * _fdiff(invdx, p, m), d, fp, fm)

@inline _stage_store!(dU, d, ::Nothing, nv, i, j, k, rhoA=nothing) = _store_rows!(dU, d, i, j, k)
@inline function _stage_store!(dU, d, update::Tuple, nv, i, j, k, rhoA=nothing)
    _store_rows!(_stage_target(update), _stage_state(d, update, nv, i, j, k, rhoA), i, j, k)
    return nothing
end

# The state of the cell after the stage `U = a U0 + b U + c d`, every row loaded.
@inline function _stage_state(d, update::Tuple, nv, i, j, k, ::Nothing)
    a, U0, b, U, c = update
    u0 = _load_rows(U0, nv, i, j, k)
    u1 = _load_rows(U, nv, i, j, k)
    return _map_rows((x0, x1, dx) -> a * x0 + b * x1 + c * dx, u0, u1, d)
end

# The stage update with a Boris correction (paper Sect. 4.4, step 3; Quokka's `PredictStep`):
# `U0` and `U` are taken to the variables `Q = (rho, (rho + rho_A) u, e + rho_A u^2/2)` with the
# frozen `rho_A` of the cell, combined as `a Q0 + b Q + c d`, and taken back with the new
# density. Written so that `rho_A = 0` gives the bits of the update above: `Q_m = m + rho_A u`,
# not `(rho + rho_A) u`, and back `m = rho u` only where `rho_A > 0`. The mass scalars are rows
# that the conversion does not touch.
#
# The new state is built in registers and `_stage_store!` stores each entry of `U` once, after
# every load. An earlier form wrote `Q` to `U` and read it back to convert it, which LLVM's loop
# vectoriser miscompiled on CPUs with AVX-512: with the rows of `U` at a constant stride
# (`StaticRows`) it gathered the read-back loads of rho and the momentum into one wide load
# placed before the wide store of `Q`, so the conversion read the old state, and a uniform flow
# lost its velocity in one step. `test_boris.jl` checks that no launched kernel reads back what
# it wrote.
@inline function _stage_state(d, update::Tuple, nv, i, j, k, rhoA::AbstractArray)
    a, U0, b, U, c = update
    @inbounds begin
        rA = rhoA[1, i, j, k]
        q0, q1 = _load_rows(U0, nv, i, j, k), _load_rows(U, nv, i, j, k)
        r0, mx0, my0, mz0, E0 = q0
        r1, mx1, my1, mz1, E1 = q1
        u0, v0, w0 = mx0 / r0, my0 / r0, mz0 / r0
        u1, v1, w1 = mx1 / r1, my1 / r1, mz1 / r1
        rho = a * r0 + b * r1 + c * d[IRHO]
        mx = a * (mx0 + rA * u0) + b * (mx1 + rA * u1) + c * d[IMX]
        my = a * (my0 + rA * v0) + b * (my1 + rA * v1) + c * d[IMY]
        mz = a * (mz0 + rA * w0) + b * (mz1 + rA * w1) + c * d[IMZ]
        E = a * (E0 + rA * (u0 * u0 + v0 * v0 + w0 * w0) / 2) +
            b * (E1 + rA * (u1 * u1 + v1 * v1 + w1 * w1) / 2) + c * d[IEGAS]
        m = rho + rA
        u, v, w = mx / m, my / m, mz / m
        # With rho_A > 0 the momentum is rho u, as in Quokka: m_B - rho_A u cancels when
        # rho_A >> rho (at rho_A/rho = 1e16 it loses the momentum entirely). With rho_A = 0
        # nothing is subtracted, so the ideal bits are kept. The energy is safe:
        # rho_A u^2/2 <= (u/c_B0)^2 B^2/2.
        return (rho, ifelse(rA > 0, rho * u, mx), ifelse(rA > 0, rho * v, my),
                ifelse(rA > 0, rho * w, mz), E - rA * (u * u + v * v + w * w) / 2,
                _map_rows((x0, x1, dx) -> a * x0 + b * x1 + c * dx, _scalar_rows(q0...),
                          _scalar_rows(q1...), _scalar_rows(d...))...)
    end
end

# The rows of the mass scalars, after the five of the gas.
@inline _scalar_rows(r1, r2, r3, r4, r5, X::Vararg{Any,NS}) where {NS} = X
