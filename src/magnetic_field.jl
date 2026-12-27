# The face-centred magnetic field of constrained-transport MHD.
#
# The normal component of the field lives at the centre of each cell face, as in
# Quokka's `state_new_fc_`, so that the update of the field by the circulation of
# the edge EMFs keeps its discrete divergence at round-off (`mhd_system.jl`).
# Everything else that needs the field reads the cell-centred value, the average
# of a cell's two faces along each direction.
#
# The face convention is the one of the rest of the code: face `f` along `d` is
# the low face of cell `f`, so `b[d][1, i, j, k]` is the field on the low face of
# cell `(i, j, k)`, and its high face is `(i, j, k) + o[d]`. Along an inactive
# direction there is one face per cell, and the low and the high face are the same
# face: `o[d]` is zero there. That one convention carries every MHD stencil into 1D
# and 2D: a difference along an inactive direction is exactly zero, an average is
# the value itself, and a reconstruction of a constant stencil returns the
# constant, which is what a thin periodic 3D box uniform along that direction
# computes.

"""
    MagneticField{T}

The face-centred magnetic field `b` of a simulation with `mhd = true`, as
`sim.B`: `sim.B[d]` is the `(1, i, j, k)` array of the component normal to the
faces along direction `d`, with one more face than cells along `d` when `d` is
active, and `sim.B[d][1, i, j, k]` is the field on the *low* face of cell
`(i, j, k)` (the convention of Quokka and of [`reconstruct!`](@ref)). Ghost faces
are filled by the boundary conditions, like ghost cells.

The field is in units in which the magnetic pressure is `|b|^2 / 2`, as in Quokka
(Heaviside-Lorentz, `b = B / sqrt(4 pi)` in Gaussian units). The cell-centred
total energy `sim.U[IEGAS]` includes the magnetic energy `|b_cc|^2 / 2`, with
`b_cc` the average of a cell's two faces along each direction
([`magnetic_energy`](@ref)).
"""
struct MagneticField{T<:AbstractFloat,A<:AbstractArray{T,4}}
    b::NTuple{3,A}
    # o[d]: the step from a cell's low face along `d` to its high face, zero where
    # `d` is inactive
    o::NTuple{3,NTuple{3,Int}}
end
MagneticField(b::NTuple{3,A}, o::NTuple{3,NTuple{3,Int}}) where {T,A<:AbstractArray{T,4}} =
    MagneticField{T,A}(b, o)

# The field with its three arrays where `backend` runs (`on_backend`).
_field_to(backend::AbstractBackend, B::MagneticField) =
    MagneticField(map(A -> to_backend(backend, A), B.b), B.o)

function MagneticField(g::CartesianGrid{T}) where {T}
    o = ntuple(d -> g.active[d] ? ntuple(e -> Int(e == d), 3) : (0, 0, 0), 3)
    b = ntuple(d -> zeros(T, 1, ntuple(e -> g.dims[e] + o[d][e], 3)...), 3)
    return MagneticField(b, o)
end

# The field with host arrays, to be read on the host (`_host_array`).
_host_field(::Nothing) = nothing
_host_field(B::MagneticField) = MagneticField(map(_host_array, B.b), B.o)

Base.getindex(B::MagneticField, d::Integer) = B.b[d]
Base.eltype(::MagneticField{T}) where {T} = T

"""
    cell_centred_field(B, d, i, j, k)

Component `d` of the cell-centred field of cell `(i, j, k)`: the average of its
low and high face along `d`. Along an inactive direction the two are the same face.
"""
@inline function cell_centred_field(B::MagneticField, d::Integer, i, j, k)
    A = B.b[d]
    o = B.o[d]
    @inbounds return (A[1, i, j, k] + A[1, i+o[1], j+o[2], k+o[3]]) / 2
end

"""
    magnetic_energy(B, i, j, k)

The magnetic energy density `|b_cc|^2 / 2` of cell `(i, j, k)`, from the
cell-centred field ([`cell_centred_field`](@ref)), as Quokka takes it. It is the
part of the cell's total energy that is neither kinetic nor internal, so every
place that takes the internal energy as `E - E_kin` subtracts it as well, and
every place that writes `E = E_int + E_kin` adds it back.

`B === nothing`, a simulation without MHD, gives `false`, a zero of every float
type: `x - false` is `x`, so the hydrodynamic paths keep their numbers.
"""
@inline magnetic_energy(::Nothing, i, j, k) = false

@inline function magnetic_energy(B::MagneticField, i, j, k)
    b1 = cell_centred_field(B, 1, i, j, k)
    b2 = cell_centred_field(B, 2, i, j, k)
    b3 = cell_centred_field(B, 3, i, j, k)
    return (b1 * b1 + b2 * b2 + b3 * b3) / 2
end

"""
    fast_magnetosonic_speed(gamma, rho, P, bn, bt1, bt2)

The fast magnetosonic speed for propagation along the direction of `bn`, with
`bt1`, `bt2` the two transverse components: Quokka's `FastMagnetoSonicSpeed`
(`HydroState.hpp`), with `gamma P` for the square of the sound speed times `rho`.
"""
@inline function fast_magnetosonic_speed(gamma::T, rho::T, P::T, bn::T, bt1::T,
                                         bt2::T) where {T}
    gp = gamma * P
    btsq = bt1 * bt1 + bt2 * bt2
    bsq = bn * bn + btsq
    bpg = bsq + gp
    bmg = bsq - gp
    return _sqrt(T(0.5) * (bpg + _sqrt(bmg * bmg + 4 * gp * btsq)) / rho)
end

# --- boundary conditions -----------------------------------------------------

"""
    check_mhd_boundaries(boundaries)

Throw an `ArgumentError` unless every face of `boundaries` is [`Periodic`](@ref)
or [`Outflow`](@ref), the two conditions the face-centred field has.
"""
function check_mhd_boundaries(b::Boundaries)
    for dir in 1:3, side in 1:2
        bc = facebc(b, dir, side)
        bc isa Union{Periodic,Outflow} ||
            throw(ArgumentError("MHD supports Periodic and Outflow boundaries only, got " *
                                "$(nameof(typeof(bc))) on side $side of direction $dir"))
    end
    return nothing
end

"""
    fill_ghosts!(B::MagneticField, boundaries, grid)

Fill the ghost faces of all three field components, one boundary at a time. Across
a component's own direction its faces are laid out like cells, and
[`fill_face!`](@ref) fills them as it fills cells. Along it there is one more face
than cells:

  - [`Periodic`](@ref): face `hi + 1` is face `lo`, so ghost face `lo - m` is
    face `hi + 1 - m` and ghost face `hi + 1 + m` is face `lo + m`. Faces `lo` and
    `hi + 1` are both evolved, and stay equal because their updates read the same
    numbers.
  - [`Outflow`](@ref): the transverse components are copied from the boundary
    row, and the normal component is integrated outward from the boundary face so
    that `div b = 0` in every ghost cell, as Quokka's MHD diode condition
    (`applyMHDDiodeBC`) does for an outflowing boundary. A copied normal face would
    leave a ghost cell a divergence wherever the transverse field varies along the
    boundary, and the field of a static equilibrium out of balance there.

Only these two are defined; [`check_mhd_boundaries`](@ref) refuses the others
when the simulation is built. The ghost cells of the gas state then need
[`mhd_ghost_energy!`](@ref).
"""
function fill_ghosts!(B::MagneticField{T}, b::Boundaries, g::CartesianGrid;
                      backend::AbstractBackend=CPUThreads()) where {T}
    for dir in 1:3
        g.active[dir] || continue
        for side in 1:2
            bc = facebc(b, dir, side)
            # the components across `dir` first: the normal one is integrated from them
            for d in 1:3
                d == dir || _fill_face!(backend, B.b[d], bc, g, dir, side, zero(T), 0)
            end
            _fill_normal_faces!(backend, B, bc, g, dir, side)
        end
    end
    return B
end

# On the CPU the faces are filled by slab copies and a loop over the boundary plane;
# any other backend launches the cell kernels below, which store the same numbers.
_fill_normal_faces!(::CPUThreads, B::MagneticField, bc::Periodic, g::CartesianGrid, dir::Int,
                    side::Int) = _fill_normal_faces!(B, bc, g, dir, side)
_fill_normal_faces!(::CPUThreads, B::MagneticField, bc::Outflow, g::CartesianGrid, dir::Int,
                    side::Int) = _fill_normal_faces!(B, bc, g, dir, side)

function _fill_normal_faces!(backend::AbstractBackend, B::MagneticField, ::Periodic,
                             g::CartesianGrid, dir::Int, side::Int)
    ng, lo, hi = g.ng[dir], g.lo[dir], g.hi[dir]
    A = B.b[dir]
    ghosts = side == 1 ? ((lo - ng):(lo - 1)) : ((hi + 2):(hi + 1 + ng))
    box = ntuple(d -> d == dir ? ghosts : (1:size(A, d + 1)), Val(3))
    if dir == 1
        _launch_periodic_faces!(backend, box, A, Val(1), side, lo, hi)
    elseif dir == 2
        _launch_periodic_faces!(backend, box, A, Val(2), side, lo, hi)
    else
        _launch_periodic_faces!(backend, box, A, Val(3), side, lo, hi)
    end
    return nothing
end

@inline function _launch_periodic_faces!(backend, box, A, d::Val, side, lo, hi)
    if side == 1
        launch!(backend, box, _periodic_face!, A, d, Val(1), lo, hi)
    else
        launch!(backend, box, _periodic_face!, A, d, Val(2), lo, hi)
    end
    return nothing
end

# One ghost face normal to `D` beyond a periodic boundary: the face the slab copies of
# `_fill_normal_faces!` leave there, found at once. With `n = hi - lo + 1` cells, ghost
# face `lo - m` is face `hi + 1 - m`, which is itself a ghost face filled `n` faces
# earlier when `m > n`, so it is face `hi - mod(m - 1, n)`; and ghost face `hi + 1 + m`
# is face `lo + 1 + mod(m - 1, n)`, which for `m = n` is the evolved face `hi + 1`.
@inline function _periodic_face!(i, j, k, A, ::Val{D}, ::Val{S}, lo, hi) where {D,S}
    idx = D == 1 ? i : D == 2 ? j : k
    n = hi - lo + 1
    s = S == 1 ? hi - mod(lo - 1 - idx, n) : lo + 1 + mod(idx - hi - 2, n)
    si, sj, sk = D == 1 ? (s, j, k) : D == 2 ? (i, s, k) : (i, j, s)
    @inbounds A[1, i, j, k] = A[1, si, sj, sk]
    return nothing
end

function _fill_normal_faces!(backend::AbstractBackend, B::MagneticField, ::Outflow,
                             g::CartesianGrid, dir::Int, side::Int)
    # one work-item per column of ghost faces, which it integrates outward in order
    c = side == 1 ? g.lo[dir] : g.hi[dir]
    box = ntuple(e -> e == dir ? (c:c) : (1:g.dims[e]), Val(3))
    args = (B, g.active, g.dx, g.ng[dir])
    if dir == 1
        side == 1 ? launch!(backend, box, _outflow_faces!, args..., Val(1), Val(1)) :
                    launch!(backend, box, _outflow_faces!, args..., Val(1), Val(2))
    elseif dir == 2
        side == 1 ? launch!(backend, box, _outflow_faces!, args..., Val(2), Val(1)) :
                    launch!(backend, box, _outflow_faces!, args..., Val(2), Val(2))
    else
        side == 1 ? launch!(backend, box, _outflow_faces!, args..., Val(3), Val(1)) :
                    launch!(backend, box, _outflow_faces!, args..., Val(3), Val(2))
    end
    return nothing
end

# The column of ghost faces normal to `D` beyond an outflow boundary, from the boundary
# cell `(i, j, k)` outward: the arithmetic of the host `_fill_normal_faces!`, with the
# face just stored carried in a register rather than loaded back (see `launch!`).
@inline function _outflow_faces!(i, j, k, B::MagneticField{T}, active, dx, ng, ::Val{D},
                                 ::Val{S}) where {T,D,S}
    A = B.b[D]
    o = B.o[D]
    sgn = S == 1 ? -1 : 1
    @inbounds begin
        prev = S == 1 ? A[1, i, j, k] : A[1, i+o[1], j+o[2], k+o[3]]
        for m in 1:ng
            ci = D == 1 ? i + sgn * m : i
            cj = D == 2 ? j + sgn * m : j
            ck = D == 3 ? k + sgn * m : k
            divt = zero(T)
            for t in 1:3
                (t == D || !active[t]) && continue
                ot = B.o[t]
                Bt = B.b[t]
                divt += (Bt[1, ci+ot[1], cj+ot[2], ck+ot[3]] - Bt[1, ci, cj, ck]) / dx[t]
            end
            prev = prev - sgn * dx[D] * divt
            if S == 1          # the new face is the cell's low face
                A[1, ci, cj, ck] = prev
            else
                A[1, ci+o[1], cj+o[2], ck+o[3]] = prev
            end
        end
    end
    return nothing
end

function _fill_normal_faces!(B::MagneticField, ::Periodic, g::CartesianGrid, dir::Int, side::Int)
    A = B.b[dir]
    lo, hi = g.lo[dir], g.hi[dir]
    for m in 1:g.ng[dir]
        if side == 1
            copyto!(_slab(A, dir, lo - m), _slab(A, dir, hi + 1 - m))
        else
            copyto!(_slab(A, dir, hi + 1 + m), _slab(A, dir, lo + m))
        end
    end
    return nothing
end

# Quokka's step 2 of `applyMHDDiodeBC`: from the boundary face outward, each ghost
# cell's new normal face closes `div b = 0` with the transverse faces of that cell,
# `b_new = b_known - s dx (sum_t (b_t[high] - b_t[low]) / dx_t)`, `s` the outward sign.
function _fill_normal_faces!(B::MagneticField{T}, ::Outflow, g::CartesianGrid, dir::Int,
                             side::Int) where {T}
    A = B.b[dir]
    o = B.o[dir]
    sgn = side == 1 ? -1 : 1
    across = ntuple(e -> e == dir ? (1:1) : (1:g.dims[e]), 3)
    @inbounds for m in 1:g.ng[dir]
        c = side == 1 ? g.lo[dir] - m : g.hi[dir] + m
        for I in CartesianIndices(across)
            i, j, k = Base.setindex(Tuple(I), c, dir)
            divt = zero(T)
            for t in 1:3
                (t == dir || !g.active[t]) && continue
                ot = B.o[t]
                Bt = B.b[t]
                divt += (Bt[1, i+ot[1], j+ot[2], k+ot[3]] - Bt[1, i, j, k]) / g.dx[t]
            end
            if side == 1          # the new face is the cell's low face
                A[1, i, j, k] = A[1, i+o[1], j+o[2], k+o[3]] - sgn * g.dx[dir] * divt
            else
                A[1, i+o[1], j+o[2], k+o[3]] = A[1, i, j, k] - sgn * g.dx[dir] * divt
            end
        end
    end
    return nothing
end

"""
    mhd_ghost_energy!(U, B, boundaries, grid)

Give every ghost cell beyond an [`Outflow`](@ref) boundary the internal energy of
the interior cell it was copied from, by replacing that cell's magnetic energy in
the copied total energy with the ghost cell's own: Quokka's step 3 of
`applyMHDDiodeBC`. Its ghost faces differ from the source cell's (the normal one
is integrated, see [`fill_ghosts!`](@ref)), so a plain copy of the total energy
would give the ghost cell another pressure. Call it after the ghost cells of `U`
and the ghost faces of `B` are filled. Without an outflow boundary it does nothing:
a periodic ghost cell's faces are images of its source's, and so is its energy.
"""
function mhd_ghost_energy!(U::AbstractArray{T,4}, B::MagneticField{T}, b::Boundaries,
                           g::CartesianGrid; backend::AbstractBackend=CPUThreads()) where {T}
    outflow = ntuple(d -> g.active[d] && (facebc(b, d, 1) isa Outflow || facebc(b, d, 2) isa Outflow), 3)
    any(outflow) || return U
    launch!(backend, (1:g.dims[1], 1:g.dims[2], 1:g.dims[3]), _ghost_energy_cell!, U, B, b, g)
    return U
end

@inline function _ghost_energy_cell!(i, j, k, U, B, b, g)
    si, sj, sk = _ghost_source(g, b, i, j, k)
    (si, sj, sk) == (i, j, k) && return nothing
    @inbounds U[IEGAS, i, j, k] += magnetic_energy(B, i, j, k) - magnetic_energy(B, si, sj, sk)
    return nothing
end

# The interior cell whose state the ghost fill copied into cell (i, j, k): along each
# direction, a periodic ghost index wraps and an outflow one clamps to the boundary
# cell. Interior cells are their own source.
@inline function _ghost_source(g::CartesianGrid, b::Boundaries, i, j, k)
    idx = (i, j, k)
    return ntuple(Val(3)) do d
        x = idx[d]
        lo, hi = g.lo[d], g.hi[d]
        if x < lo
            facebc(b, d, 1) isa Periodic ? x + g.n[d] : lo
        elseif x > hi
            facebc(b, d, 2) isa Periodic ? x - g.n[d] : hi
        else
            x
        end
    end
end

# --- initial conditions and diagnostics ---------------------------------------

# The coordinate of face index `idx` along an active direction `e`, written out
# rather than as a cell centre minus half a cell, so that a face at `x = 0.5`
# is at 0.5 exactly.
@inline _face_coord(g::CartesianGrid, e::Int, idx::Integer) = g.xlo[e] + (idx - g.lo[e]) * g.dx[e]

# The centre of face (i, j, k) normal to `d`, and of edge (i, j, k) along `w`: on
# the low face along every active direction the point is staggered in, and at the
# cell centre along the others.
@inline function _staggered_point(g::CartesianGrid, stag::NTuple{3,Bool}, i, j, k)
    c = cellcenter(g, i, j, k)
    idx = (i, j, k)
    return ntuple(e -> stag[e] && g.active[e] ? _face_coord(g, e, idx[e]) : c[e], 3)
end
@inline face_center(g::CartesianGrid, d::Int, i, j, k) =
    _staggered_point(g, ntuple(e -> e == d, 3), i, j, k)
@inline edge_center(g::CartesianGrid, w::Int, i, j, k) =
    _staggered_point(g, ntuple(e -> e != w, 3), i, j, k)

# The interior faces normal to `D` of `_set_face_field!`, from the key `K`. `D` and `K` are
# types, and `A` a type parameter, so that every call infers: with `d` a loop variable,
# Julia 1.10 allocated 4 kB per cell here.
function _set_faces!(f::F, B::MagneticField{T}, A::P, g::CartesianGrid{T}, ::Val{D},
                     key::Val{K}) where {F,T,P,D,K}
    d1, d2 = _tdir1(Val(D)), _tdir2(Val(D))
    o, o1, o2 = B.o[D], B.o[d1], B.o[d2]
    Bd = B.b[D]
    for k in g.lo[3]:(g.hi[3] + o[3]), j in g.lo[2]:(g.hi[2] + o[2]), i in g.lo[1]:(g.hi[1] + o[1])
        val = T(_field(f(face_center(g, D, i, j, k)...), key, zero(T)))
        if A !== nothing
            val += (_edge_potential(A, g, d2, i + o1[1], j + o1[2], k + o1[3]) -
                    _edge_potential(A, g, d2, i, j, k)) / g.dx[d1] -
                   (_edge_potential(A, g, d1, i + o2[1], j + o2[2], k + o2[3]) -
                    _edge_potential(A, g, d1, i, j, k)) / g.dx[d2]
        end
        Bd[1, i, j, k] = val
    end
    return nothing
end
# The component of `A` along the edge (i, j, k) that runs along `w`.
@inline _edge_potential(A::P, g::CartesianGrid{T}, w::Int, i, j, k) where {P,T} =
    T(A(edge_center(g, w, i, j, k)...)[w])

# Fill the interior faces of `B` from `f(x, y, z)`'s keys `bx`, `by`, `bz`, evaluated
# at each face centre, plus the discrete curl of `A(x, y, z) -> (Ax, Ay, Az)`
# evaluated at the edge centres, then the ghost faces. The curl is the one the
# induction update takes of the EMF, so the divergence of its part is zero to
# round-off; the keys give a field whose divergence is exactly zero when `b_d`
# does not vary along `d`, a uniform field included.
function _set_face_field!(f::F, B::MagneticField{T}, A, g::CartesianGrid{T},
                          b::Boundaries) where {F,T}
    _set_faces!(f, B, A, g, Val(1), Val(:bx))
    _set_faces!(f, B, A, g, Val(2), Val(:by))
    _set_faces!(f, B, A, g, Val(3), Val(:bz))
    # Along a periodic direction face hi + 1 is face lo: make the two the same number,
    # which `f` or `A` evaluated at both ends of the box gives only to round-off.
    for d in 1:3
        g.active[d] && facebc(b, d, 1) isa Periodic || continue
        copyto!(_slab(B.b[d], d, g.hi[d] + 1), _slab(B.b[d], d, g.lo[d]))
    end
    fill_ghosts!(B, b, g)
    return B
end

"""
    divergence_b(sim) -> Array{T,3}

The discrete divergence `sum_d (b_d[high face] - b_d[low face]) / dx_d` of every
interior cell, the quantity constrained transport keeps at round-off. Directions
that are inactive contribute nothing.
"""
function divergence_b(sim)
    B = sim.B
    B === nothing && throw(ArgumentError("divergence_b needs a simulation with mhd = true"))
    g = sim.grid
    T = eltype(g)
    out = similar(B.b[1], T, g.n...)
    launch!(sim.hw.backend, interior_box(g), _divergence_b_cell!, out, B, g.dx, g.ng)
    return Array(out)
end

@inline function _divergence_b_cell!(i, j, k, out, B::MagneticField{T}, dx, ng) where {T}
    s = zero(T)
    @inbounds for d in 1:3
        o = B.o[d]
        s += (B.b[d][1, i+o[1], j+o[2], k+o[3]] - B.b[d][1, i, j, k]) / dx[d]
    end
    @inbounds out[i-ng[1], j-ng[2], k-ng[3]] = s
    return nothing
end
