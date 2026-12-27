# Boundary conditions.
#
# A boundary condition only ever has to fill ghost cells. Because the momentum
# component for direction `d` lives at index `d + 1` in the hydro state vector
# and at `d + 1` *within each group* of the radiation state vector, the same
# code serves both systems: see the stride in the reflecting condition below.

"""
    BoundaryCondition

Supertype for boundary conditions. Built-in conditions are [`Periodic`](@ref),
[`Outflow`](@ref), [`Reflecting`](@ref), [`Fixed`](@ref) and [`FunctionBC`](@ref).

To add your own, define

```julia
struct MyBC <: Honghu.BoundaryCondition end
Honghu.fill_face!(A, ::MyBC, grid, dir::Int, side::Int, t) = ...
```

where `side` is `1` for the low face and `2` for the high face, and `A` is the
`(nvar, i, j, k)` state array whose ghost cells must be written. Such a condition
runs on the CPU only; on a device ([`on_backend`](@ref)) write it as a
[`FunctionBC`](@ref), which runs there as a cell kernel.
"""
abstract type BoundaryCondition end

"""
    Periodic()

Wrap around to the opposite side of the domain.
"""
struct Periodic <: BoundaryCondition end

"""
    Outflow()

Zero-gradient (transmissive) condition: copy the adjacent interior cell.
"""
struct Outflow <: BoundaryCondition end

"""
    Reflecting()

Mirror the interior state and flip the sign of the normal momentum (hydro) or
the normal radiation flux of every frequency group (radiation).
"""
struct Reflecting <: BoundaryCondition end

"""
    Fixed(state)

Hold the ghost cells at a constant *conserved* state. `state` is a tuple or
`SVec` covering the whole state vector: `NHYDRO + nscalars` values on a hydro
boundary (the conserved `rho * X_s` of each mass scalar after the five gas
variables), and on a radiation boundary `NRAD * ngroups`, the groups contiguous
and four components each, so a two-group state is

    (E₁, Fx₁, Fy₁, Fz₁, E₂, Fx₂, Fy₂, Fz₂)

This is the one place a multigroup problem has to write its group structure out
by hand -- nothing splits a boundary state the way `set_initial_conditions!`
splits a scalar `Erad` -- and a state of the wrong length is a
`DimensionMismatch` at the first ghost fill, not a silent grey boundary.
`Honghu.Problems.marshak_vaytet` builds one from [`planck_fractions`](@ref) and
is the worked example.

Used e.g. to drive a Marshak wave by imposing an incident radiation energy
density and flux at the low-x face.
"""
struct Fixed{N,T} <: BoundaryCondition
    state::SVec{N,T}
end

Fixed(state::Tuple) = Fixed(SVec(promote(float.(state)...)))
Fixed(state::AbstractVector) = Fixed(Tuple(state))

"""
    FunctionBC(f)

Hold the ghost cells at a *conserved* state computed from position and time,
`f(x, y, z, t) -> NTuple` or `SVec` of length `NHYDRO + nscalars` on a hydro
boundary and `NRAD * ngroups` on a radiation one, with the same
group-contiguous layout [`Fixed`](@ref) documents.

The time-dependent counterpart of [`Fixed`](@ref), which ignores the `t` it is
handed. Covers a driven inflow, a source that switches on, or a boundary profile
that varies across the face:

```julia
# a beam whose intensity ramps up over one light-crossing time (one group)
FunctionBC((x, y, z, t) -> (min(t, 1.0), 0.999 * min(t, 1.0), 0.0, 0.0))
```

`f` is called once per ghost cell per fill, so it should be cheap. On the CPU it is
not in the cell loop and need not be allocation-free. On a device
([`on_backend`](@ref)) it is called inside a cell kernel, so there it must be
`isbits` (a function, or a closure or callable struct holding only numbers and
tuples), allocate nothing and compile for the device. A closure over an array is
refused there. A callable struct that reads a table can run: give it a method of
`Honghu._map_tables` that rebuilds it with its arrays moved, as the boundary of
`Honghu.Problems.bonnor_ebert` has. A field for the host only (a name, say) also needs a
method of `Honghu._kernel_form` that returns the struct with `nothing` there. The types of
both fields must be parameters of the struct.
"""
struct FunctionBC{F} <: BoundaryCondition
    f::F
end

# The tables of its function where a kernel reads them (`_map_tables`, `tables.jl`).
_map_tables(g, bc::FunctionBC) = FunctionBC(_map_tables(g, bc.f))
_kernel_form(bc::FunctionBC) = FunctionBC(_kernel_form(bc.f))

"""
    Boundaries(x, y, z)
    Boundaries(bc)

Boundary conditions for the three directions. Each of `x`, `y`, `z` is a
`(low, high)` tuple of [`BoundaryCondition`](@ref)s; the single-argument form
applies `bc` to all six faces.

```julia
Boundaries(Periodic())
Boundaries((Outflow(), Outflow()), (Periodic(), Periodic()), (Periodic(), Periodic()))
```
"""
struct Boundaries{X,Y,Z}
    x::X
    y::Y
    z::Z
end

Boundaries(bc::BoundaryCondition) = Boundaries((bc, bc), (bc, bc), (bc, bc))
Boundaries(; x=(Outflow(), Outflow()), y=x, z=y) = Boundaries(x, y, z)

_map_tables(g, b::Boundaries) = Boundaries(map(bc -> _map_tables(g, bc), b.x),
                                           map(bc -> _map_tables(g, bc), b.y),
                                           map(bc -> _map_tables(g, bc), b.z))

@inline facebc(b::Boundaries, dir::Int, side::Int) =
    dir == 1 ? b.x[side] : dir == 2 ? b.y[side] : b.z[side]

# A view of the slab of constant index `idx` along direction `dir`.
@inline function _slab(A::AbstractArray{T,4}, dir::Int, idx::Int) where {T}
    if dir == 1
        return view(A, :, idx, :, :)
    elseif dir == 2
        return view(A, :, :, idx, :)
    else
        return view(A, :, :, :, idx)
    end
end

"""
    fill_ghosts!(A, boundaries, grid, t = 0; momentum_blocks = size(A, 1) ÷ NRAD)

Fill every ghost cell of the state array `A` according to `boundaries`.
Inactive directions are skipped.

`momentum_blocks` is how many `NRAD`-long blocks of `A` have the normal momentum
or flux that [`Reflecting`](@ref) flips at row `dir + 1` of the block. The
default, one block per group, is right for a radiation array and for a bare
five-variable hydro array. A hydro array that carries mass scalars after its
five rows is `NHYDRO + nscalars` long, and the default would count a scalar row
as part of a second block and flip it; the simulation passes
`momentum_blocks = 1` for `sim.U`, and so should any caller that fills the
ghosts of such an array.
"""
function fill_ghosts!(A::AbstractArray{T,4}, b::Boundaries, g::CartesianGrid, t=zero(T);
                      momentum_blocks::Integer=size(A, 1) ÷ NRAD,
                      backend::AbstractBackend=CPUThreads()) where {T}
    for dir in 1:3
        g.active[dir] || continue
        _fill_face!(backend, A, facebc(b, dir, 1), g, dir, 1, t, momentum_blocks)
        _fill_face!(backend, A, facebc(b, dir, 2), g, dir, 2, t, momentum_blocks)
    end
    return A
end

# On the CPU a face is filled by whole-slab copies. Any other backend launches one
# cell kernel per face for the conditions that have one (`_ghost_cell!`), which
# copies the same numbers; the others fall back to `fill_face!`, which only a host
# array can run.
@inline _fill_face!(::CPUThreads, A, bc, g, dir, side, t, momentum_blocks) =
    _fill_face!(A, bc, g, dir, side, t, momentum_blocks)
@inline _fill_face!(::AbstractBackend, A, bc, g, dir, side, t, momentum_blocks) =
    _fill_face!(A, bc, g, dir, side, t, momentum_blocks)
function _fill_face!(backend::AbstractBackend, A, bc::Union{Periodic,Outflow,Reflecting},
                     g::CartesianGrid, dir::Int, side::Int, t, momentum_blocks)
    ng, lo, hi = g.ng[dir], g.lo[dir], g.hi[dir]
    ghosts = side == 1 ? ((lo - ng):(lo - 1)) : ((hi + 1):(hi + ng))
    # across the face, the whole array: a face-centred field has one more face than cells
    box = ntuple(d -> d == dir ? ghosts : (1:size(A, d + 1)), Val(3))
    nflip = Int(momentum_blocks)
    if dir == 1
        _launch_ghosts!(backend, box, A, bc, Val(1), side, lo, hi, nflip)
    elseif dir == 2
        _launch_ghosts!(backend, box, A, bc, Val(2), side, lo, hi, nflip)
    else
        _launch_ghosts!(backend, box, A, bc, Val(3), side, lo, hi, nflip)
    end
    return nothing
end

# The side is lifted to a type here, so the kernel tests no run-time flag.
@inline function _launch_ghosts!(backend, box, A, bc, d::Val, side, lo, hi, nflip)
    if side == 1
        launch!(backend, box, _ghost_cell!, A, bc, d, Val(1), lo, hi, nflip, Val(size(A, 1)))
    else
        launch!(backend, box, _ghost_cell!, A, bc, d, Val(2), lo, hi, nflip, Val(size(A, 1)))
    end
    return nothing
end
_fill_face!(::CPUThreads, A, bc::Union{Periodic,Outflow,Reflecting}, g::CartesianGrid,
            dir::Int, side::Int, t, momentum_blocks) =
    _fill_face!(A, bc, g, dir, side, t, momentum_blocks)

# A face held at a state, constant (`Fixed`) or of position and time (`FunctionBC`): one
# cell kernel over the face's ghost cells, each computing its state on the spot, as
# `fill_face!` does slab by slab on the CPU. The number of rows is checked here, on the
# host, where a mismatch can be reported, before the kernel stores them; a function whose
# table is on the device cannot be called here, and `on_backend` has checked it.
function _fill_face!(backend::AbstractBackend, A::AbstractArray{T,4}, bc::Union{Fixed,FunctionBC},
                     g::CartesianGrid, dir::Int, side::Int, t, momentum_blocks) where {T}
    ng, lo, hi = g.ng[dir], g.lo[dir], g.hi[dir]
    ghosts = side == 1 ? ((lo - ng):(lo - 1)) : ((hi + 1):(hi + ng))
    box = ntuple(d -> d == dir ? ghosts : (1:size(A, d + 1)), Val(3))
    isbits(bc) && _check_rows(bc, size(A, 1), g, (first(box[1]), first(box[2]), first(box[3])), t)
    launch!(backend, box, _held_ghost_cell!, A, bc, g, t, Val(size(A, 1)))
    return nothing
end
_fill_face!(::CPUThreads, A::AbstractArray{T,4}, bc::Union{Fixed,FunctionBC},
            g::CartesianGrid, dir::Int, side::Int, t, momentum_blocks) where {T} =
    _fill_face!(A, bc, g, dir, side, t, momentum_blocks)

_check_rows(::Fixed{N}, nv, g, cell, t) where {N} = N == nv ||
    throw(DimensionMismatch("Fixed boundary has $N components but the state has $nv"))
function _check_rows(bc::FunctionBC, nv, g, cell, t)
    m = length(bc.f(cellcenter(g, cell...)..., t))
    m == nv ||
        throw(DimensionMismatch("FunctionBC returned $m components but the state has $nv"))
    return nothing
end

# One ghost cell of a held face: the state of `fill_face!`, every row converted as it does.
@inline _held_state(bc::Fixed, g, i, j, k, t) = bc.state
@inline function _held_state(bc::FunctionBC, g, i, j, k, t)
    x, y, z = cellcenter(g, i, j, k)
    return bc.f(x, y, z, t)
end
@inline function _held_ghost_cell!(i, j, k, A::AbstractArray{T}, bc, g, t, ::Val{N}) where {T,N}
    s = _held_state(bc, g, i, j, k, t)
    _store_rows!(A, ntuple(n -> T(s[n]), Val(N)), i, j, k)
    return nothing
end

# The index along the face's direction of the cell a ghost cell copies, an interior
# cell always, so that every ghost cell of a face can be filled at once. The slab
# copies of `fill_face!` and `_reflect!` copy the same numbers. A periodic face with
# more ghost cells than interior cells wraps more than once: the slab copies read a
# ghost cell filled by an earlier copy, holding the periodic image that `mod` reads
# directly, where `idx ± n` would read a ghost cell of the same launch.
@inline _ghost_source(::Periodic, idx, ::Val, lo, hi) = lo + mod(idx - lo, hi - lo + 1)
@inline _ghost_source(::Outflow, idx, ::Val{1}, lo, hi) = lo
@inline _ghost_source(::Outflow, idx, ::Val{2}, lo, hi) = hi
@inline _ghost_source(::Reflecting, idx, ::Val{1}, lo, hi) = 2lo - 1 - idx
@inline _ghost_source(::Reflecting, idx, ::Val{2}, lo, hi) = 2hi + 1 - idx

# Whether row `n` of a ghost cell is negated: on a reflecting wall the normal component
# of each of the first `nflip` blocks of `NRAD` rows, as `_reflect!` does; elsewhere none,
# decided by the condition's type.
@inline function _flips(::Reflecting, n, ::Val{D}, nflip) where {D}
    m = n - D - 1
    return m >= 0 && m % NRAD == 0 && m ÷ NRAD < nflip
end
@inline _flips(bc, n, ::Val, nflip) = false

# One ghost cell of a face along `D`: every row copied from its source cell. The row
# count is a type, so that the loop unrolls on a device.
@inline function _ghost_cell!(i, j, k, A, bc, d::Val{D}, side::Val, lo, hi, nflip,
                              ::Val{N}) where {D,N}
    s = _ghost_source(bc, D == 1 ? i : D == 2 ? j : k, side, lo, hi)
    si, sj, sk = D == 1 ? (s, j, k) : D == 2 ? (i, s, k) : (i, j, s)
    @inbounds for n in 1:N
        v = A[n, si, sj, sk]
        A[n, i, j, k] = _flips(bc, n, d, nflip) ? -v : v
    end
    return nothing
end

# Only a reflecting wall needs to know the layout of `A`; every other condition
# is the public `fill_face!`, so a user-defined `BoundaryCondition` keeps the
# six-argument method it has always had to supply.
@inline _fill_face!(A, bc, g, dir, side, t, momentum_blocks) =
    fill_face!(A, bc, g, dir, side, t)
@inline _fill_face!(A, ::Reflecting, g, dir, side, t, momentum_blocks) =
    _reflect!(A, g, dir, side, momentum_blocks)

"""
    fill_face!(A, bc, grid, dir, side, t)

Fill the `grid.ng[dir]` ghost cells on one face. `side == 1` is the low face,
`side == 2` the high face.
"""
function fill_face! end

function fill_face!(A::AbstractArray{T,4}, ::Periodic, g::CartesianGrid, dir::Int, side::Int, t) where {T}
    ng, lo, hi = g.ng[dir], g.lo[dir], g.hi[dir]
    for m in 1:ng
        if side == 1
            copyto!(_slab(A, dir, lo - m), _slab(A, dir, hi + 1 - m))
        else
            copyto!(_slab(A, dir, hi + m), _slab(A, dir, lo - 1 + m))
        end
    end
    return nothing
end

function fill_face!(A::AbstractArray{T,4}, ::Outflow, g::CartesianGrid, dir::Int, side::Int, t) where {T}
    ng, lo, hi = g.ng[dir], g.lo[dir], g.hi[dir]
    src = side == 1 ? lo : hi
    for m in 1:ng
        dst = side == 1 ? lo - m : hi + m
        copyto!(_slab(A, dir, dst), _slab(A, dir, src))
    end
    return nothing
end

function fill_face!(A::AbstractArray{T,4}, ::Reflecting, g::CartesianGrid, dir::Int, side::Int, t) where {T}
    _reflect!(A, g, dir, side, size(A, 1) ÷ NRAD)
end

# Mirror the interior and flip the normal momentum (hydro) / normal flux of every
# group (radiation). The radiation state stores `NRAD` components per group
# contiguously, so the normal flux of group `gr` is at `NRAD*(gr-1) + dir + 1`,
# and `momentum_blocks` of them are flipped. It is a count rather than a stride
# over the rows because a hydro array may carry scalars after its five rows, and
# a stride would flip a scalar row whenever `dir + 1 + NRAD*m` landed on one.
function _reflect!(A::AbstractArray{T,4}, g::CartesianGrid, dir::Int, side::Int,
                   momentum_blocks::Integer) where {T}
    ng, lo, hi = g.ng[dir], g.lo[dir], g.hi[dir]
    for m in 1:ng
        dst = side == 1 ? lo - m : hi + m
        src = side == 1 ? lo + m - 1 : hi - m + 1
        d = _slab(A, dir, dst)
        copyto!(d, _slab(A, dir, src))
        for blk in 1:momentum_blocks
            nflip = dir + 1 + NRAD * (blk - 1)
            @views d[nflip, :, :] .= .-d[nflip, :, :]
        end
    end
    return nothing
end

function fill_face!(A::AbstractArray{T,4}, bc::FunctionBC, g::CartesianGrid, dir::Int,
                    side::Int, t) where {T}
    nv = size(A, 1)
    others = dir == 1 ? (2, 3) : dir == 2 ? (1, 3) : (1, 2)
    for m in 1:g.ng[dir]
        idx = side == 1 ? g.lo[dir] - m : g.hi[dir] + m
        for kk in 1:g.dims[others[2]], jj in 1:g.dims[others[1]]
            sub = ntuple(3) do d
                d == dir ? idx : (d == others[1] ? jj : kk)
            end
            x, y, z = cellcenter(g, sub[1], sub[2], sub[3])
            s = bc.f(x, y, z, t)
            length(s) == nv ||
                throw(DimensionMismatch("FunctionBC returned $(length(s)) components but the state has $nv"))
            @inbounds for n in 1:nv
                A[n, sub[1], sub[2], sub[3]] = T(s[n])
            end
        end
    end
    return nothing
end

function fill_face!(A::AbstractArray{T,4}, bc::Fixed{N}, g::CartesianGrid, dir::Int, side::Int, t) where {T,N}
    size(A, 1) == N ||
        throw(DimensionMismatch("Fixed boundary has $N components but the state has $(size(A,1))"))
    ng, lo, hi = g.ng[dir], g.lo[dir], g.hi[dir]
    for m in 1:ng
        dst = side == 1 ? lo - m : hi + m
        d = _slab(A, dir, dst)
        for n in 1:N
            @views fill!(d[n, :, :], T(bc.state[n]))
        end
    end
    return nothing
end
