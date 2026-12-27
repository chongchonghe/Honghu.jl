# Cell-centred geometric multigrid for the Poisson equation, `L phi = b`.
#
# `L` is the (2D+1)-point Laplacian on the cell centres of a uniform grid, each
# active direction with its own cell size. A direction is periodic or Dirichlet;
# Dirichlet faces hold a given value (zero unless the caller sets `bval`), imposed
# through a ghost cell that is the polynomial through the face value and the first
# interior cells, as AMReX's `MLCellLinOp` does it (`maxorder`). This file knows
# no physics: `src/gravity.jl` builds the right-hand side and `src/openbc.jl` uses
# two of these solvers for isolated boundaries.
#
# The method is AMReX's MLMG on one level, in correction form: the residual of the
# solution is computed with the real boundary values, and the V-cycle solves for a
# correction with homogeneous ones, so that every level of the cycle is
# homogeneous. Two red-black Gauss-Seidel sweeps before and after the coarse
# correction (AMReX's `nu1 = nu2 = 2`), restriction by averaging, linear
# prolongation, BiCGStab at the bottom. The one departure is the prolongation:
# AMReX's is piecewise constant, which with averaging restriction is below the
# order a cell-centred cycle needs for a good rate (Trottenberg, Oosterlee &
# Schuller 2001, section 2.8.4). The answer does not depend on it -- the solve
# stops on the residual -- only the number of cycles does.
#
# Every grid operation is a one-cell kernel through `launch!`. A colour sweep
# writes only its colour and reads only the other (and the ghosts, filled before
# the sweep), so it gives the same bits in any order; maxima do not depend on
# order; sums are taken per row and the rows added in order. The answer is
# therefore the same to the bit on any number of threads.

"""
    PoissonLevel{T}

One level of the multigrid hierarchy of a [`MultigridPoisson`](@ref): the
correction `phi`, its right-hand side `rhs` and the residual `res`, each a
three-index array with one ghost layer in every active direction. `order[d]` is
the order of the Dirichlet ghost along `d` on this level (0 where `d` is periodic
or inactive), lowered where the level has too few cells for `maxorder`.
"""
struct PoissonLevel{T<:AbstractFloat,A<:AbstractArray{T,3}}
    n::NTuple{3,Int}
    g::NTuple{3,Int}
    idx2::NTuple{3,T}           # 1 / dx^2, zero where inactive
    order::NTuple{3,Int}
    dcorr::NTuple{3,T}          # what a Dirichlet ghost adds to the diagonal of its boundary row
    phi::A
    rhs::A
    res::A
    rowbuf::Vector{T}           # one slot per (j, k) row, for the reductions on the CPU
    threaded::Bool
end

"""
    PoissonStats

What one [`poisson_solve!`](@ref) did: `cycles` V-cycles, the max-norm residual
`res0` before and `res` after, and the `target` it had to reach. `bottom_failures`
counts bottom solves that stopped at their iteration limit, which slows the cycle
but does not make the answer wrong.
"""
struct PoissonStats{T}
    cycles::Int
    res0::T
    res::T
    target::T
    bottom_failures::Int
end

"""
    MultigridPoisson(n, dx; periodic, maxorder = 3, threaded = true)

A cell-centred multigrid solver for `L phi = b` on a grid of `n = (nx, ny, nz)`
cells of size `dx`, `L` the (2D+1)-point Laplacian over the active directions
(`n[d] > 1`). Along an active direction `d`, `periodic[d]` selects periodic
boundaries and otherwise Dirichlet ones, whose face values are the arrays
`bval[d] = (low, high)` (zero until set), imposed by a ghost of polynomial order
`maxorder` (2, 3 or 4) as AMReX does.

Fill the interior of `rhs` (and of `phi`, the initial guess), then call
[`poisson_solve!`](@ref). `phi` and `rhs` carry one ghost layer in each active
direction, so the interior is `interior_ranges(mg)`. On a fully periodic grid the
problem is singular: `poisson_solve!` removes the mean of `rhs` and returns `phi`
with zero mean.

The hierarchy coarsens every active direction by two while all of them are even
and at least 4, as AMReX does, and the level where that stops is solved by
BiCGStab. A grid whose size has no factor `2^k` therefore has a large bottom and
solves slowly; a warning says so when the bottom has more than `16^3` cells.

Every grid operation is a cell kernel launched on `mg.backend`, [`CPUThreads`](@ref)
as built; `on_backend` gives a [`SelfGravity`](@ref) simulation a copy of its solver
on the simulation's backend, a GPU included. On a device the norms and the mean are
the device's own reductions, in an order of its own, so the answer there agrees with
the CPU's to the solver's tolerance, not to the bit, and the cycle count may differ.

Built for self-gravity ([`SelfGravity`](@ref)); it knows no physics.
"""
mutable struct MultigridPoisson{T<:AbstractFloat,A<:AbstractArray{T,3},M<:AbstractMatrix{T},
                                B<:AbstractBackend,H}
    const n::NTuple{3,Int}
    const dx::NTuple{3,T}
    const active::NTuple{3,Bool}
    const periodic::NTuple{3,Bool}      # along active directions
    const maxorder::Int
    const phi::A
    const rhs::A
    const bval::NTuple{3,NTuple{2,M}}
    const levels::Vector{PoissonLevel{T,A}}
    const bottom::NTuple{6,A}           # BiCGStab's r, rhat, p, v, s, t
    const threaded::Bool
    const nu1::Int
    const nu2::Int
    const max_cycles::Int
    const bottom_reltol::T
    const bottom_maxiter::Int
    const backend::B                    # where the cell kernels run
    const host_bottom::H                # on a device, the bottom level's solver on the host
    bottom_failures::Int
end

# Cells above which a level's kernels are spread over the threads; below it the
# spawning costs more than the work.
const POISSON_THREAD_CELLS = 4096

_ghosts(n::NTuple{3,Int}) = ntuple(d -> n[d] > 1 ? 1 : 0, 3)
_ghosted_zeros(::Type{T}, n, g) where {T} = zeros(T, n[1] + 2g[1], n[2] + 2g[2], n[3] + 2g[3])

# The coefficient of the first interior cell in a Dirichlet ghost of order `p`.
_ghost_c1(::Type{T}, p::Int) where {T} = p == 2 ? T(-1) : p == 3 ? T(-2) : T(-3)

function PoissonLevel(::Type{T}, n::NTuple{3,Int}, dx::NTuple{3,T}, periodic::NTuple{3,Bool},
                      maxorder::Int, threaded::Bool) where {T}
    g = _ghosts(n)
    active = ntuple(d -> n[d] > 1, 3)
    idx2 = ntuple(d -> active[d] ? inv(dx[d]^2) : zero(T), 3)
    order = ntuple(d -> active[d] && !periodic[d] ? min(maxorder, n[d] + 1) : 0, 3)
    dcorr = ntuple(d -> order[d] > 0 ? _ghost_c1(T, order[d]) * idx2[d] : zero(T), 3)
    PoissonLevel{T,Array{T,3}}(n, g, idx2, order, dcorr, _ghosted_zeros(T, n, g), _ghosted_zeros(T, n, g),
                    _ghosted_zeros(T, n, g), zeros(T, n[2] * n[3]),
                    threaded && prod(n) >= POISSON_THREAD_CELLS)
end

# Whether a level of `n` cells has a coarser one, and the cells and widths of that level.
_coarsens(n, active) = all(d -> !active[d] || (iseven(n[d]) && n[d] >= 4), 1:3)
_coarsen(n, dx, active) = (ntuple(d -> active[d] ? n[d] ÷ 2 : 1, 3),
                           ntuple(d -> active[d] ? 2dx[d] : dx[d], 3))

function MultigridPoisson(n, dx; periodic, maxorder::Integer=3, threaded::Bool=true,
                          nu1::Integer=2, nu2::Integer=2, max_cycles::Integer=200,
                          bottom_reltol::Real=1e-4, bottom_maxiter::Integer=200)
    nn = _tuple3(n)
    T = float(eltype(dx))
    dxT = ntuple(d -> T(dx[d]), 3)
    active = ntuple(d -> nn[d] > 1, 3)
    any(active) || throw(ArgumentError("a Poisson problem needs at least one direction with n > 1"))
    2 <= maxorder <= 4 || throw(ArgumentError("maxorder must be 2, 3 or 4, got $maxorder"))
    per = ntuple(d -> active[d] && Bool(periodic[d]), 3)
    levels = PoissonLevel{T,Array{T,3}}[]
    m, h = nn, dxT
    while true
        push!(levels, PoissonLevel(T, m, h, per, Int(maxorder), threaded))
        _coarsens(m, active) || break
        m, h = _coarsen(m, h, active)
    end
    bot = last(levels)
    prod(bot.n) > 16^3 &&
        @warn "MultigridPoisson: n = $nn coarsens only to $(bot.n); the bottom solve of " *
              "$(prod(bot.n)) cells will be slow. Sizes with a factor 2^k coarsen further."
    g = _ghosts(nn)
    bval = ntuple(3) do d
        e = _others(d)
        sz = (nn[e[1]], nn[e[2]])
        active[d] && !per[d] ? (zeros(T, sz), zeros(T, sz)) : (zeros(T, 0, 0), zeros(T, 0, 0))
    end
    bottom = ntuple(_ -> _ghosted_zeros(T, bot.n, bot.g), 6)
    MultigridPoisson(nn, dxT, active, per, Int(maxorder), _ghosted_zeros(T, nn, g),
                     _ghosted_zeros(T, nn, g), bval, levels, bottom, threaded, Int(nu1),
                     Int(nu2), Int(max_cycles), T(bottom_reltol), Int(bottom_maxiter),
                     CPUThreads(), nothing, 0)
end

# On a device the bottom solve runs on the host, on a solver of the bottom level alone
# (`_bottom_solve!`): BiCGStab on a few hundred cells is all reductions, each a sync of
# the device (79 a V-cycle on the 9^3 bottom of a 288^3 grid, 4 ms of its 16 ms), while
# a copy each way and the CPU's own solve cost a fraction of that. The host solve is the
# CPU's code on the CPU's arrays, so it gives the CPU's bits.
# A large bottom (over `POISSON_THREAD_CELLS`) is threaded, as the level itself is.
function _host_bottom(mg::MultigridPoisson{T}) where {T}
    bot = last(mg.levels)
    hl = PoissonLevel{T,Array{T,3}}(bot.n, bot.g, bot.idx2, bot.order, bot.dcorr,
                                    _ghosted_zeros(T, bot.n, bot.g), _ghosted_zeros(T, bot.n, bot.g),
                                    _ghosted_zeros(T, bot.n, bot.g), zeros(T, bot.n[2] * bot.n[3]),
                                    bot.threaded)
    bval = ntuple(_ -> (zeros(T, 0, 0), zeros(T, 0, 0)), 3)   # the bottom solves a correction
    return MultigridPoisson(bot.n, mg.dx, mg.active, mg.periodic, mg.maxorder, hl.phi, hl.rhs,
                            bval, [hl], ntuple(_ -> _ghosted_zeros(T, bot.n, bot.g), 6), bot.threaded,
                            mg.nu1, mg.nu2, mg.max_cycles, mg.bottom_reltol, mg.bottom_maxiter,
                            CPUThreads(), nothing, 0)
end

# The solver with its arrays where `backend` runs (`on_backend`), the state of its
# solves (the potential a warm start reads, the bottom failures) carried over.
function _poisson_to(backend::AbstractBackend, mg::MultigridPoisson)
    mv(A) = to_backend(backend, A)
    levels = [PoissonLevel(l.n, l.g, l.idx2, l.order, l.dcorr, mv(l.phi), mv(l.rhs), mv(l.res),
                           copy(l.rowbuf), l.threaded) for l in mg.levels]
    return MultigridPoisson(mg.n, mg.dx, mg.active, mg.periodic, mg.maxorder, mv(mg.phi),
                            mv(mg.rhs), map(p -> map(mv, p), mg.bval), levels,
                            # BiCGStab's scratch, fresh; empty on a device, which solves its
                            # bottom on the host
                            backend isa _HostBackend ?
                                ntuple(_ -> _ghosted_zeros(eltype(mg.phi), last(mg.levels).n,
                                                           last(mg.levels).g), 6) :
                                ntuple(_ -> mv(zeros(eltype(mg.phi), 0, 0, 0)), 6),
                            mg.threaded, mg.nu1, mg.nu2, mg.max_cycles, mg.bottom_reltol,
                            mg.bottom_maxiter, backend,
                            backend isa _HostBackend ? nothing : _host_bottom(mg), mg.bottom_failures)
end

# The two directions other than `d`, in increasing order.
@inline _others(d::Int) = d == 1 ? (2, 3) : d == 2 ? (1, 3) : (1, 2)

"""
    interior_ranges(mg) -> (irange, jrange, krange)

The interior cells of `mg.phi` and `mg.rhs`, which carry one ghost layer in every
active direction.
"""
interior_ranges(mg::MultigridPoisson) = _interior_box(mg.n, _ghosts(mg.n))
interior_ranges(l::PoissonLevel) = _interior_box(l.n, l.g)
_interior_box(n, g) = ((1+g[1]):(n[1]+g[1]), (1+g[2]):(n[2]+g[2]), (1+g[3]):(n[3]+g[3]))

_singular(mg::MultigridPoisson) = all(d -> !mg.active[d] || mg.periodic[d], 1:3)

# --- launching and reductions -------------------------------------------------

# On the CPU a level small enough not to repay the threads runs serially; a device
# runs every level.
const _HostBackend = Union{CPUThreads,CPUSerial}

@inline function _mg_launch!(::_HostBackend, threaded::Bool, box, f::F,
                             args::Vararg{Any,N}) where {F,N}
    if threaded
        launch!(CPUThreads(), box, f, args...)
    else
        launch!(CPUSerial(), box, f, args...)
    end
    return nothing
end
@inline _mg_launch!(b::AbstractBackend, ::Bool, box, f::F, args::Vararg{Any,N}) where {F,N} =
    launch!(b, box, f, args...)

# The backend of a kernel over a plane of cells (a ghost layer, a boundary face):
# a device's workgroup box spans three directions and would leave most of a plane's
# work-items idle, so a plane takes the device's own choice, a row along its first index.
_plane_backend(b::AbstractBackend) = b
_plane_backend(b::KABackend) = KABackend(b.backend)

# A reduction over the interior: `rowf(j, k)` reduces one row, the rows are
# written to their own slots and combined in order, so the result does not depend
# on the number of threads.
function _reduce_rows(rowf::F, op::O, buf::Vector{T}, box, threaded::Bool) where {F,O,T}
    jr, kr = box[2], box[3]
    nj, j0, k0 = length(jr), first(jr), first(kr)
    if threaded
        threaded_jk(jr, kr) do j, k
            @inbounds buf[(k-k0)*nj+(j-j0)+1] = rowf(j, k)
        end
    else
        for k in kr, j in jr
            @inbounds buf[(k-k0)*nj+(j-j0)+1] = rowf(j, k)
        end
    end
    acc = buf[1]
    @inbounds for m in 2:(nj*length(kr))
        acc = op(acc, buf[m])
    end
    return acc
end

# On a device the reductions are the device's own (`mapreduce` over a view of the
# box), which add in an order of their own: the multigrid stops on a norm, so its
# answer agrees with the CPU's to the solver's tolerance.
_maxabs(::KABackend, A::AbstractArray{T,3}, box, buf, threaded) where {T} =
    mapreduce(abs, max, view(A, box...); init=zero(T))
_sum(::KABackend, A::AbstractArray{T,3}, box, buf, threaded) where {T} =
    sum(view(A, box...); init=zero(T))
_dot(::KABackend, A::AbstractArray{T,3}, B::AbstractArray{T,3}, box, buf,
     threaded) where {T} = mapreduce(*, +, view(A, box...), view(B, box...); init=zero(T))
_maxabs(::_HostBackend, A, box, buf, threaded) = _maxabs(A, box, buf, threaded)
_sum(::_HostBackend, A, box, buf, threaded) = _sum(A, box, buf, threaded)
_dot(::_HostBackend, A, B, box, buf, threaded) = _dot(A, B, box, buf, threaded)

function _maxabs(A::Array{T,3}, box, buf, threaded) where {T}
    ir = box[1]
    _reduce_rows(max, buf, box, threaded) do j, k
        s = zero(T)
        @inbounds for i in ir
            s = max(s, abs(A[i, j, k]))
        end
        s
    end
end

function _sum(A::Array{T,3}, box, buf, threaded) where {T}
    ir = box[1]
    _reduce_rows(+, buf, box, threaded) do j, k
        s = zero(T)
        @inbounds for i in ir
            s += A[i, j, k]
        end
        s
    end
end

function _dot(A::Array{T,3}, B::Array{T,3}, box, buf, threaded) where {T}
    ir = box[1]
    _reduce_rows(+, buf, box, threaded) do j, k
        s = zero(T)
        @inbounds for i in ir
            s += A[i, j, k] * B[i, j, k]
        end
        s
    end
end

# --- ghost cells -----------------------------------------------------------------

@inline _ix(::Val{1}, m, a, b) = (m, a, b)
@inline _ix(::Val{2}, m, a, b) = (a, m, b)
@inline _ix(::Val{3}, m, a, b) = (a, b, m)

# The Dirichlet ghost of order `p` from the face value `pb` and the first three
# cells inward, `p1` nearest: the polynomial through the face (at -1/2 cell from
# `p1`) and the cell centres, evaluated a cell beyond `p1`.
@inline function _dirichlet_ghost(p::Int, pb::T, p1::T, p2::T, p3::T) where {T}
    p == 2 && return 2pb - p1
    p == 3 && return T(8 / 3) * pb - 2p1 + p2 / 3
    return T(16 / 5) * pb - 3p1 + p2 - p3 / 5
end

@inline _face_value(::Nothing, side, a, b) = false
@inline _face_value(bv::NTuple{2,AbstractMatrix{T}}, side, a, b) where {T} =
    @inbounds bv[side][clamp(a, 1, size(bv[side], 1)), clamp(b, 1, size(bv[side], 2))]

# The two ghosts along `D` of the line (a, b) across the other two directions, a
# kernel over that plane: each work-item reads the interior of its own line and
# writes its two ghosts. `P` says whether `D` is periodic.
@inline function _ghost_line_cell!(a, b, _, A::AbstractArray{T,3}, ::Val{D}, ::Val{P}, lo::Int,
                                   hi::Int, m::Int, ge::NTuple{2,Int}, order::Int,
                                   bval) where {T,D,P}
    @inbounds if P
        A[_ix(Val(D), lo - 1, a, b)...] = A[_ix(Val(D), hi, a, b)...]
        A[_ix(Val(D), hi + 1, a, b)...] = A[_ix(Val(D), lo, a, b)...]
    else
        fa, fb = a - ge[1], b - ge[2]
        p1 = A[_ix(Val(D), lo, a, b)...]
        p2 = m >= 2 ? A[_ix(Val(D), lo + 1, a, b)...] : zero(T)
        p3 = m >= 3 ? A[_ix(Val(D), lo + 2, a, b)...] : zero(T)
        q1 = A[_ix(Val(D), hi, a, b)...]
        q2 = m >= 2 ? A[_ix(Val(D), hi - 1, a, b)...] : zero(T)
        q3 = m >= 3 ? A[_ix(Val(D), hi - 2, a, b)...] : zero(T)
        A[_ix(Val(D), lo - 1, a, b)...] =
            _dirichlet_ghost(order, T(_face_value(bval, 1, fa, fb)), p1, p2, p3)
        A[_ix(Val(D), hi + 1, a, b)...] =
            _dirichlet_ghost(order, T(_face_value(bval, 2, fa, fb)), q1, q2, q3)
    end
    return nothing
end

# Fill the ghost layer along `D` over the whole extent of the other two
# directions, their ghost layers included. Done for D = 1, 2, 3 in turn, which
# fills the edges and corners too (the linear prolongation reads them). Serial on
# the CPU: a plane is little work, and a threaded launch costs more than it.
function _fill_dir!(backend, A::AbstractArray{T,3}, ::Val{D}, n::NTuple{3,Int}, g::NTuple{3,Int},
                    periodic::Bool, order::Int, bval) where {T,D}
    g[D] == 0 && return nothing
    e1, e2 = _others(D)
    lo, hi = 1 + g[D], n[D] + g[D]
    box = (1:(n[e1]+2g[e1]), 1:(n[e2]+2g[e2]), 1:1)
    be = _plane_backend(backend)
    if periodic
        _mg_launch!(be, false, box, _ghost_line_cell!, A, Val(D), Val(true), lo, hi, n[D],
                    (g[e1], g[e2]), order, bval)
    else
        _mg_launch!(be, false, box, _ghost_line_cell!, A, Val(D), Val(false), lo, hi, n[D],
                    (g[e1], g[e2]), order, bval)
    end
    return nothing
end

# `bval` is a tuple of the three directions' face values, or `nothing` for
# homogeneous boundaries.
function _fill_poisson_ghosts!(backend, A::AbstractArray{T,3}, n, g, periodic::NTuple{3,Bool},
                               order::NTuple{3,Int}, bval) where {T}
    _fill_dir!(backend, A, Val(1), n, g, periodic[1], order[1], bval === nothing ? nothing : bval[1])
    _fill_dir!(backend, A, Val(2), n, g, periodic[2], order[2], bval === nothing ? nothing : bval[2])
    _fill_dir!(backend, A, Val(3), n, g, periodic[3], order[3], bval === nothing ? nothing : bval[3])
    return A
end

_fill_level_ghosts!(mg::MultigridPoisson, l::PoissonLevel, A) =
    _fill_poisson_ghosts!(mg.backend, A, l.n, l.g, mg.periodic, l.order, nothing)

# --- cell kernels --------------------------------------------------------------

@inline function _laplacian(phi::AbstractArray{T,3}, i, j, k, idx2::NTuple{3,T},
                            ::Val{A}) where {T,A}
    @inbounds begin
        c = phi[i, j, k]
        s = zero(T)
        A[1] && (s += (phi[i-1, j, k] + phi[i+1, j, k] - 2c) * idx2[1])
        A[2] && (s += (phi[i, j-1, k] + phi[i, j+1, k] - 2c) * idx2[2])
        A[3] && (s += (phi[i, j, k-1] + phi[i, j, k+1] - 2c) * idx2[3])
    end
    return s
end

# The diagonal of row (i, j, k), the Dirichlet ghosts' share included.
@inline function _diagonal(i, j, k, lo, hi, d0::T, dcorr::NTuple{3,T}) where {T}
    return d0 + dcorr[1] * ((i == lo[1]) + (i == hi[1])) +
           dcorr[2] * ((j == lo[2]) + (j == hi[2])) + dcorr[3] * ((k == lo[3]) + (k == hi[3]))
end

# One red-black Gauss-Seidel update. The box runs over half the cells of a row:
# `ip` picks the `ip`-th cell of colour `colour` in row (j, k), (i + j + k) & 1 == colour.
@inline function _gsrb_cell!(ip, j, k, phi, rhs, lo, hi, idx2, d0, dcorr, colour,
                             ::Val{A}) where {A}
    i = lo[1] + ((colour + lo[1] + j + k) & 1) + 2(ip - 1)
    i > hi[1] && return nothing
    @inbounds phi[i, j, k] += (rhs[i, j, k] - _laplacian(phi, i, j, k, idx2, Val(A))) /
                              _diagonal(i, j, k, lo, hi, d0, dcorr)
    return nothing
end

@inline function _residual_cell!(i, j, k, res, phi, rhs, idx2, ::Val{A}) where {A}
    @inbounds res[i, j, k] = rhs[i, j, k] - _laplacian(phi, i, j, k, idx2, Val(A))
    return nothing
end

@inline function _apply_cell!(i, j, k, out, phi, idx2, ::Val{A}) where {A}
    @inbounds out[i, j, k] = _laplacian(phi, i, j, k, idx2, Val(A))
    return nothing
end

# Coarse cell (i, j, k) is the average of its 2^D children.
@inline function _restrict_cell!(i, j, k, crhs::AbstractArray{T,3}, fres, gc, gf, w::T,
                                 ::Val{A}) where {T,A}
    fi = A[1] ? 2(i - gc[1]) - 1 + gf[1] : i
    fj = A[2] ? 2(j - gc[2]) - 1 + gf[2] : j
    fk = A[3] ? 2(k - gc[3]) - 1 + gf[3] : k
    s = zero(T)
    @inbounds for c in 0:Int(A[3]), b in 0:Int(A[2]), a in 0:Int(A[1])
        s += fres[fi+a, fj+b, fk+c]
    end
    @inbounds crhs[i, j, k] = s * w
    return nothing
end

# Fine cell (i, j, k) gains the linear interpolant of the coarse correction: 3/4 of
# its parent and 1/4 of the parent's neighbour towards it, in each active direction.
@inline function _prolong_cell!(i, j, k, fphi::AbstractArray{T,3}, cphi, gf, gc,
                                ::Val{A}) where {T,A}
    q = T(3) / 4
    if A[1]
        ii = i - gf[1]
        ci, si = (ii + 1) >> 1 + gc[1], isodd(ii) ? -1 : 1
    else
        ci, si = i, 0
    end
    if A[2]
        jj = j - gf[2]
        cj, sj = (jj + 1) >> 1 + gc[2], isodd(jj) ? -1 : 1
    else
        cj, sj = j, 0
    end
    if A[3]
        kk = k - gf[3]
        ck, sk = (kk + 1) >> 1 + gc[3], isodd(kk) ? -1 : 1
    else
        ck, sk = k, 0
    end
    wi = A[1] ? (q, 1 - q) : (one(T), zero(T))
    wj = A[2] ? (q, 1 - q) : (one(T), zero(T))
    wk = A[3] ? (q, 1 - q) : (one(T), zero(T))
    s = zero(T)
    @inbounds for c in 0:Int(A[3]), b in 0:Int(A[2]), a in 0:Int(A[1])
        s += wi[a+1] * wj[b+1] * wk[c+1] * cphi[ci+a*si, cj+b*sj, ck+c*sk]
    end
    @inbounds fphi[i, j, k] += s
    return nothing
end

@inline function _add_scaled_cell!(i, j, k, y, a, x)          # y += a x
    @inbounds y[i, j, k] += a * x[i, j, k]
    return nothing
end

@inline function _add_const_cell!(i, j, k, y, c)
    @inbounds y[i, j, k] += c
    return nothing
end

@inline function _xpay_cell!(i, j, k, out, x, a, y)           # out = x + a y
    @inbounds out[i, j, k] = x[i, j, k] + a * y[i, j, k]
    return nothing
end

@inline function _bicg_p_cell!(i, j, k, p, r, v, beta, omega)  # p = r + beta (p - omega v)
    @inbounds p[i, j, k] = r[i, j, k] + beta * (p[i, j, k] - omega * v[i, j, k])
    return nothing
end

@inline function _bicg_x_cell!(i, j, k, x, alpha, p, omega, s) # x += alpha p + omega s
    @inbounds x[i, j, k] += alpha * p[i, j, k] + omega * s[i, j, k]
    return nothing
end

# --- the cycle -----------------------------------------------------------------

_valactive(mg::MultigridPoisson) = Val(mg.active)

function _smooth!(mg::MultigridPoisson{T}, l::PoissonLevel{T}, ::Val{A}) where {T,A}
    lo = map(first, interior_ranges(l))
    hi = map(last, interior_ranges(l))
    d0 = -2 * (l.idx2[1] + l.idx2[2] + l.idx2[3])
    box = (1:cld(l.n[1], 2), lo[2]:hi[2], lo[3]:hi[3])
    for colour in 0:1
        _fill_level_ghosts!(mg, l, l.phi)
        _mg_launch!(mg.backend, l.threaded, box, _gsrb_cell!, l.phi, l.rhs, lo, hi, l.idx2, d0, l.dcorr,
                    colour, Val(A))
    end
    return nothing
end

function _vcycle!(mg::MultigridPoisson{T}, li::Int, ::Val{A}) where {T,A}
    l = mg.levels[li]
    if li == length(mg.levels)
        _bottom!(mg, mg.host_bottom, l, Val(A))
        return nothing
    end
    for _ in 1:mg.nu1
        _smooth!(mg, l, Val(A))
    end
    _fill_level_ghosts!(mg, l, l.phi)
    _mg_launch!(mg.backend, l.threaded, interior_ranges(l), _residual_cell!, l.res, l.phi, l.rhs, l.idx2,
                Val(A))
    c = mg.levels[li+1]
    w = T(1) / (1 << count(mg.active))
    _mg_launch!(mg.backend, c.threaded, interior_ranges(c), _restrict_cell!, c.rhs, l.res, c.g, l.g, w,
                Val(A))
    fill!(c.phi, zero(T))
    _vcycle!(mg, li + 1, Val(A))
    _fill_level_ghosts!(mg, c, c.phi)
    _mg_launch!(mg.backend, l.threaded, interior_ranges(l), _prolong_cell!, l.phi, c.phi, l.g, c.g, Val(A))
    for _ in 1:mg.nu2
        _smooth!(mg, l, Val(A))
    end
    return nothing
end

function _apply!(mg::MultigridPoisson, l::PoissonLevel, out, x, ::Val{A}) where {A}
    _fill_level_ghosts!(mg, l, x)
    _mg_launch!(mg.backend, l.threaded, interior_ranges(l), _apply_cell!, out, x, l.idx2, Val(A))
    return out
end

function _remove_mean!(be, A, box, buf, threaded)
    ncell = prod(length, box)
    mean = _sum(be, A, box, buf, threaded) / ncell
    _mg_launch!(be, threaded, box, _add_const_cell!, A, -mean)
    return A
end

# The bottom solve where the solver runs, or on its host copy: the right-hand side
# over, the solution back (from zero, as on the device).
_bottom!(mg, ::Nothing, l, ::Val{A}) where {A} = _bottom_solve!(mg, l, Val(A))
function _bottom!(mg, hb::MultigridPoisson, l, ::Val{A}) where {A}
    hl = hb.levels[1]
    copyto!(hl.rhs, l.rhs)
    fill!(hl.phi, zero(eltype(hl.phi)))
    f0 = hb.bottom_failures
    _bottom_solve!(hb, hl, Val(A))
    mg.bottom_failures += hb.bottom_failures - f0
    copyto!(l.phi, hl.phi)
    return nothing
end

# BiCGStab for `L x = b` on the bottom level, homogeneous boundaries, from x = 0, to
# a relative residual of `bottom_reltol` (AMReX's bottom solver and tolerance).
function _bottom_solve!(mg::MultigridPoisson{T}, l::PoissonLevel{T}, ::Val{A}) where {T,A}
    box, buf, th = interior_ranges(l), l.rowbuf, l.threaded
    x, b = l.phi, l.rhs
    r, rhat, p, v, s, t = mg.bottom
    singular = _singular(mg)
    singular && _remove_mean!(mg.backend, b, box, buf, th)
    bnorm = _maxabs(mg.backend, b, box, buf, th)
    bnorm > 0 || return nothing
    tol = mg.bottom_reltol * bnorm
    copyto!(r, b)
    copyto!(rhat, b)
    fill!(p, zero(T))
    fill!(v, zero(T))
    rho, alpha, omega = one(T), one(T), one(T)
    converged = false
    for _ in 1:mg.bottom_maxiter
        rho1 = _dot(mg.backend, rhat, r, box, buf, th)
        rho1 == 0 && break
        beta = (rho1 / rho) * (alpha / omega)
        _mg_launch!(mg.backend, th, box, _bicg_p_cell!, p, r, v, beta, omega)
        _apply!(mg, l, v, p, Val(A))
        alpha = rho1 / _dot(mg.backend, rhat, v, box, buf, th)
        _mg_launch!(mg.backend, th, box, _xpay_cell!, s, r, -alpha, v)
        if _maxabs(mg.backend, s, box, buf, th) <= tol
            _mg_launch!(mg.backend, th, box, _add_scaled_cell!, x, alpha, p)
            converged = true
            break
        end
        _apply!(mg, l, t, s, Val(A))
        tt = _dot(mg.backend, t, t, box, buf, th)
        omega = tt > 0 ? _dot(mg.backend, t, s, box, buf, th) / tt : zero(T)
        _mg_launch!(mg.backend, th, box, _bicg_x_cell!, x, alpha, p, omega, s)
        _mg_launch!(mg.backend, th, box, _xpay_cell!, r, s, -omega, t)
        if _maxabs(mg.backend, r, box, buf, th) <= tol
            converged = true
            break
        end
        omega == 0 && break
        rho = rho1
    end
    converged || (mg.bottom_failures += 1)
    singular && _remove_mean!(mg.backend, x, box, buf, th)
    return nothing
end

"""
    poisson_solve!(mg; reltol = 1e-5, abstol = 0) -> PoissonStats

Solve `L phi = rhs` for `mg.phi`, starting from what `mg.phi` holds, by V-cycles
until the max-norm residual is at most `max(abstol, reltol * |rhs|)`, relative to
the source (to the initial residual `r0` only when the source is zero), and never
below the round-off of the residual, `8 eps |phi| 2 sum(1/dx^2)` (`|phi|` at the start
and after the first cycle). AMReX's MLMG takes
`reltol * max(|rhs|, |r0|)` instead; with boundary values a cold start's `r0` grows as
the grid is refined, and so did the solver's error (`docs/tests-gravity.md`). Throws
if `mg.max_cycles` cycles do not get there or the residual is not finite. On return the ghost cells of
`mg.phi` hold the boundary condition, so a central difference at a boundary cell
needs no further fill.
"""
function poisson_solve!(mg::MultigridPoisson{T}; reltol::Real=1e-5, abstol::Real=0) where {T}
    return _poisson_solve!(mg, T(reltol), T(abstol), _valactive(mg))
end

function _poisson_solve!(mg::MultigridPoisson{T}, reltol::T, abstol::T, ::Val{A}) where {T,A}
    l1 = mg.levels[1]
    box, buf, th = interior_ranges(l1), l1.rowbuf, l1.threaded
    g = l1.g
    singular = _singular(mg)
    singular && _remove_mean!(mg.backend, mg.rhs, box, buf, th)
    failures0 = mg.bottom_failures
    res = l1.rhs                          # the residual of the solution is the cycle's rhs
    _fill_poisson_ghosts!(mg.backend, mg.phi, mg.n, g, mg.periodic, l1.order, mg.bval)
    _mg_launch!(mg.backend, th, box, _residual_cell!, res, mg.phi, mg.rhs, l1.idx2, Val(A))
    r0 = _maxabs(mg.backend, res, box, buf, th)
    # The target is relative to the source, not to max(|rhs|, r0) as AMReX's MLMG has it:
    # with Dirichlet values on the boundary (James's outer solve) a cold start's residual
    # carries them over dx^2, 52, 274 and 1313 times the source at 32^3, 64^3 and 128^3 on
    # a uniform sphere, and a target scaled by it let the solver's error in g grow with
    # the grid, to 158% of the truncation error at 128^3 (docs/tests-gravity.md). Only a
    # problem with no source at all, the boundary values alone, falls back to r0.
    # The residual cannot go below its own round-off, which with boundary values scales
    # with |phi| / dx^2 and not with the source (a 128^3 sphere stalls at 1.1e-12 |f|);
    # so the target never asks for less, from phi at the start and after the first cycle.
    fnorm = _maxabs(mg.backend, mg.rhs, box, buf, th)
    base = max(abstol, max(reltol, eps(T)) * (fnorm > 0 ? fnorm : r0))
    rscale = 8 * eps(T) * 2 * (l1.idx2[1] + l1.idx2[2] + l1.idx2[3])
    target = max(base, rscale * _maxabs(mg.backend, mg.phi, box, buf, th))
    # a NaN compares false, so `rnorm > target` would end the loop on a NaN right-hand side
    # and return its NaN potential as solved
    (isfinite(r0) && isfinite(target)) ||
        throw(ErrorException("poisson_solve!: the residual is $r0 and the target $target"))
    rnorm, cycles = r0, 0
    while rnorm > target
        isfinite(rnorm) || throw(ErrorException("poisson_solve!: the residual is $rnorm"))
        cycles == mg.max_cycles &&
            throw(ErrorException("poisson_solve!: $cycles V-cycles reduced the residual from " *
                                 "$r0 only to $rnorm, target $target"))
        fill!(l1.phi, zero(T))
        _vcycle!(mg, 1, Val(A))
        _mg_launch!(mg.backend, th, box, _add_scaled_cell!, mg.phi, one(T), l1.phi)
        _fill_poisson_ghosts!(mg.backend, mg.phi, mg.n, g, mg.periodic, l1.order, mg.bval)
        _mg_launch!(mg.backend, th, box, _residual_cell!, res, mg.phi, mg.rhs, l1.idx2, Val(A))
        rnorm = _maxabs(mg.backend, res, box, buf, th)
        cycles += 1
        # a cold start's phi is near its final size after one cycle
        cycles == 1 && rnorm > base &&
            (target = max(base, rscale * _maxabs(mg.backend, mg.phi, box, buf, th)))
        isfinite(rnorm) || throw(ErrorException("poisson_solve!: the residual is $rnorm"))
    end
    if singular
        _remove_mean!(mg.backend, mg.phi, box, buf, th)
    end
    _fill_poisson_ghosts!(mg.backend, mg.phi, mg.n, g, mg.periodic, l1.order, mg.bval)
    return PoissonStats{T}(cycles, r0, rnorm, target, mg.bottom_failures - failures0)
end
