# Isolated (open) boundaries for the Poisson equation, by James's method (James
# 1977, J. Comput. Phys. 25, 71), as AMReX's `OpenBCSolver` does it
# (`amrex/Src/LinearSolvers/OpenBC/`).
#
# The identity. Let phi1 solve `L phi1 = f` with phi1 = 0 on the boundary of the
# domain, and G be the free-space Green's function. Green's second identity, with
# phi1 = 0 on the boundary, gives at any point x outside the domain
#
#     phi_iso(x) = surface integral of G(x - x') d(phi1)/dn' dS',
#
# n the outward normal: the normal derivative of phi1 is a surface charge that
# screens the source from the outside. So: solve with phi = 0, take that charge,
# evaluate its potential on the boundary of an enlarged domain (not on the domain's
# own boundary, where the charge sits and the evaluation is singular), and solve
# again on the enlarged domain with those boundary values.
#
# In 3D the charge is grouped into blocks of b x b face cells, each block expanded in
# moments up to order M = 7 about its centre, the expansions evaluated at coarse
# nodes b cells apart on the enlarged boundary, and those interpolated to the face
# centres by 8-point Lagrange polynomials: AMReX's `compute_moments`,
# `block_potential` and `interpolate_potential`, with its block size, margin, order
# and interpolation. In 2D the Green's function is ln(r) / 2pi and the potential is
# summed directly from every face charge at every face centre: 4n charges at about
# 4n points is cheap, and it has no truncation. In 1D the 3-point Laplacian's
# discrete Green's function is exactly |x| / 2 at cell-centre separations, so the
# boundary values are exact sums and one Dirichlet solve on the domain is the whole
# method.

"""
    OpenBoundaryPoisson(n, dx; threaded = true)

A solver for `L phi = rhs` with isolated boundaries: `phi` is the potential of
`rhs` alone, with nothing outside the domain, the free-space Green's function
being `-1/(4 pi r)` in 3D, `ln(r)/(2 pi)` in 2D and `|x|/2` in 1D over the active
directions. Fill the interior of `rhs` (`poisson_rhs(solver)`) and call
[`poisson_solve!`](@ref); the answer is `solver.phi`, interior and one ghost
layer, the ghost layer being real values of the potential (cells of the enlarged
domain), not extrapolations.

It is James's method as AMReX's `OpenBCSolver` does it: a Dirichlet solve on the
domain ([`MultigridPoisson`](@ref), `maxorder = 4`), the surface charge it
induces, that charge's potential on the boundary of a domain enlarged by
`2b = 16` cells on each side (cubic cells; AMReX's margin), and a second
Dirichlet solve there. In 3D the charge is expanded in blocks of `b x b` face
cells to moments of order 7, which needs every active `n[d]` to be a multiple of
8, as in AMReX. Both solves start from their previous answers, so a solver used
again on a similar right-hand side converges in fewer cycles; zero `inner.phi`
and `outer.phi` to start from nothing.

Every step is a kernel on the backend of `inner` (a block's moments, a node's
potential, a face cell's interpolation), so the method runs on a GPU as it does on
the CPU.
"""
struct OpenBoundaryPoisson{T<:AbstractFloat,I<:MultigridPoisson{T},O,M<:AbstractMatrix{T},
                           V<:AbstractVector{Int},A<:AbstractArray{T,3}}
    n::NTuple{3,Int}
    dx::NTuple{3,T}
    active::NTuple{3,Bool}
    inner::I
    outer::O                            # a MultigridPoisson on the enlarged domain; `nothing` in 1D
    ngrow::NTuple{3,Int}
    b::Int                              # block size of the 3D moments
    mom::M                              # (36, nblocks) scaled moments
    centre::M                           # (3, nblocks)
    facedir::V                          # the direction of each block's face
    nodes::NTuple{3,NTuple{2,M}}        # coarse-node potentials of the enlarged faces (3D)
    part::NTuple{3,NTuple{2,A}}         # on a device, the node potentials' partial sums; else empty
    phi::A
end

# AMReX's `openbc::M` and the number of moments up to that order.
const OPENBC_M = 7
const OPENBC_NMOM = (OPENBC_M + 1) * (OPENBC_M + 2) ÷ 2
# the halo of coarse nodes the 8-point interpolation reaches beyond the face
const OPENBC_P = 3

# The side, in cells, of the blocks of the boundary moments in 3D, by AMReX's rule: double
# it while the domain allows it and 4 b^2 <= N^(1/3).
function _moment_block(n::NTuple{3,Int}, b::Int=8)
    all(d -> n[d] % b == 0, 1:3) ||
        throw(ArgumentError("isolated boundaries in 3D need every n[d] to be a multiple of 8 " *
                            "(the blocks of the boundary moments, as in AMReX), got n = $n"))
    n1d = round(Int, cbrt(prod(n)))
    return all(d -> n[d] % (2b) == 0, 1:3) && 4 * (2b)^2 <= n1d ? _moment_block(n, 2b) : b
end

# The largest face diagonal of a cell over the active directions, 0 in 1D.
function _max_face_diagonal(dx::NTuple{3,T}, active) where {T}
    dmax = zero(T)
    for d in 1:3, e in (d+1):3
        active[d] && active[e] && (dmax = max(dmax, sqrt(dx[d]^2 + dx[e]^2)))
    end
    return dmax
end

function OpenBoundaryPoisson(n, dx; threaded::Bool=true)
    nn = _tuple3(n)
    T = float(eltype(dx))
    dxT = ntuple(d -> T(dx[d]), 3)
    active = ntuple(d -> nn[d] > 1, 3)
    D = count(active)
    D >= 1 || throw(ArgumentError("a Poisson problem needs at least one direction with n > 1"))
    nonper = (false, false, false)
    # 1D: the boundary values are exact for an order-2 ghost (see the header), which an
    # order-4 one would spoil wherever the source reaches the boundary.
    inner = MultigridPoisson(nn, dxT; periodic=nonper, maxorder=D == 1 ? 2 : 4, threaded)
    b = D == 3 ? _moment_block(nn) : 8
    # The enlarged domain: the largest face diagonal of a cell, in cells, times b.
    dmax = _max_face_diagonal(dxT, active)
    ngrow = ntuple(d -> D > 1 && active[d] ? ceil(Int, dmax / dxT[d] - sqrt(eps(T))) * b : 0, 3)
    outer = D == 1 ? nothing :
            MultigridPoisson(nn .+ 2 .* ngrow, dxT; periodic=nonper, maxorder=4, threaded)
    nblocks = D == 3 ? sum(2 * (nn[_others(d)[1]] ÷ b) * (nn[_others(d)[2]] ÷ b) for d in 1:3) : 0
    nodes = ntuple(3) do d
        if D == 3
            e1, e2 = _others(d)
            sz = ((nn[e1] + 2ngrow[e1]) ÷ b + 2OPENBC_P + 2, (nn[e2] + 2ngrow[e2]) ÷ b + 2OPENBC_P + 2)
            (zeros(T, sz), zeros(T, sz))
        else
            (zeros(T, 0, 0), zeros(T, 0, 0))
        end
    end
    centre, facedir = zeros(T, 3, nblocks), zeros(Int, nblocks)
    D == 3 && _block_geometry!(centre, facedir, nn, dxT, b)
    OpenBoundaryPoisson(nn, dxT, active, inner, outer, ngrow, b, zeros(T, OPENBC_NMOM, nblocks),
                        centre, facedir, nodes, _no_parts(T), _ghosted_zeros(T, nn, _ghosts(nn)))
end

_no_parts(::Type{T}) where {T} = ntuple(_ -> (zeros(T, 0, 0, 0), zeros(T, 0, 0, 0)), 3)

# The buffers of the partial node sums (`_compute_node_potential!`), which only a
# device uses: one per face, nodes by runs of blocks.
_node_parts(::_HostBackend, ob::OpenBoundaryPoisson{T}) where {T} =
    map(p -> map(A -> Array{T,3}(undef, 0, 0, 0), p), ob.part)
function _node_parts(backend::AbstractBackend, ob::OpenBoundaryPoisson{T}) where {T}
    nc = max(min(OPENBC_CHUNKS, size(ob.mom, 2)), 1)
    return map(p -> map(A -> to_backend(backend, zeros(T, size(A, 1), size(A, 2), nc)), p), ob.nodes)
end

# The solver with its arrays where `backend` runs (`on_backend`).
_poisson_to(backend::AbstractBackend, ob::OpenBoundaryPoisson) =
    OpenBoundaryPoisson(ob.n, ob.dx, ob.active, _poisson_to(backend, ob.inner),
                        ob.outer === nothing ? nothing : _poisson_to(backend, ob.outer), ob.ngrow,
                        ob.b, to_backend(backend, ob.mom), to_backend(backend, ob.centre),
                        to_backend(backend, ob.facedir),
                        map(p -> map(A -> to_backend(backend, A), p), ob.nodes),
                        _node_parts(backend, ob), to_backend(backend, ob.phi))

_backend(ob::OpenBoundaryPoisson) = ob.inner.backend
_backend(mg::MultigridPoisson) = mg.backend

"""
    poisson_rhs(solver)

The array whose interior is the right-hand side of `solver`, a
[`MultigridPoisson`](@ref) or an [`OpenBoundaryPoisson`](@ref).
"""
poisson_rhs(mg::MultigridPoisson) = mg.rhs
poisson_rhs(ob::OpenBoundaryPoisson) = ob.inner.rhs

interior_ranges(ob::OpenBoundaryPoisson) = interior_ranges(ob.inner)

# --- the surface charge --------------------------------------------------------

# The outward normal derivative of the Dirichlet solution on face (d, side) at the
# face cell with in-face indices (a, c) (1-based, interior), as AMReX's
# `get_dpdn_on_domain_faces`: the ghost minus the boundary cell, over dx.
@inline function _dpdn(phi::AbstractArray{T,3}, d::Int, side::Int, a::Int, c::Int, n, g, dx) where {T}
    m_in = side == 1 ? 1 + g[d] : n[d] + g[d]
    m_gh = side == 1 ? m_in - 1 : m_in + 1
    e1, e2 = _others(d)
    I = ntuple(q -> q == d ? m_in : q == e1 ? a + g[e1] : c + g[e2], 3)
    G = ntuple(q -> q == d ? m_gh : I[q], 3)
    @inbounds return (phi[G...] - phi[I...]) / dx[d]
end

# The list of blocks, face by face in AMReX's order of faces, and within a face the
# first in-face direction fastest: each block's centre and face direction.
function _block_geometry!(centre, facedir, n, dx::NTuple{3,T}, b) where {T}
    blocks = 0
    for d in 1:3, side in 1:2
        e1, e2 = _others(d)
        for cb in 1:(n[e2]÷b), ab in 1:(n[e1]÷b)
            blocks += 1
            facedir[blocks] = d
            alo, clo = (ab - 1) * b, (cb - 1) * b
            centre[d, blocks] = side == 1 ? zero(T) : n[d] * dx[d]
            centre[e1, blocks] = (alo + b ÷ 2) * dx[e1]
            centre[e2, blocks] = (clo + b ÷ 2) * dx[e2]
        end
    end
    return blocks
end

# The moments of every block, a kernel per face over its blocks.
function _compute_moments!(ob::OpenBoundaryPoisson{T}) where {T}
    n, dx, b = ob.n, ob.dx, ob.b
    phi, g = ob.inner.phi, _ghosts(n)
    be = _backend(ob)
    blk0 = 0
    for d in 1:3, side in 1:2
        e1, e2 = _others(d)
        na, nc = n[e1] ÷ b, n[e2] ÷ b
        # the blocks along the second index, which the CPU spreads over its threads
        _mg_launch!(_plane_backend(be), true, (1:1, 1:na, 1:nc), _block_moments_cell!, ob.mom,
                    phi, d, side, blk0, na, n, g, dx, b)
        blk0 += na * nc
    end
    return blk0
end

# The moments of block (ab, cb) of face (d, side): the charges dphi/dn dA at its face
# cells, about the block centre, `p` powers of the first in-face offset and `q` of the
# second, divided by p! q! (AMReX's `scale_moments`), in the order p fastest. The 36
# sums are a tuple in registers, added to cell by cell and stored once.
@inline function _block_moments_cell!(_, ab, cb, mom::AbstractMatrix{T}, phi, d::Int, side::Int,
                                      blk0::Int, na::Int, n, g, dx, b::Int) where {T}
    e1, e2 = _others(d)
    blk = blk0 + (cb - 1) * na + ab
    alo, clo = (ab - 1) * b, (cb - 1) * b
    area = dx[e1] * dx[e2]
    acc = ntuple(_ -> zero(T), Val(OPENBC_NMOM))
    for cc in 0:(b-1), aa in 0:(b-1)
        charge = _dpdn(phi, d, side, alo + aa + 1, clo + cc + 1, n, g, dx) * area
        u = (aa - b ÷ 2 + T(0.5)) * dx[e1]
        v = (cc - b ÷ 2 + T(0.5)) * dx[e2]
        acc = _add_moments(acc, charge, _powers(u), _powers(v))
    end
    @inbounds for m in 1:OPENBC_NMOM
        p, q = _moment_pq(m)
        mom[m, blk] = acc[m] / T(_factorial(p) * _factorial(q))
    end
    return nothing
end

# u^0 ... u^M, each the one before times u.
@inline function _powers(u::T) where {T}
    p0 = one(T)
    p1 = p0 * u
    p2 = p1 * u
    p3 = p2 * u
    p4 = p3 * u
    p5 = p4 * u
    p6 = p5 * u
    p7 = p6 * u
    return (p0, p1, p2, p3, p4, p5, p6, p7)
end

# The powers (p, q) of moment m, numbered p fastest, q = 0 ... M.
@inline function _moment_pq(m::Int)
    for q in 0:OPENBC_M
        nq = OPENBC_M - q + 1
        m <= nq && return (m - 1, q)
        m -= nq
    end
    return (0, 0)
end

@inline function _factorial(p::Int)
    f = 1
    for t in 2:p
        f *= t
    end
    return f
end

@inline _add_moments(acc::NTuple{N,T}, charge::T, up, vp) where {N,T} =
    ntuple(Val(N)) do m
        p, q = _moment_pq(m)
        @inbounds acc[m] + charge * up[p+1] * vp[q+1]
    end

# AMReX's `openbc::block_potential`: the potential at (xb, yb, zb) of one block's
# expansion, term for term. `mom` is indexed from 1 here, from 0 there.
@inline function _block_potential(mom::AbstractMatrix{T}, blk::Int, cx::T, cy::T, cz::T, d::Int,
                                  xb::T, yb::T, zb::T) where {T}
    oneover4pi = 1 / (4 * T(pi))
    xb -= cx
    yb -= cy
    zb -= cz
    ri = 1 / sqrt(xb * xb + yb * yb + zb * zb)
    ri2 = ri * ri
    ri3 = ri2 * ri
    ri4 = ri3 * ri
    if d == 1
        xr, yr = yb * ri, zb * ri
    elseif d == 2
        xr, yr = xb * ri, zb * ri
    else
        xr, yr = xb * ri, yb * ri
    end
    xr2 = xr * xr
    xr4 = xr2 * xr2
    xr6 = xr4 * xr2
    yr2 = yr * yr
    yr4 = yr2 * yr2
    yr6 = yr4 * yr2
    m(i) = @inbounds mom[i+1, blk]
    phi = ri * m(0) +
          ri2 * (xr * m(1) + yr * m(8)) +
          ri3 * ((3xr2 - 1) * m(2) + (3xr * yr) * m(9) + (3yr2 - 1) * m(15)) +
          ri4 * (xr * (15xr2 - 9) * m(3) + yr * (15xr2 - 3) * m(10) +
                 xr * (15yr2 - 3) * m(16) + yr * (15yr2 - 9) * m(21)) +
          ri4 * ri * ((105xr4 - 90xr2 + 9) * m(4) + (xr * yr * (105xr2 - 45)) * m(11) +
                      (105xr2 * yr2 - 15xr2 - 15yr2 + 3) * m(17) +
                      (xr * yr * (105yr2 - 45)) * m(22) + (105yr4 - 90yr2 + 9) * m(26)) +
          ri4 * ri2 * (xr * (945xr4 - 1050xr2 + 225) * m(5) +
                       yr * (945xr4 - 630xr2 + 45) * m(12) +
                       xr * (945xr2 * yr2 - 105xr2 - 315yr2 + 45) * m(18) +
                       yr * (945xr2 * yr2 - 315xr2 - 105yr2 + 45) * m(23) +
                       xr * (945yr4 - 630yr2 + 45) * m(27) +
                       yr * (945yr4 - 1050yr2 + 225) * m(30)) +
          ri4 * ri3 * (45 * (231xr6 - 315xr4 + 105xr2 - 5) * m(6) +
                       315xr * yr * (33xr4 - 30xr2 + 5) * m(13) +
                       45 * (231xr4 * yr2 - 21xr4 - 126xr2 * yr2 + 14xr2 + 7yr2 - 1) * m(19) +
                       945xr * yr * (11xr2 * yr2 - 3xr2 - 3yr2 + 1) * m(24) +
                       45 * (231xr2 * yr4 - 126xr2 * yr2 + 7xr2 - 21yr4 + 14yr2 - 1) * m(28) +
                       315xr * yr * (33yr4 - 30yr2 + 5) * m(31) +
                       45 * (231yr6 - 315yr4 + 105yr2 - 5) * m(33)) +
          ri4 * ri4 * (315xr * (429xr6 - 693xr4 + 315xr2 - 35) * m(7) +
                       315yr * (429xr6 - 495xr4 + 135xr2 - 5) * m(14) +
                       315xr * (429xr4 * yr2 - 33xr4 - 330xr2 * yr2 + 30xr2 + 45yr2 - 5) * m(20) +
                       945yr * (143xr4 * yr2 - 33xr4 - 66xr2 * yr2 + 18xr2 + 3yr2 - 1) * m(25) +
                       945xr * (143xr2 * yr4 - 66xr2 * yr2 + 3xr2 - 33yr4 + 18yr2 - 1) * m(29) +
                       315yr * (429xr2 * yr4 - 330xr2 * yr2 + 45xr2 - 33yr4 + 30yr2 - 5) * m(32) +
                       315xr * (429yr6 - 495yr4 + 135yr2 - 5) * m(34) +
                       315yr * (429yr6 - 693yr4 + 315yr2 - 35) * m(35))
    return -phi * oneover4pi
end

# --- the boundary values of the enlarged domain ----------------------------------

# The potential of all blocks at the coarse nodes of each face of the enlarged
# domain (AMReX's `compute_potential`). Node (I, J) of face (d, side) sits at the
# face's normal coordinate and at in-face coordinates (I0 + I - 1) b dx, with
# I0 = -ngrow / b - P - 1, so the 8-point stencils of every face cell fit.
function _compute_node_potential!(ob::OpenBoundaryPoisson, nblocks::Int)
    _compute_node_potential!(_backend(ob), ob, nblocks)
end

function _compute_node_potential!(::_HostBackend, ob::OpenBoundaryPoisson{T}, nblocks::Int) where {T}
    n, dx, b, ng = ob.n, ob.dx, ob.b, ob.ngrow
    be = _backend(ob)
    for d in 1:3, side in 1:2
        e1, e2 = _others(d)
        A = ob.nodes[d][side]
        xd = side == 1 ? -ng[d] * dx[d] : (n[d] + ng[d]) * dx[d]
        I0 = -ng[e1] ÷ b - OPENBC_P - 1
        J0 = -ng[e2] ÷ b - OPENBC_P - 1
        # the nodes along the second and third indices, which the CPU spreads over its
        # threads (one node, many blocks: every node is a row of its own)
        _mg_launch!(be, true, (1:1, 1:size(A, 1), 1:size(A, 2)), _node_potential_cell!, A,
                    ob.mom, ob.centre, ob.facedir, nblocks, d, xd, (I0, J0), b, dx)
    end
    return nothing
end

# On a device a face has too few nodes (hundreds) to fill it, each summing thousands of
# blocks: the sum is split into `OPENBC_CHUNKS` runs of blocks, one work-item per node
# and run, and the runs added in order. The CPU sums the blocks in one run, so the two
# differ in the order of the additions, by round-off.
const OPENBC_CHUNKS = 64

function _compute_node_potential!(be::KABackend, ob::OpenBoundaryPoisson{T}, nblocks::Int) where {T}
    n, dx, b, ng = ob.n, ob.dx, ob.b, ob.ngrow
    nc = min(OPENBC_CHUNKS, nblocks)
    per = cld(nblocks, nc)
    pbe = _plane_backend(be)
    for d in 1:3, side in 1:2
        e1, e2 = _others(d)
        A = ob.nodes[d][side]
        xd = side == 1 ? -ng[d] * dx[d] : (n[d] + ng[d]) * dx[d]
        I0 = -ng[e1] ÷ b - OPENBC_P - 1
        J0 = -ng[e2] ÷ b - OPENBC_P - 1
        part = ob.part[d][side]
        launch!(pbe, (1:size(A, 1), 1:size(A, 2), 1:nc), _node_partial_cell!, part, ob.mom,
                ob.centre, ob.facedir, nblocks, per, d, xd, (I0, J0), b, dx)
        launch!(pbe, (1:size(A, 1), 1:size(A, 2), 1:1), _node_sum_cell!, A, part, nc)
    end
    return nothing
end

@inline function _node_partial_cell!(I, J, c, part::AbstractArray{T,3}, mom, ctr, fd,
                                     nblocks::Int, per::Int, d::Int, xd::T, IJ0::NTuple{2,Int},
                                     b::Int, dx) where {T}
    e1, e2 = _others(d)
    pos = ntuple(q -> q == d ? xd : q == e1 ? (IJ0[1] + I - 1) * b * dx[e1] :
                      (IJ0[2] + J - 1) * b * dx[e2], 3)
    s = zero(T)
    @inbounds for blk in ((c-1)*per+1):min(c * per, nblocks)
        s += _block_potential(mom, blk, ctr[1, blk], ctr[2, blk], ctr[3, blk], fd[blk], pos[1],
                              pos[2], pos[3])
    end
    @inbounds part[I, J, c] = s
    return nothing
end

@inline function _node_sum_cell!(I, J, _, A::AbstractMatrix{T}, part, nc::Int) where {T}
    s = zero(T)
    @inbounds for c in 1:nc
        s += part[I, J, c]
    end
    @inbounds A[I, J] = s
    return nothing
end

# Node (I, J) of one face: the sum over every block, in order.
@inline function _node_potential_cell!(_, I, J, A::AbstractMatrix{T}, mom, ctr, fd, nblocks::Int,
                                       d::Int, xd::T, IJ0::NTuple{2,Int}, b::Int, dx) where {T}
    e1, e2 = _others(d)
    pos = ntuple(q -> q == d ? xd : q == e1 ? (IJ0[1] + I - 1) * b * dx[e1] :
                      (IJ0[2] + J - 1) * b * dx[e2], 3)
    s = zero(T)
    @inbounds for blk in 1:nblocks
        s += _block_potential(mom, blk, ctr[1, blk], ctr[2, blk], ctr[3, blk], fd[blk], pos[1],
                              pos[2], pos[3])
    end
    @inbounds A[I, J] = s
    return nothing
end

# AMReX's `interp_coef`: the 8-point Lagrange weights on nodes -3 ... 4 at `x`.
@inline function _interp8(x::T) where {T}
    return ntuple(8) do a
        xa = T(a - 4)
        w = one(T)
        for c in 1:8
            c == a && continue
            w *= (x - T(c - 4)) / (xa - T(c - 4))
        end
        w
    end
end

# Face values of the enlarged domain from the node potentials (AMReX's
# `interpolate_potential`), as a tensor product of the two 8-point interpolations.
function _interpolate_potential!(ob::OpenBoundaryPoisson{T}) where {T}
    n, b, ng = ob.n, ob.b, ob.ngrow
    outer = ob.outer
    be = _plane_backend(_backend(ob))
    for d in 1:3, side in 1:2
        e1, e2 = _others(d)
        F = outer.bval[d][side]
        I0 = -ng[e1] ÷ b - OPENBC_P - 1
        J0 = -ng[e2] ÷ b - OPENBC_P - 1
        _mg_launch!(be, true, (1:size(F, 1), 1:size(F, 2), 1:1), _interpolate_cell!, F,
                    ob.nodes[d][side], (ng[e1], ng[e2]), (I0, J0), b)
    end
    return nothing
end

@inline function _interpolate_cell!(fa, fc, _, F::AbstractMatrix{T}, A, nge::NTuple{2,Int},
                                    IJ0::NTuple{2,Int}, b::Int) where {T}
    a = fa - 1 - nge[1]                # 0-based cell index, domain origin at 0
    c = fc - 1 - nge[2]
    ia, ic = fld(a, b), fld(c, b)
    wa = _interp8((a - ia * b + T(0.5)) / b)
    wc = _interp8((c - ic * b + T(0.5)) / b)
    s = zero(T)
    @inbounds for q in 1:8, p in 1:8
        s += wa[p] * wc[q] * A[ia-3+p-IJ0[1], ic-3+q-IJ0[2]]
    end
    @inbounds F[fa, fc] = s
    return nothing
end

# 2D: the potential at every face centre of the enlarged domain, summed directly
# from every face charge with the Green's function ln(r) / 2pi.
function _direct_potential_2d!(ob::OpenBoundaryPoisson{T}) where {T}
    n, dx, ng, g = ob.n, ob.dx, ob.ngrow, _ghosts(ob.n)
    ad = ob.active[1] ? (1, ob.active[2] ? 2 : 3) : (2, 3)     # the two active directions
    be = _plane_backend(_backend(ob))
    for d in ad, side in 1:2
        F = ob.outer.bval[d][side]
        xd = side == 1 ? -ng[d] * dx[d] : (n[d] + ng[d]) * dx[d]
        # one of the two in-face directions is the inactive one, so F is a line; its
        # points along the second index, which the CPU spreads over its threads
        _mg_launch!(be, true, (1:1, 1:length(F), 1:1), _direct_2d_cell!, F, ob.inner.phi, d, xd,
                    ad, n, g, dx, ng)
    end
    return nothing
end

@inline function _direct_2d_cell!(_, fa, _k, F::AbstractMatrix{T}, phi, d::Int, xd::T,
                                  ad::NTuple{2,Int}, n, g, dx, ng) where {T}
    inv2pi = 1 / (2 * T(pi))
    e = ad[1] == d ? ad[2] : ad[1]           # the other active direction
    xe = (fa - 1 - ng[e] + T(0.5)) * dx[e]
    s = zero(T)
    for dq in ad, sq in 1:2
        eq = ad[1] == dq ? ad[2] : ad[1]
        xq = sq == 1 ? zero(T) : n[dq] * dx[dq]
        for a in 1:n[eq]
            ye = (a - T(0.5)) * dx[eq]
            q = _dpdn2(phi, dq, sq, a, n, g, dx, eq) * dx[eq]
            # distance from the charge at (dq = xq, eq = ye) to (d = xd, e = xe)
            Δd = dq == d ? xd - xq : xd - ye
            Δe = dq == d ? xe - ye : xe - xq
            s += q * log(sqrt(Δd * Δd + Δe * Δe))
        end
    end
    @inbounds F[fa] = s * inv2pi
    return nothing
end

# The charge of 2D face (d, side) at in-face index `a` along the other active
# direction `e` (the inactive one has index 1).
@inline function _dpdn2(phi, d, side, a, n, g, dx, e)
    e1, e2 = _others(d)
    return e == e1 ? _dpdn(phi, d, side, a, 1, n, g, dx) : _dpdn(phi, d, side, 1, a, n, g, dx)
end

# 1D: the potential at the two faces, from the exact discrete Green's function.
function _boundary_values_1d!(ob::OpenBoundaryPoisson{T}) where {T}
    d = findfirst(ob.active)
    bv = ob.inner.bval[d]
    _mg_launch!(_backend(ob), false, (1:1, 1:1, 1:1), _boundary_1d_cell!, bv[1], bv[2],
                ob.inner.rhs, d, ob.n[d], ob.dx[d], _ghosts(ob.n)[d])
    return nothing
end

# One work-item: the two sums over the line, in order.
@inline function _boundary_1d_cell!(_, _j, _k, blo::AbstractMatrix{T}, bhi, rhs, d::Int, n::Int,
                                    dx::T, g::Int) where {T}
    L = n * dx
    lo, hi = zero(T), zero(T)
    @inbounds for m in 1:n
        I = ntuple(q -> q == d ? m + g : 1, 3)
        x = (m - T(0.5)) * dx
        lo += x * rhs[I...]
        hi += (L - x) * rhs[I...]
    end
    @inbounds blo[1, 1] = lo * dx / 2
    @inbounds bhi[1, 1] = hi * dx / 2
    return nothing
end

# dst[i + s] = src[i] over the box (the source into the enlarged domain), and
# dst[i] = src[i + s] (the potential back out of it).
@inline function _shifted_in_cell!(i, j, k, dst, src, s::NTuple{3,Int})
    @inbounds dst[i+s[1], j+s[2], k+s[3]] = src[i, j, k]
    return nothing
end
@inline function _shifted_out_cell!(i, j, k, dst, src, s::NTuple{3,Int})
    @inbounds dst[i, j, k] = src[i+s[1], j+s[2], k+s[3]]
    return nothing
end

function poisson_solve!(ob::OpenBoundaryPoisson{T}; reltol::Real=1e-5, abstol::Real=0) where {T}
    inner, outer = ob.inner, ob.outer
    D = count(ob.active)
    if D == 1
        _boundary_values_1d!(ob)
        st = poisson_solve!(inner; reltol, abstol)
        copyto!(ob.phi, inner.phi)
        return st
    end
    st1 = poisson_solve!(inner; reltol, abstol)
    if D == 3
        nb = _compute_moments!(ob)
        _compute_node_potential!(ob, nb)
        _interpolate_potential!(ob)
    else
        _direct_potential_2d!(ob)
    end
    # the source inside the original domain, nothing in the margin
    ng = ob.ngrow
    be, th = _backend(ob), inner.levels[1].threaded
    _mg_launch!(be, th, interior_ranges(inner), _shifted_in_cell!, outer.rhs, inner.rhs, ng)
    st2 = poisson_solve!(outer; reltol, abstol)
    # the domain and its ghost layer, which are cells of the enlarged solve
    _mg_launch!(be, th, map(r -> 1:r, size(ob.phi)), _shifted_out_cell!, ob.phi, outer.phi, ng)
    return PoissonStats{T}(st1.cycles + st2.cycles, st2.res0, st2.res, st2.target,
                           st1.bottom_failures + st2.bottom_failures)
end
