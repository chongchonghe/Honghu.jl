# Spatial reconstruction: cell averages -> interface states.
#
# Interface convention (same as Quokka): face `f` along direction `D` is the
# *low-side* face of cell `f`. Hence
#
#     qL[.., f, ..]   left  state at face f, extrapolated from cell f-1
#     qR[.., f, ..]   right state at face f, extrapolated from cell f
#
# and the interior cells `lo:hi` are bounded by the faces `lo:hi+1`.
#
# Reconstruction is always applied to *primitive* variables.

"""
    AbstractReconstruction

Supertype for spatial reconstruction schemes: [`PCM`](@ref), [`PLM`](@ref),
[`PPM`](@ref).
"""
abstract type AbstractReconstruction end

"""
    PCM()

Piecewise-constant (Godunov) reconstruction. First-order accurate; useful as a
robustness fallback and for verifying that higher-order schemes actually help.
"""
struct PCM <: AbstractReconstruction end

"""
    PLM(limiter = MonotonizedCentral())

Piecewise-linear reconstruction with a TVD slope limiter. Second-order accurate
in smooth regions.
"""
struct PLM{L<:AbstractLimiter} <: AbstractReconstruction
    limiter::L
end
PLM() = PLM(MonotonizedCentral())

"""
    PPM()

Piecewise-parabolic method of Colella & Woodward (1984), with the interface
constraint and monotonicity correction used by Athena++ / Quokka (Mignone 2014):
edge values are clamped to the range of the three neighbouring cell averages,
and at a local extremum the parabola collapses to an MC-limited line.

Third-order accurate on smooth data away from extrema; this is the recommended
default.
"""
struct PPM <: AbstractReconstruction end

"""
    required_ghosts(method)

Minimum number of ghost cells needed by a reconstruction method. At least two
are always used so that the reconstruction sweep can write the interface states
of the first ghost cell without leaving the array.
"""
required_ghosts(::PCM) = 2
required_ghosts(::PLM) = 2
required_ghosts(::PPM) = 3

"""
    reconstruct!(qL, qR, q, method, Val(D), grid, nvar)

Fill the interface states `qL`, `qR` along direction `D` from the cell-centred
primitive variables `q`. All three arrays are `(nvar, i, j, k)` and share the
grid layout; only the components `1:nvar` are touched.
"""
function reconstruct! end

function reconstruct!(qL::A, qR::A, q::A, m::PCM, ::Val{D}, g::CartesianGrid,
                      nvar::Int) where {T,A<:AbstractArray{T,4},D}
    launch!(CPUThreads(), cell_ranges(g, Val(D)), _reconstruct_cell!, qL, qR, q, m, Val(D), Val(nvar))
    return nothing
end

# The body of each reconstruction for one cell `(i, j, k)`, a kernel for
# [`launch!`](@ref). The whole-grid `reconstruct!` and the hydro sweep driver
# (`src/tiling.jl`) both launch it, so the arithmetic is written once. `qL` and
# `qR` may be tile-local arrays indexed with global indices
# ([`TileArray`](@ref)) or device arrays, hence their own types.
#
# A device does not run these, nor does MHD on any backend: they reconstruct inside the
# Riemann kernel, as it reads (`FaceStates`), with `_edges`, which holds the arithmetic of one row of each of them
# and must be kept the same as theirs, to the operation. The loops here are what a CPU
# vectorises; written as `ntuple`s of `_edges` they ran four times slower.
@inline function _reconstruct_cell!(i, j, k, qL, qR, q, ::PCM, ::Val{D}, nvar) where {D}
    d1, d2, d3 = _shift(Val(D))
    @inbounds for n in 1:_count(nvar)
        v = q[n, i, j, k]
        qR[n, i, j, k] = v
        qL[n, i+d1, j+d2, k+d3] = v
    end
    return nothing
end

# Row `n` of cell `(i, j, k)` extrapolated to its low and high face along `D`: the
# arithmetic of `_reconstruct_cell!`, for `FaceStates`.
@inline _edges(::PCM, q, ::Val{D}, n, i, j, k) where {D} =
    (v = @inbounds(q[n, i, j, k]); (v, v))

function reconstruct!(qL::A, qR::A, q::A, m::PLM, ::Val{D}, g::CartesianGrid,
                      nvar::Int) where {T,A<:AbstractArray{T,4},D}
    launch!(CPUThreads(), cell_ranges(g, Val(D)), _reconstruct_cell!, qL, qR, q, m, Val(D), Val(nvar))
    return nothing
end

@inline function _reconstruct_cell!(i, j, k, qL, qR, q, m::PLM, ::Val{D}, nvar) where {D}
    d1, d2, d3 = _shift(Val(D))
    lim = m.limiter
    @inbounds for n in 1:_count(nvar)
        qc = q[n, i, j, k]
        qm = q[n, i-d1, j-d2, k-d3]
        qp = q[n, i+d1, j+d2, k+d3]
        s = limit(lim, qc - qm, qp - qc) / 2
        qR[n, i, j, k] = qc - s
        qL[n, i+d1, j+d2, k+d3] = qc + s
    end
    return nothing
end

@inline function _edges(m::PLM, q, ::Val{D}, n, i, j, k) where {D}
    d1, d2, d3 = _shift(Val(D))
    @inbounds begin
        qc = q[n, i, j, k]
        qm = q[n, i-d1, j-d2, k-d3]
        qp = q[n, i+d1, j+d2, k+d3]
    end
    s = limit(m.limiter, qc - qm, qp - qc) / 2
    return (qc - s, qc + s)
end

function reconstruct!(qL::A, qR::A, q::A, m::PPM, ::Val{D}, g::CartesianGrid,
                      nvar::Int) where {T,A<:AbstractArray{T,4},D}
    launch!(CPUThreads(), cell_ranges(g, Val(D)), _reconstruct_cell!, qL, qR, q, m, Val(D), Val(nvar))
    return nothing
end

@inline function _reconstruct_cell!(i, j, k, qL, qR, q, ::PPM, ::Val{D}, nvar) where {D}
    d1, d2, d3 = _shift(Val(D))
    @inbounds for n in 1:_count(nvar)
        qmm = q[n, i-2d1, j-2d2, k-2d3]
        qm = q[n, i-d1, j-d2, k-d3]
        qc = q[n, i, j, k]
        qp = q[n, i+d1, j+d2, k+d3]
        qpp = q[n, i+2d1, j+2d2, k+2d3]
        am, ap = ppm_edges(qmm, qm, qc, qp, qpp)
        qR[n, i, j, k] = am
        qL[n, i+d1, j+d2, k+d3] = ap
    end
    return nothing
end

@inline function _edges(::PPM, q, ::Val{D}, n, i, j, k) where {D}
    d1, d2, d3 = _shift(Val(D))
    @inbounds return ppm_edges(q[n, i-2d1, j-2d2, k-2d3], q[n, i-d1, j-d2, k-d3], q[n, i, j, k],
                               q[n, i+d1, j+d2, k+d3], q[n, i+2d1, j+2d2, k+2d3])
end

"""
    FaceStates{S}(q, reconstruction, Val(D), chi = nothing)

The interface states of a sweep along `D` as a Riemann kernel reads them, computed
when read instead of loaded: `FaceStates{:L}` at face `(i, j, k)` is the high edge of
cell `(i, j, k) - e_D`, what `qL[n, i, j, k]` holds after [`reconstruct!`](@ref), and
`FaceStates{:R}` the low edge of cell `(i, j, k)`, what `qR` holds. The arithmetic
is that of `_reconstruct_cell!`, row by row, so the fluxes are the same to the bit.
With the shock-flattening coefficients `chi` of each cell, the edge read is then moved
toward the cell's mean as `_flatten_cell!` moves it (`_flat_edge`), to the bit too.

It is how a device runs the sweep (`_sweep_box!`): the reconstruction pass writes
`qL` and `qR` to memory and the Riemann pass reads them back, twenty numbers per
cell, and on a GPU, where the sweep waits on memory, not arithmetic, recomputing
each edge twice is cheaper. The hydrodynamic sweep of a CPU keeps the pass, whose scratch
stays in the cache of a tile; the MHD fluxes, which are not tiled, are computed this way on
every backend (`_fused_mhd_fluxes!`).
Like [`TileArray`](@ref), only scalar `getindex` is defined.
"""
struct FaceStates{S,Q,R<:AbstractReconstruction,D,C}
    q::Q
    recon::R
    chi::C
end
FaceStates{S}(q::Q, recon::R, ::Val{D}, chi::C=nothing) where {S,Q,R,D,C} =
    FaceStates{S,Q,R,D,C}(q, recon, chi)

# On the CPU `launch!` gives the array that the edges are computed from its row count in its
# type, as it does the arrays it hands a kernel directly (`StaticRows`).
_static_row(F::FaceStates{S,Q,R,D}) where {S,Q,R,D} =
    FaceStates{S}(_static_row(F.q), F.recon, Val(D), F.chi)

Base.@propagate_inbounds function Base.getindex(F::FaceStates{:L,Q,R,D}, n::Int, i::Int,
                                                j::Int, k::Int) where {Q,R,D}
    d1, d2, d3 = _shift(Val(D))
    return _flat_edge(F.chi, last(_edges(F.recon, F.q, Val(D), n, i - d1, j - d2, k - d3)),
                      F.q, n, i - d1, j - d2, k - d3)
end
Base.@propagate_inbounds Base.getindex(F::FaceStates{:R,Q,R,D}, n::Int, i::Int, j::Int,
                                       k::Int) where {Q,R,D} =
    _flat_edge(F.chi, first(_edges(F.recon, F.q, Val(D), n, i, j, k)), F.q, n, i, j, k)

"""
    ppm_edges(qmm, qm, qc, qp, qpp) -> (a_minus, a_plus)

PPM interface values on the low and high edge of the central cell, given the
five-point stencil of cell averages.
"""
@inline function ppm_edges(qmm::T, qm::T, qc::T, qp::T, qpp::T) where {T}
    # (1) fourth-order interface estimates, C&W eq. (1.9). The terms are grouped
    #     so that the result is exactly symmetric under reflection of the
    #     stencil in floating-point arithmetic (as in Athena++).
    c1 = T(7) / T(12)
    c2 = -one(T) / T(12)
    a_minus = (c1 * qc + c2 * qp) + (c1 * qm + c2 * qmm)
    a_plus = (c1 * qp + c2 * qpp) + (c1 * qc + c2 * qm)

    # (2) constrain the interfaces to the range of the neighbouring averages
    #     (Mignone+ 2005, eq. B8)
    blo = min(qm, qc, qp)
    bhi = max(qm, qc, qp)
    am = clamp(a_minus, blo, bhi)
    ap = clamp(a_plus, blo, bhi)

    # (3) monotonicity correction, C&W eq. (1.10)
    dqm = qc - am
    dqp = ap - qc
    if dqp * dqm <= zero(T)
        # local extremum: fall back to an MC-limited line (Balsara 2017)
        dq0 = limit(MonotonizedCentral(), qc - qm, qp - qc) / 2
        am = qc - dq0
        ap = qc + dq0
    else
        # parabola overshoots on one side: reset the opposite interface
        if abs(dqm) >= 2 * abs(dqp)
            am = qc - 2 * dqp
        end
        if abs(dqp) >= 2 * abs(dqm)
            ap = qc + 2 * dqm
        end
    end
    return am, ap
end
