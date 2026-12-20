# Shock flattening of the reconstructed states (Miller & Colella 2002, Sect. 4.4), as Quokka applies
# it after every reconstruction: HydroSystem::ComputeFlatteningCoefficients and FlattenShocks in
# src/hydro/hydro_system.hpp, transliterated with their constants and order of operations. A cell in
# a converging flow across a strong, steep pressure jump moves its two face states toward its mean:
# chi = 1 leaves them, chi = 0 is piecewise constant.

const FLAT_BETA_MAX = 0.85
const FLAT_BETA_MIN = 0.75
const FLAT_ZMAX = 0.75
const FLAT_ZMIN = 0.25

# The gas pressure of a cell of the primitive array, whose pressure row holds the specific internal
# energy when the sweep reconstructs it: then (gamma - 1) (rho eps), as Quokka's EOS::ComputePressure.
@inline _flat_pressure(::Val{false}, prim, i, j, k, gm1) = @inbounds prim[IPRE, i, j, k]
@inline _flat_pressure(::Val{true}, prim, i, j, k, gm1) =
    @inbounds gm1 * (prim[IRHO, i, j, k] * prim[IPRE, i, j, k])

# The coefficient of cell (i, j, k) along the unit step (e1, e2, e3), with `iu` the row of the
# velocity along it (Miller & Colella 2002, Eqs. 74-77). Outside a converging flow it is 1
# whatever the jump (Eq. 77), so the test comes first and the rest is computed only where it
# matters: most cells of a run are not in a shock, and their work is a comparison.
@inline function _flat_chi_dir(prim, eos, ev::Val, i, j, k, e1, e2, e3, iu, gm1::T) where {T}
    @inbounds begin
        prim[iu, i + e1, j + e2, k + e3] < prim[iu, i - e1, j - e2, k - e3] || return one(T)
        Pp2 = _flat_pressure(ev, prim, i + 2 * e1, j + 2 * e2, k + 2 * e3, gm1)
        Pp1 = _flat_pressure(ev, prim, i + e1, j + e2, k + e3, gm1)
        P = _flat_pressure(ev, prim, i, j, k, gm1)
        Pm1 = _flat_pressure(ev, prim, i - e1, j - e2, k - e3, gm1)
        Pm2 = _flat_pressure(ev, prim, i - 2 * e1, j - 2 * e2, k - 2 * e3, gm1)
        # beta, the steepness of the jump (Eq. 74), and chi_min (Eq. 75)
        den = abs(Pp2 - Pm2)
        beta = den != 0 ? abs(Pp1 - Pm1) / den : zero(T)
        chi_min = max(zero(T), min(one(T), (T(FLAT_BETA_MAX) - beta) / T(FLAT_BETA_MAX - FLAT_BETA_MIN)))
        # Z, the strength of the jump (Eq. 76)
        rho = prim[IRHO, i, j, k]
        Z = abs(Pp1 - Pm1) / (soundspeed(eos, rho, P)^2 * rho)
        return max(chi_min, min(one(T), (T(FLAT_ZMAX) - Z) / T(FLAT_ZMAX - FLAT_ZMIN)))
    end
end

# The coefficient along D of a cell whose stencil fits in the array; 1 elsewhere (and along an
# inactive direction). `D` is a type, so that each direction is written out on a device: with
# a loop over a runtime `d`, the coefficient pass took as long on an MI250X as the Riemann
# solves of one direction (notes/amdgpu-performance.md).
@inline function _flat_chi_along(::Val{D}, prim, eos, ev::Val, i, j, k, act, dims, gm1) where {D}
    e1, e2, e3 = _shift(Val(D))
    c = D == 1 ? i : D == 2 ? j : k
    return act[D] && 3 <= c <= dims[D] - 2 ?
           _flat_chi_dir(prim, eos, ev, i, j, k, e1, e2, e3, D + 1, gm1) : one(gm1)
end

# The coefficient along every direction, a kernel for `launch!`.
@inline function _flat_dir_cell!(i, j, k, chid, prim, eos, ev::Val, act, dims, gm1)
    c1 = _flat_chi_along(Val(1), prim, eos, ev, i, j, k, act, dims, gm1)
    c2 = _flat_chi_along(Val(2), prim, eos, ev, i, j, k, act, dims, gm1)
    c3 = _flat_chi_along(Val(3), prim, eos, ev, i, j, k, act, dims, gm1)
    @inbounds begin
        chid[1, i, j, k] = c1
        chid[2, i, j, k] = c2
        chid[3, i, j, k] = c3
    end
    return nothing
end

# The smallest of `c` and the coefficients along D of the cell and its two neighbours along D,
# when D is active.
@inline function _flat_min_along(::Val{D}, c, chid, i, j, k, act, dims) where {D}
    act[D] || return c
    e1, e2, e3 = _shift(Val(D))
    m = D == 1 ? i : D == 2 ? j : k
    @inbounds begin
        c = min(c, chid[D, i, j, k])
        m > 1 && (c = min(c, chid[D, i - e1, j - e2, k - e3]))
        m < dims[D] && (c = min(c, chid[D, i + e1, j + e2, k + e3]))
    end
    return c
end

# The coefficient of the cell: the smallest of its own and its two neighbours' along each active
# direction (Miller & Colella 2002, Eq. 78; Quokka's FlattenShocks).
@inline function _flat_min_cell!(i, j, k, chi, chid, act, dims)
    c = one(eltype(chi))
    c = _flat_min_along(Val(1), c, chid, i, j, k, act, dims)
    c = _flat_min_along(Val(2), c, chid, i, j, k, act, dims)
    c = _flat_min_along(Val(3), c, chid, i, j, k, act, dims)
    @inbounds chi[i, j, k] = c
    return nothing
end

"""
    flattening_coefficients!(chi, chid, prim, eos, grid, Val(eint))

The shock-flattening coefficient of every cell, `chi`, from the primitive state `prim` of a stage
(Miller & Colella 2002, as Quokka's `ComputeFlatteningCoefficients`); `chid` holds the coefficient
along each direction. With `eint`, the pressure row of `prim` holds the specific internal energy.
Both passes are cell kernels launched on `backend`, so a device computes them in place.
The sweeps then move a cell's two face states toward its mean by `chi`
(`Simulation(flattening = true)`).
"""
function flattening_coefficients!(chi::AbstractArray{T,3}, chid::AbstractArray{T,4},
                                  prim::AbstractArray{T,4}, eos::AbstractEOS, g::CartesianGrid{T},
                                  ::Val{EINT}; backend::AbstractBackend=CPUThreads()) where {T,EINT}
    gm1 = T(adiabatic_index(eos)) - 1
    box = (1:g.dims[1], 1:g.dims[2], 1:g.dims[3])
    launch!(backend, box, _flat_dir_cell!, chid, prim, eos, Val(EINT), g.active, g.dims, gm1)
    launch!(backend, box, _flat_min_cell!, chi, chid, g.active, g.dims)
    return nothing
end

# The flattening of cell (i, j, k) along D, after its reconstruction: its low face state qR[i] and
# its high face state qL[i + 1] move toward its mean by chi (Eqs. 70a-b). A kernel for `launch!`.
@inline function _flatten_cell!(i, j, k, qL, qR, prim, chi, ::Val{D}, nvar) where {D}
    e1, e2, e3 = _shift(Val(D))
    @inbounds begin
        c = chi[i, j, k]
        c < one(c) || return nothing
        for n in 1:_count(nvar)
            m = prim[n, i, j, k]
            qR[n, i, j, k] = _flat_mix(c, qR[n, i, j, k], m)
            qL[n, i + e1, j + e2, k + e3] = _flat_mix(c, qL[n, i + e1, j + e2, k + e3], m)
        end
    end
    return nothing
end

# An edge `e` moved toward the cell's mean `m` by `c` (Miller & Colella 2002, Eqs. 70a-b): the
# one formula of `_flatten_cell!` and `_flat_edge`, so that the two give the same bits.
@inline _flat_mix(c, e, m) = c * e + (one(c) - c) * m

# The same flattening of one edge `e` of cell (i, j, k), for an interface state computed when
# read (`FaceStates`): the arithmetic of `_flatten_cell!`, which leaves the edge as it is at
# chi = 1, so that a device's fused sweep gives its fluxes to the bit.
@inline _flat_edge(::Nothing, e, q, n, i, j, k) = e
@inline function _flat_edge(chi::AbstractArray, e, q, n, i, j, k)
    @inbounds c = chi[i, j, k]
    c < one(c) || return e
    @inbounds return _flat_mix(c, e, q[n, i, j, k])
end

# After the reconstruction of the cells `box` along D: nothing without flattening.
@inline _flatten!(backend, box, qL, qR, prim, ::Nothing, ::Val, nvar) = nothing
@inline _flatten!(backend, box, qL, qR, prim, chi::AbstractArray, ::Val{D}, nvar) where {D} =
    launch!(backend, box, _flatten_cell!, qL, qR, prim, chi, Val(D), nvar)
