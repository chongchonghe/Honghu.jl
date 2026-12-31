# The Planck function integrated over a frequency group.
#
# Multigroup radiation needs the fraction of a blackbody's energy that falls in
# each group, which is a difference of the normalised incomplete Planck integral
#
#   P(x) = (15/pi^4) int_0^x t^3/(e^t - 1) dt,     x = h nu / (k_B T)
#
# evaluated at the group edges. Quokka tabulates P on a log grid and interpolates
# (`planck_integral.hpp`, 265 lines including the table). Two series give it
# instead to round-off, in a fraction of the code: the Bernoulli expansion below
# x = 2 and the exponential tail above it. Neither needs a table of P, which also
# means nothing to regenerate or get out of step.
#
# Both sums have a fixed number of terms and no division in them. The multigroup
# coupling calls this at every group edge for every trial temperature. A loop that ends
# on its own tolerance would make the cells of a GPU's warp wait for the longest one, and
# a Float64 division costs a GPU many times a multiplication.

const _PI4_15 = pi^4 / 15

# int_0^x t^3/(e^t - 1) dt = x^3 (1/3 - x/8 + sum_{k>=1} B_2k x^2k / ((2k + 3) (2k)!)),
# with B_2k the Bernoulli numbers. The series converges for x < 2 pi, and its terms fall
# by (x / 2 pi)^2 each: at x = 2, fourteen of them hold it to round-off.
const _PLANCK_BERNOULLI = (0.016666666666666666, -0.0001984126984126984, 3.6743092298647855e-06,
                           -7.515632515632516e-08, 1.6059043836821615e-09, -3.522793425791662e-11,
                           7.872080312167458e-13, -1.784042261222412e-14, 4.088600979179926e-16,
                           -9.455950863295921e-18, 2.203601131344092e-19, -5.1683202540046385e-21,
                           1.2188644964239542e-22, -2.888231428076628e-24)
# The 1/n of the tail's sum, whose terms fall by e^-x: at x = 2, sixteen of them hold it
# to round-off.
const _PLANCK_TAIL = ntuple(n -> 1 / n, 16)

"""
    planck_integral(x) -> Real

The normalised incomplete Planck integral `P(x) = (15/pi^4) int_0^x t^3/(e^t-1) dt`,
so `P(0) = 0` and `P(Inf) = 1`. `x = h nu / (k_B T)` is frequency in units of the
thermal frequency.

This is the fraction of a blackbody's energy radiated below `nu`.
"""
@inline function planck_integral(x::Real)
    T = float(typeof(x))
    x > 0 || return zero(T)
    # the tail is below 1e-37 here; much further out its x^3 overflows and `exp(-x)` is 0,
    # whose product is NaN
    x > 100 && return one(T)
    y = T(x)
    return y < 2 ? _planck_series(y) : _planck_tail(y)
end

@inline function _planck_series(x::T) where {T}
    s = evalpoly(x * x, map(T, _PLANCK_BERNOULLI))
    return x^3 * (T(1 / 3) - x / 8 + x * x * s) * T(1 / _PI4_15)
end

# int_x^inf t^3/(e^t - 1) dt = sum_{n>=1} e^{-nx} (x^3/n + 3x^2/n^2 + 6x/n^3 + 6/n^4), by
# Horner's rule in e^-x from the smallest term, so one `exp` serves every term.
@inline function _planck_tail(x::T) where {T}
    q = exp(-x)
    a, b, c = x * x * x, 3 * x * x, 6 * x
    s = foldl(reverse(map(T, _PLANCK_TAIL)); init=zero(T)) do s, r      # r = 1/n
        q * (s + r * (a + r * (b + r * (c + 6 * r))))
    end
    return one(T) - s * T(1 / _PI4_15)
end

"""
    RadiationGroups{NG}(edges; energy_unit = 1)

`NG` frequency groups defined by `NG + 1` monotonically increasing `edges`.

`energy_unit` converts an edge to an energy, so that `x = energy_unit * edge /
(k_B T)`: pass `CGS.h_planck` to give the edges in Hz, as
`Honghu.Problems.marshak_vaytet` does, or leave it at `1` to give them as
energies in whatever units `k_B` is in -- which for the unit-free test problems,
where `k_B = 1`, means directly in units of `T`.

The outermost edges are the integration limits, so the first group collects
everything below `edges[1]` and the last everything above `edges[end]` -- the
fractions always sum to exactly one, whatever the edges are. This matches
Quokka's `radBoundaries`, including that convention.
"""
struct RadiationGroups{NG,M,T<:AbstractFloat}
    edges::SVec{M,T}
    energy_unit::T

    function RadiationGroups{NG,M,T}(edges::SVec{M,T}, energy_unit::T) where {NG,M,T}
        M == NG + 1 ||
            throw(ArgumentError("RadiationGroups{$NG} needs $(NG+1) edges, got $M"))
        NG >= 1 || throw(ArgumentError("need at least one group"))
        for g in 1:(M-1)
            edges[g] < edges[g+1] ||
                throw(ArgumentError("group edges must increase; edge $g is $(edges[g]) " *
                                    "and edge $(g+1) is $(edges[g+1])"))
        end
        energy_unit > 0 || throw(ArgumentError("energy_unit must be positive"))
        return new{NG,M,T}(edges, energy_unit)
    end
end

function RadiationGroups(edges; energy_unit=1.0)
    e = Tuple(edges)
    M = length(e)
    M >= 2 || throw(ArgumentError("need at least two edges to define one group"))
    T = float(promote_type(eltype(e), typeof(energy_unit)))
    return RadiationGroups{M - 1,M,T}(SVec{M,T}(convert.(T, e)...), T(energy_unit))
end

"""
    RadiationGroups(lo, hi, ngroups; energy_unit = 1, spacing = :log)

`ngroups` groups between `lo` and `hi`, spaced logarithmically (the usual choice,
since a Planck spectrum spans decades) or linearly.
"""
function RadiationGroups(lo::Real, hi::Real, ngroups::Integer; energy_unit=1.0,
                         spacing::Symbol=:log)
    ngroups >= 1 || throw(ArgumentError("need at least one group"))
    0 < lo < hi || throw(ArgumentError("need 0 < lo < hi, got lo = $lo, hi = $hi"))
    e = if spacing === :log
        exp.(range(log(lo), log(hi); length=ngroups + 1))
    elseif spacing === :linear
        collect(range(lo, hi; length=ngroups + 1))
    else
        throw(ArgumentError("spacing must be :log or :linear, got $spacing"))
    end
    return RadiationGroups(e; energy_unit)
end

"The single group spanning all frequencies, which reproduces grey radiation."
const GREY = RadiationGroups([0.0, Inf])

"""
    ngroups(groups) -> Int

How many frequency groups. A compile-time constant, so kernels specialise on it.
"""
@inline ngroups(::RadiationGroups{NG}) where {NG} = NG

"""
    group_centers(groups) -> SVec

The geometric mean of each group's edges, which is the frequency a
piecewise-constant opacity is evaluated at. Quokka's `ComputeBinCenterOpacity`
uses the same `sqrt(nu_g nu_{g+1})`.

An unbounded outer group has no geometric mean, so it falls back to its finite
edge -- the alternative is an opacity of zero or infinity in the group that
usually carries the least energy.
"""
@inline function group_centers(g::RadiationGroups{NG,M,T}) where {NG,M,T}
    return SVec(ntuple(Val(NG)) do i
        lo, hi = g.edges[i], g.edges[i+1]
        lo <= 0 ? hi : (isinf(hi) ? lo : sqrt(lo * hi))
    end)
end

"""
    planck_fractions(groups, T_rad, k_B) -> SVec{NG}

The fraction of a blackbody at temperature `T_rad` falling in each group, summing
to exactly one.

The last group takes `1 - sum(rest)` rather than its own integral, so the sum is
one by construction no matter where the edges sit -- the same guarantee Quokka's
`ComputePlanckEnergyFractions` makes, and the reason total emitted energy is
conserved to round-off regardless of the group structure.
"""
@inline function planck_fractions(g::RadiationGroups{NG,M,T}, T_rad, k_B) where {NG,M,T}
    NG == 1 && return SVec{1,T}(one(T))
    s = g.energy_unit / (k_B * T_rad)
    # The cumulative integral at each interior edge, computed first so that the
    # differencing below carries no state. A running total updated inside the
    # `ntuple` closure would be captured *and* assigned, which boxes it and
    # heap-allocates on every call -- the trap documented in src/CLAUDE.md.
    P = ntuple(i -> planck_integral(g.edges[i+1] * s), Val(NG - 1))
    fr = ntuple(Val(NG)) do i
        f = i == 1 ? P[1] : (i < NG ? P[i] - P[i-1] : one(T) - P[NG-1])
        max(f, zero(T))
    end
    return SVec{NG,T}(fr...)
end

"""
    planck_fractions_dT(groups, T_rad, k_B) -> SVec{NG}

`d(fraction)/dT` for each group, by centred differences on a relative step.

The Jacobian of the coupling needs `d(a T^4 f_g)/dT = 4 a T^3 f_g + a T^4 f_g'`.
The second piece is what moves energy between groups as the gas heats, and
dropping it -- as an implementation that assumed fixed fractions would -- slows
the Newton iteration without changing where it converges.
"""
@inline function planck_fractions_dT(g::RadiationGroups{NG,M,T}, T_rad, k_B) where {NG,M,T}
    NG == 1 && return SVec{1,T}(zero(T))
    h = cbrt(eps(T)) * T_rad
    return (planck_fractions(g, T_rad + h, k_B) - planck_fractions(g, T_rad - h, k_B)) / (2h)
end
