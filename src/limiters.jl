# Slope limiters for piecewise-linear reconstruction.
#
# Each limiter maps the backward and forward differences (dL, dR) of a cell to a
# single limited slope, so that `q(x) = q_i + slope * (x - x_i)/dx` is monotone.

"""
    AbstractLimiter

Supertype for slope limiters. Implement `limit(lim, dL, dR)`, returning the
limited undivided slope across the cell.
"""
abstract type AbstractLimiter end

"""
    MinMod()

`minmod(dL, dR)`. The most diffusive of the TVD limiters, and the most robust.
"""
struct MinMod <: AbstractLimiter end

"""
    MonotonizedCentral()

The MC limiter of van Leer (1977), `minmod(2dL, (dL+dR)/2, 2dR)`. The default:
sharper than minmod while remaining TVD.
"""
struct MonotonizedCentral <: AbstractLimiter end

"""
    VanLeer()

The harmonic-mean limiter `2 dL dR / (dL + dR)` for `dL dR > 0`, else zero.
Smooth, which helps steady-state convergence.
"""
struct VanLeer <: AbstractLimiter end

"""
    Sweby(beta = 1.5)

Generalised minmod limiter `minmod(beta dL, (dL+dR)/2, beta dR)`. TVD for
`1 <= beta <= 2`; `beta = 1` is minmod and `beta = 2` is MC.
"""
struct Sweby{T<:AbstractFloat} <: AbstractLimiter
    beta::T
end
Sweby(beta::Real=1.5) = Sweby(float(beta))

"""
    limit(limiter, dL, dR)

Limited slope of a cell whose backward and forward differences are `dL`, `dR`.
"""
function limit end

# `a * b <= 0`: whether two differences have opposite signs or one is zero. In single precision
# from the signs, since the product of two density differences in CGS units, 1e-24 each,
# underflows to zero there, and every slope with it.
@inline _opposite(a::T, b::T) where {T} = a * b <= zero(T)
@inline _opposite(a::Float32, b::Float32) = (signbit(a) != signbit(b)) | (a == 0) | (b == 0)

@inline function minmod(a::T, b::T) where {T}
    ifelse(_opposite(a, b), zero(T), ifelse(abs(a) < abs(b), a, b))
end

@inline function minmod(a::T, b::T, c::T) where {T}
    (_opposite(a, b) || _opposite(b, c)) && return zero(T)
    sign(a) * min(abs(a), abs(b), abs(c))
end

@inline limit(::MinMod, dL::T, dR::T) where {T} = minmod(dL, dR)

@inline function limit(::MonotonizedCentral, dL::T, dR::T) where {T}
    minmod(T(2) * dL, T(0.5) * (dL + dR), T(2) * dR)
end

@inline function limit(::VanLeer, dL::T, dR::T) where {T}
    p = dL * dR
    # a select, not a branch: the quotient of a slope that is not taken is never used
    ifelse(p <= zero(T), zero(T), _div(T(2) * p, dL + dR))
end
# In single precision the product can underflow (`_opposite`), so it is that of the two differences
# over their sum, which lies in (0, 1/4] where the signs agree and only there. The bound of 1 drops the
# infinity of a sum so small that its inverse overflows, and 0/0 is NaN and fails the test. A
# reflection of the stencil swaps the two factors and changes the sign of the sum, so the slope keeps
# its bits. `(s / 2)(1 - q^2)`, with `q` the difference over the sum, is cheaper, but cancels where the
# differences are unequal: beside a dense cell a thin one could get a negative edge.
@inline function limit(::VanLeer, dL::Float32, dR::Float32)
    s = dL + dR
    r = _div(1.0f0, s)
    p = (dL * r) * (dR * r)
    ifelse((p > 0) & (p < 1), 2 * s * p, 0.0f0)
end

@inline function limit(lim::Sweby, dL::T, dR::T) where {T}
    b = T(lim.beta)
    minmod(b * dL, T(0.5) * (dL + dR), b * dR)
end
