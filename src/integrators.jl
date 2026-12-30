# Time integration.
#
# Space and time are separated by the method of lines: the spatial operator
#
#     L(U) = -(1/dx) [F_{i+1/2} - F_{i-1/2}]
#
# is assembled once per stage from the reconstruction and the Riemann solver,
# and the stages themselves are pure ODE updates. Hydrodynamics uses an explicit
# strong-stability-preserving Runge-Kutta method; radiation uses the IMEX
# scheme below, which treats transport explicitly and the stiff matter coupling
# implicitly.

"""
    AbstractIntegrator

Supertype of the explicit time integrators: [`ForwardEuler`](@ref),
[`SSPRK2`](@ref), [`SSPRK3`](@ref).
"""
abstract type AbstractIntegrator end

"""
    ForwardEuler()

First-order explicit Euler. Only first-order accurate in time, so it is useful
mainly with [`PCM`](@ref) or for debugging.
"""
struct ForwardEuler <: AbstractIntegrator end

"""
    SSPRK2()

Two-stage, second-order strong-stability-preserving Runge-Kutta (Heun). The
default, as in Quokka: the operator split between hydrodynamics and radiation,
and between the hydrodynamics and the source terms, is first or second order in
time, so a third-order hydro integrator buys accuracy that the step as a whole
cannot keep, at 1.5 times the cost.
"""
struct SSPRK2 <: AbstractIntegrator end

"""
    SSPRK3()

Three-stage, third-order strong-stability-preserving Runge-Kutta of Shu & Osher
(1988). The natural partner of [`PPM`](@ref) for pure hydrodynamics, where no
operator split limits the order in time.
"""
struct SSPRK3 <: AbstractIntegrator end

"""
    tableau(integrator)

Shu-Osher coefficients `(a, b, c)` per stage, each stage performing

    U <- a U^n + b U + c dt L(U)
"""
tableau(::ForwardEuler) = ((1.0, 0.0, 1.0),)
tableau(::SSPRK2) = ((1.0, 0.0, 1.0), (0.5, 0.5, 0.5))
tableau(::SSPRK3) = ((1.0, 0.0, 1.0), (0.75, 0.25, 0.25), (1 / 3, 2 / 3, 2 / 3))

# The tableau in the precision of the run. A narrower precision than Float64 takes `a = 1 - b`,
# which is exact, so that the two weights add to one: 1/3 and 2/3 each rounded to Float32 add
# to 1 + 3e-8, and a run of 10^4 steps with SSP-RK3 gained 3e-4 of its mass.
_tableau_in(::Type{Float64}, i::AbstractIntegrator) = tableau(i)
_tableau_in(::Type{T}, i::AbstractIntegrator) where {T} =
    map(((a, b, c),) -> (one(T) - T(b), T(b), T(c)), tableau(i))

"""
    nstages(integrator)

Number of right-hand-side evaluations per step.
"""
nstages(i::AbstractIntegrator) = length(tableau(i))

"""
    combine!(dst, a, A, b, B, c, C, grid, nvar; backend = CPUThreads())

Interior-cell kernel `dst = a A + b B + c C`, launched on `backend`. `dst` may alias `A`
or `B`.
"""
function combine!(dst::AbstractArray{T,4}, a::T, A::AbstractArray{T,4},
                  b::T, B::AbstractArray{T,4}, c::T, C::AbstractArray{T,4},
                  g::CartesianGrid{T}, nvar::Int; backend::AbstractBackend=CPUThreads()) where {T}
    launch!(backend, interior_box(g), _combine_cell!, dst, a, A, b, B, c, C, Val(nvar))
    return nothing
end

# Each entry is read, then stored once, and no other row is read after it (see `launch!`).
@inline function _combine_cell!(i, j, k, dst, a, A, b, B, c, C, ::Val{N}) where {N}
    v = _map_rows((x, y, z) -> a * x + b * y + c * z, _load_rows(A, Val(N), i, j, k),
                  _load_rows(B, Val(N), i, j, k), _load_rows(C, Val(N), i, j, k))
    _store_rows!(dst, v, i, j, k)
    return nothing
end

# --- IMEX PD-ARS ------------------------------------------------------------
#
# Three-stage, second-order, asymptotic-preserving IMEX scheme (Chu et al. 2019;
# the variant used by Quokka). Stage 1 is the identity, so only two right-hand
# sides and two implicit solves are actually evaluated. It is written in
# Shu-Osher form so that the explicit part inherits the SSP property of
# midpoint RK2.

"Explicit tableau entries of the IMEX PD-ARS scheme."
const IMEX_AEX_21 = 1.0
const IMEX_AEX_31 = 0.5
const IMEX_AEX_32 = 0.5
"Implicit tableau entries of the IMEX PD-ARS scheme."
const IMEX_AIM_22 = 1.0
const IMEX_AIM_32 = 0.5
const IMEX_AIM_33 = 0.5
"Shu-Osher weight of stage 3, `AIM_32 / AIM_22`."
const IMEX_ALPHA = IMEX_AIM_32 / IMEX_AIM_22

"""
    combine_gas!(U, alpha, Utmp, grid; bfield = nothing, backend = CPUThreads())

`U <- (1 - alpha) U + alpha Utmp` for the gas state, combining density, momentum
and *internal* energy and then rebuilding the total energy. With MHD, `bfield`
is the simulation's [`MagneticField`](@ref), the same for both states because a
radiation substep does not change it, and its energy is taken out of both and
added back.

Combining the total energy directly would leave a spurious kinetic residual
`alpha (1-alpha) |Δm|² / (2 rho)` in the internal energy extracted by the next
implicit solve, which can drive the temperature negative in cells straddling a
radiation front.
"""
function combine_gas!(U::A, alpha::T, Utmp::A, g::CartesianGrid{T}; bfield=nothing,
                      backend::AbstractBackend=CPUThreads()) where {T,A<:AbstractArray{T,4}}
    launch!(backend, interior_box(g), _combine_gas_cell!, U, one(T) - alpha, alpha, Utmp, bfield)
    return nothing
end

@inline function _combine_gas_cell!(i, j, k, U, w, alpha, Utmp, bfield)
    u = getstate(U, Val(NHYDRO), i, j, k)
    v = getstate(Utmp, Val(NHYDRO), i, j, k)
    emag = magnetic_energy(bfield, i, j, k)
    eint = w * (internal_energy(u) - emag) + alpha * (internal_energy(v) - emag)
    rho = w * u[IRHO] + alpha * v[IRHO]
    mx = w * u[IMX] + alpha * v[IMX]
    my = w * u[IMY] + alpha * v[IMY]
    mz = w * u[IMZ] + alpha * v[IMZ]
    E = eint + (mx * mx + my * my + mz * mz) / (2 * rho) + emag
    _store_rows!(U, (rho, mx, my, mz, E), i, j, k)
    return nothing
end
